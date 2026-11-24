"""Fire on a sheet of paper, overlaid on a handheld phone video.

The paper carries a ChArUco board. Per recording:
  1. calibrate the lens from the recording itself (varied, sharp board views)
  2. track the board in every frame -> board->camera pose (gaps interpolated, poses smoothed)
  3. measure the paper outline from the image (board coordinates), scale it assuming A4 or Letter
  4. simulate fire on the paper (Taichi solver from simulation/fire_main.py, run in-process)
  5. render with the v2 volume renderer (rendering/fire_march.py), light + char the table and paper, composite

Board coordinates: unit = one board square, origin = board top-left corner, x right, y down, z = INTO the table.
So "up" (where flames rise) is -z; the simulation's +z is flipped onto board -z.
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot, Slerp
from torch.nn import functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from live.board_tracker import BoardTracker, default_K, is_new_view  # noqa: E402
from rendering.fire_march import build_colour_lut, march_fire  # noqa: E402
from simulation.color_mapping import TemperatureToRGB  # noqa: E402
from simulation.fuel_temperature import FuelToTemperatureLUT  # noqa: E402

PAPER_K0, PAPER_K1 = 6, 8            # paper occupies sim layers k in [6, 8): the solver treats k < 5 as a no-flow boundary band
SIM_STEPS_PER_SECOND = 25.0          # the solver's dt (0.04) is calibrated for 25 steps per second of video
PAPER_MM = {"A4": (297.0, 210.0), "Letter": (279.4, 215.9)}


# ---------------------------------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------------------------------
def pixel_rays(K, size, R, t, device="cuda"):
    """Rays in BOARD coordinates for every pixel. Returns origin [H,W,3] and unit directions [H,W,3]."""
    W, H = size
    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    d = torch.stack([(xs - float(K[0, 2])) / float(K[0, 0]), (ys - float(K[1, 2])) / float(K[1, 1]), torch.ones_like(xs)], -1)
    d = F.normalize(d, dim=-1)
    Rt = torch.tensor(np.asarray(R), dtype=torch.float32, device=device)
    d_board = d @ Rt                                           # row-vector form of R^T d
    o = -(Rt.T @ torch.tensor(np.asarray(t).reshape(3), dtype=torch.float32, device=device))
    return o.expand(H, W, 3).contiguous(), d_board


def plane_hit(o, d, z=0.0):
    """Intersection of the rays with the board plane z = `z`. Returns xy [H,W,2] and a validity mask."""
    s = (z - o[..., 2]) / torch.where(d[..., 2].abs() < 1e-9, torch.full_like(d[..., 2], 1e-9), d[..., 2])
    hit = o + d * s[..., None]
    return hit[..., :2], s > 0


def backproject_to_board(px, K, dist, R, t):
    """Image pixels (N,2) -> board-plane (x, y) via the pose. Uses the lens model."""
    n = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = np.column_stack([n, np.ones(len(n))])
    o = -R.T @ t.reshape(3)
    db = d @ R
    s = -o[2] / db[:, 2]
    return (o + db * s[:, None])[:, :2]


# ---------------------------------------------------------------------------------------------------------------------
# calibration and tracking over a recording
# ---------------------------------------------------------------------------------------------------------------------
def list_frames(folder):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*.jpg")))
    times = json.load(open(os.path.join(folder, "times.json"))) if os.path.exists(os.path.join(folder, "times.json")) else None
    return paths, times


def calibrate_from_recording(tracker, paths, max_views=30, stride=2, log=print):
    views, kept = [], []
    for p in paths[::stride]:
        img = cv2.imread(p)
        v = tracker.charuco_view(img)
        if v is None:
            continue
        pose = tracker.pose(*tracker.detect_markers(img))
        if pose is None or not is_new_view(pose, kept):
            continue
        views.append(v)
        kept.append(pose)
        if len(views) >= max_views:
            break
    log(f"calibration: {len(views)} varied sharp views")
    if len(views) < 8:
        # little tilt in this recording: fit only focal length + one radial term on many views, validated on held-out views
        pool = []
        for p in paths[::4]:
            v = tracker.charuco_view(cv2.imread(p), min_corners=20)
            if v is not None:
                pool.append(v)
        pool = pool[:90]
        if len(pool) < 20:
            log(f"  only {len(pool)} usable views: keeping the default lens model (65 deg field of view)")
            return None
        Kt, dt, _ = tracker.calibrate_limited(pool[0::2], apply=False)
        val = tracker.reproj_rms(pool[1::2], Kt, dt)
        K, dist, rms = tracker.calibrate_limited(pool)
        w = tracker.image_size[0]
        ok = 0.4 * w < K[0, 0] < 2.5 * w and val < 6.0
        log(f"  limited model (focal + 1 radial term) on {len(pool)} views: focal {K[0, 0]:.0f}px "
            f"(hfov {2 * math.degrees(math.atan(w / 2 / K[0, 0])):.1f} deg), k1 {dist[0]:+.3f}, "
            f"fit {rms:.2f}px, held-out validation {val:.2f}px -> {'accepted' if ok else 'REJECTED'}")
        if not ok:
            tracker.K, tracker.dist = default_K(*tracker.image_size), np.zeros(5)
            return None
        return {"K": K, "dist": dist, "rms": rms, "views": len(pool)}
    K, dist, rms = tracker.calibrate(views)
    w = tracker.image_size[0]
    ok = 0.4 * w < K[0, 0] < 2.5 * w and rms < 2.0
    log(f"  focal {K[0, 0]:.0f}px (hfov {2 * math.degrees(math.atan(w / 2 / K[0, 0])):.1f} deg), reprojection rms {rms:.2f}px, "
        f"distortion {np.round(dist[:2], 3).tolist()} -> {'accepted' if ok else 'REJECTED'}")
    return {"K": K, "dist": dist, "rms": rms, "views": len(views)} if ok else None


def track_recording(tracker, paths, log=print):
    poses = []
    for i, p in enumerate(paths):
        poses.append(tracker.track(cv2.imread(p)))
    rms = np.array([p["rms_px"] for p in poses if p is not None])
    if len(rms):
        lim = max(3.0 * np.median(rms), 2.0)
        poses = [p if (p is not None and p["rms_px"] <= lim) else None for p in poses]
    n_ok = sum(p is not None for p in poses)
    log(f"tracking: board found in {n_ok}/{len(paths)} frames ({100 * n_ok / max(1, len(paths)):.0f}%), median reprojection {np.median(rms) if len(rms) else float('nan'):.2f}px")
    return poses


def fill_and_smooth(poses, max_gap=25, sigma=1.2):
    """Interpolate short gaps (slerp + linear), smooth with a Gaussian in time. Long gaps stay None."""
    n = len(poses)
    idx = [i for i, p in enumerate(poses) if p is not None]
    if len(idx) < 2:
        return [None] * n
    rots = Rot.from_matrix(np.stack([poses[i]["R"] for i in idx]))
    ts = np.stack([poses[i]["t"] for i in idx])
    slerp = Slerp(idx, rots)
    out = [None] * n
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 > max_gap:
            continue
        for i in range(a, b + 1):
            w = (i - a) / (b - a)
            out[i] = (slerp([i]).as_quat()[0], (1 - w) * poses[a]["t"] + w * poses[b]["t"])
    valid = [i for i in range(n) if out[i] is not None]
    if not valid:
        return [None] * n
    q = np.stack([out[i][0] for i in valid])
    q *= np.sign(np.sum(q * q[0], axis=1, keepdims=True) + 1e-12)           # one hemisphere
    t = np.stack([out[i][1] for i in valid])
    if sigma > 0:
        # smooth each contiguous run separately so gaps do not bleed into each other
        runs = np.split(np.arange(len(valid)), np.where(np.diff(valid) > 1)[0] + 1)
        for r in runs:
            if len(r) > 2:
                q[r] = gaussian_filter1d(q[r], sigma, axis=0, mode="nearest")
                t[r] = gaussian_filter1d(t[r], sigma, axis=0, mode="nearest")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    res = [None] * n
    for k, i in enumerate(valid):
        res[i] = (Rot.from_quat(q[k]).as_matrix(), t[k])
    return res


# ---------------------------------------------------------------------------------------------------------------------
# paper
# ---------------------------------------------------------------------------------------------------------------------
def detect_paper_in_frame(bgr, pose, tracker):
    """Four corners (pixels) of the white sheet around the board, or None."""
    box = np.array([[0, 0, 0], [7, 0, 0], [7, 5, 0], [0, 5, 0]], np.float32)
    px = cv2.projectPoints(box, pose["rvec"], pose["tvec"], tracker.K, tracker.dist)[0].reshape(-1, 2)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    paper = ((hsv[..., 2] > 140) & (hsv[..., 1] < 70)).astype(np.uint8)
    cv2.fillConvexPoly(paper, px.astype(np.int32), 1)                    # the board's black squares are part of the sheet
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    centre = px.mean(0)
    n, lab = cv2.connectedComponents(paper)
    cx, cy = int(np.clip(centre[0], 0, bgr.shape[1] - 1)), int(np.clip(centre[1], 0, bgr.shape[0] - 1))
    comp = (lab == lab[cy, cx]).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    for eps in (0.015, 0.025, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
    return None


def order_corners(c):
    """Counter-clockwise (in board x right / y down view: clockwise on screen) starting at the corner with min x + y."""
    c = np.asarray(c, float)
    ang = np.arctan2(c[:, 1] - c[:, 1].mean(), c[:, 0] - c[:, 0].mean())
    c = c[np.argsort(ang)]
    return np.roll(c, -int(np.argmin(c.sum(1))), axis=0)


def measure_paper(tracker, paths, poses, max_frames=20, log=print):
    """Paper outline in board units (median over the sharpest frames) and its physical scale."""
    cand = [(i, p) for i, p in enumerate(poses) if p is not None and p["n_markers"] >= 12]
    cand.sort(key=lambda ip: ip[1]["rms_px"])
    polys = []
    for i, p in cand[:max_frames * 2]:
        c = detect_paper_in_frame(cv2.imread(paths[i]), p, tracker)
        if c is None:
            continue
        polys.append(order_corners(backproject_to_board(c, tracker.K, tracker.dist, p["R"], p["t"])))
        if len(polys) >= max_frames:
            break
    if not polys:
        return None
    stack = np.stack(polys)
    poly = np.median(stack, axis=0)
    dev = np.abs(stack - poly).max(axis=(1, 2))
    keep = dev < 0.35                                                  # drop frames whose detection leaked or missed a corner
    if keep.sum() >= max(3, len(polys) // 3):
        stack = stack[keep]
        poly = np.median(stack, axis=0)
    spread = float(np.abs(stack - poly).max())
    log(f"  paper outline: kept {len(stack)} of {len(polys)} frames (the rest deviated by more than 0.35 squares)")
    e = [np.linalg.norm(poly[(k + 1) % 4] - poly[k]) for k in range(4)]
    long_side, short_side = max(np.mean([e[0], e[2]]), np.mean([e[1], e[3]])), min(np.mean([e[0], e[2]]), np.mean([e[1], e[3]]))
    aspect = long_side / short_side
    kind = min(PAPER_MM, key=lambda k: abs(PAPER_MM[k][0] / PAPER_MM[k][1] - aspect))
    mm_per_unit = PAPER_MM[kind][0] / long_side
    log(f"paper: {long_side:.2f} x {short_side:.2f} squares, aspect {aspect:.3f} -> {kind} "
        f"(expected {PAPER_MM[kind][0] / PAPER_MM[kind][1]:.3f}) => {mm_per_unit:.1f} mm per square "
        f"| spread between frames {spread:.3f} squares over {len(polys)} frames")
    return {"poly": poly, "mm_per_unit": mm_per_unit, "kind": kind, "aspect": aspect, "n_frames": int(len(stack)), "spread": spread}


# ---------------------------------------------------------------------------------------------------------------------
# fire simulation on the paper
# ---------------------------------------------------------------------------------------------------------------------
def make_sim_grid(poly, margin=1.6, nx=64, nz=64):
    xmin, ymin = poly.min(0) - margin
    xmax, ymax = poly.max(0) + margin
    dx = (xmax - xmin) / nx
    ny = int(math.ceil((ymax - ymin) / dx))
    return {"origin": (float(xmin), float(ymin)), "dx": float(dx), "dims": (nx, ny, nz)}


def rasterise_polygon(poly, grid):
    nx, ny, _ = grid["dims"]
    pts = ((poly - np.array(grid["origin"])) / grid["dx"]).astype(np.int32)
    m = np.zeros((ny, nx), np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m.T.astype(np.float32)                                           # [nx, ny]


class FireSim:
    """The repo's Taichi FireSolver, run in-process on a paper-shaped fuel layer."""

    def __init__(self, poly, grid, params=None, device="cuda"):
        from simulation.fire_main import FireSolver                      # imports taichi and initialises it

        class LiveSolver(FireSolver):
            def _setup_occupancy_from_file(self, load_path):               # take (fuel, solid) arrays instead of a file
                ti = __import__("taichi")
                fuel_occ, solid = (np.asarray(a, np.float32).copy() for a in load_path)
                fuel_occ[fuel_occ > 0] = 1
                solid[solid > 0] = 1
                self.occupancy = ti.field(dtype=ti.f32, shape=self.res)
                self.occupancy.from_numpy(fuel_occ)
                self.occupancy_static = ti.field(dtype=ti.f32, shape=self.res)
                self.occupancy_static.from_numpy(solid)

            def _setup_scene_noise_fields(self):                           # smooth random fields (the original needs ~20 s of Perlin noise)
                from scipy.ndimage import gaussian_filter
                ti = __import__("taichi")
                rng = np.random.default_rng(1)
                f = []
                for _ in range(2):
                    a = gaussian_filter(rng.random((64, 64, 64)).astype(np.float32), 5.0)
                    f.append(((a - a.min()) / (a.max() - a.min())).astype(np.float32))
                self._noise_ignite_field = ti.field(dtype=ti.f32, shape=(64, 64, 64))
                self._noise_burn_field = ti.field(dtype=ti.f32, shape=(64, 64, 64))
                self._noise_ignite_field.from_numpy(f[0])
                self._noise_burn_field.from_numpy(f[1])

        # measured on an A4-sized sheet (tests/..): alpha 120 -> flame height 0.5-0.6 x the paper length, 60 is a low glow, 200 hits the box top
        p = {"burn_rate": 0.07, "beta": 60.0, "alpha": 120.0, "epsilon": 5.0, "k": 0.3, "max_iter": 20}
        p.update(params or {})
        self.params, self.grid, self.device = p, grid, device
        nx, ny, nz = grid["dims"]
        mask = rasterise_polygon(poly, grid)
        occ = np.zeros((nx, ny, nz), np.float32)
        occ[:, :, PAPER_K0:PAPER_K1] = mask[..., None]
        solid = occ.copy()
        solid[:, :, :PAPER_K0] = 1.0                                     # the table under the paper blocks the flow
        self.paper_mask = mask
        args = SimpleNamespace(fire_sim_root=os.path.join(REPO, "output", "live", "_sim_tmp"), save_vti=False, save_npz=False,
                               dual_smoke=False, epilon_decay=1.0)
        self.s = LiveSolver(args, nx, ny, nz, "live", T_white=12000, T_max=1440, T_air=273, k=p["k"], burn_rate=p["burn_rate"],
                            beta=p["beta"], alpha=p["alpha"], epsilon=p["epsilon"], sim_frames=1, nu=0.1, load_path=(occ, solid))
        self.s.set_max_iter(p["max_iter"])
        self.s.sim_wood = True
        self.s.reset()
        # ignite a patch at the paper corner with the smallest x + y
        ii, jj = np.nonzero(mask)
        corner = np.array(poly[np.argmin(poly.sum(1))])
        cx, cy = (corner - np.array(grid["origin"])) / grid["dx"]
        L = np.linalg.norm(poly[1] - poly[0]) / grid["dx"]
        near = (ii - cx) ** 2 + (jj - cy) ** 2 < (0.14 * L) ** 2
        wt = np.zeros((nx, ny, nz), np.float32)
        wt[ii[near], jj[near], PAPER_K0:PAPER_K1] = float(self.s.T_max_wood)
        self.s.wood_temperature.from_numpy(wt)
        self.n_steps = 0

    def advance_to(self, n_steps):
        while self.n_steps < n_steps:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    self.s.step()
                except SystemExit:
                    raise RuntimeError("fire simulation became unstable (NaN)")
            self.n_steps += 1

    def fuel(self):
        return self.s.coef_pair.cur.to_torch(device=self.device).float()

    def occupancy(self):
        return self.s.occupancy.to_torch(device=self.device).float()


# ---------------------------------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------------------------------
class FireRenderer:
    def __init__(self, grid, mask, render_size=(960, 540), poly=None, device="cuda", intensity=1.0, sigma=1.2, steps=96, wb=3500.0,
                 exposure=0.8, light_gain=0.9, edge_fade=0.12):
        self.grid, self.mask_t, self.size, self.dev = grid, torch.tensor(mask, device=device), render_size, device
        self.poly = None if poly is None else torch.tensor(np.asarray(poly), dtype=torch.float32, device=device)
        self.conv = TemperatureToRGB(T_max=12000, device=device)
        self.f2t = FuelToTemperatureLUT(device=device)
        self.opt = dict(intensity=intensity, sigma=sigma, steps=steps, wb=wb, exposure=exposure, edge_fade=edge_fade)
        self.light_gain = light_gain
        nx, ny, nz = grid["dims"]
        dx = grid["dx"]
        x0, y0 = grid["origin"]
        z_max = PAPER_K0 * dx
        self.box = {"min": [x0, y0, z_max - nz * dx], "max": [x0 + nx * dx, y0 + ny * dx, z_max]}
        lut = build_colour_lut(self.conv, 0.12, wb)
        self.lum = (lut @ torch.tensor([0.2126, 0.7152, 0.0722], device=device))

    def _maps(self, fuel, occ):
        """2-D maps over the board plane: warm light from the flames, and paper char."""
        temp = self.f2t(fuel)
        n = self.lum.shape[0]
        lum = self.lum[(temp.clamp(0, 1) * (n - 1)).long()]
        emission = (lum * fuel).sum(2)                                   # [nx, ny]: flame radiance above each cell
        e = emission.cpu().numpy()
        glow = 0.7 * cv2.GaussianBlur(e, (0, 0), 4.0) + 0.5 * cv2.GaussianBlur(e, (0, 0), 12.0)
        occ_avg = occ[:, :, PAPER_K0:PAPER_K1].mean(2)
        char = (self.mask_t * (1.0 - occ_avg)).clamp(0, 1)
        char = torch.tensor(cv2.dilate(char.cpu().numpy(), np.ones((3, 3), np.uint8), iterations=2), device=self.dev)  # extend to the sheet edge
        return torch.stack([torch.tensor(glow, device=self.dev), char]).permute(0, 2, 1)[None]  # [1, 2, ny, nx]

    def _inside(self, hit):
        """Anti-aliased point-in-quadrilateral test (board plane), 1 inside .. 0 outside, 0.04-square soft edge."""
        p = self.poly
        e = torch.roll(p, -1, 0) - p
        cross = e[:, 0] * (hit[..., None, 1] - p[:, 1]) - e[:, 1] * (hit[..., None, 0] - p[:, 0])
        orient = torch.sign(e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0])
        d = (cross / e.norm(dim=-1) * orient).min(-1).values
        return (d / 0.04 + 0.5).clamp(0, 1)

    def render(self, frame_rgb, K, R, t, fuel, occ):
        """frame_rgb: float tensor [H,W,3] 0..1 already undistorted at render size. Returns composite [H,W,3]."""
        W, H = self.size
        o, d = pixel_rays(K, (W, H), R, t, self.dev)
        vol = fuel.flip(2).permute(2, 1, 0)[None, None].contiguous()          # [1,1,Z,Y,X]; sim up = board -z
        fire, T = march_fire(o, d, vol, self.box, self.conv, self.f2t, 0.05, 400.0, None, n_steps=self.opt["steps"],
                             sigma_a=self.opt["sigma"], intensity=self.opt["intensity"], scale_ratio=0.12, wb_kelvin=self.opt["wb"],
                             exposure=self.opt["exposure"], edge_fade=self.opt["edge_fade"])
        hit, ok = plane_hit(o, d, 0.0)
        x0, y0 = self.grid["origin"]
        nx, ny, _ = self.grid["dims"]
        gx = (hit[..., 0] - x0) / (nx * self.grid["dx"]) * 2 - 1
        gy = (hit[..., 1] - y0) / (ny * self.grid["dx"]) * 2 - 1
        maps = F.grid_sample(self._maps(fuel, occ), torch.stack([gx, gy], -1)[None], mode="bicubic", padding_mode="zeros", align_corners=True)[0]
        inside = self._inside(hit) if self.poly is not None else 1.0
        glow, char = maps[0].clamp(min=0) * ok, maps[1].clamp(0, 1) * inside * ok
        warm = torch.tensor([1.0, 0.55, 0.2], device=self.dev)               # RGB
        img = frame_rgb * (1.0 + self.light_gain * glow[..., None] * warm)
        c = char[..., None]
        ember = (4.0 * c * (1.0 - c)) * torch.tensor([0.9, 0.3, 0.04], device=self.dev) * 0.7
        img = img * (1.0 - 0.93 * c) + c * 0.03 + ember
        return (fire + img * T).clamp(0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# whole pipeline
# ---------------------------------------------------------------------------------------------------------------------
def run(frames_dir, out_path, render_size=(960, 540), t_ignite=1.5, fps=22.0, params=None, render_opts=None, log=print):
    t_start = time.time()
    paths, _ = list_frames(frames_dir)
    times = None                                   # even spacing at `fps`: capture timestamps contain stalls
    assert paths, f"no frames in {frames_dir}"
    h0, w0 = cv2.imread(paths[0]).shape[:2]
    tracker = BoardTracker((w0, h0))
    cal = calibrate_from_recording(tracker, paths, log=log)
    poses = track_recording(tracker, paths, log=log)
    smooth = fill_and_smooth(poses)
    paper = measure_paper(tracker, paths, poses, log=log)
    if paper is None:
        raise RuntimeError("could not measure the paper outline; make sure the whole sheet is visible")
    grid = make_sim_grid(paper["poly"])
    log(f"fire grid {grid['dims']} voxels of {grid['dx'] * paper['mm_per_unit']:.1f} mm; box height {grid['dims'][2] * grid['dx'] * paper['mm_per_unit'] / 10:.0f} cm")
    sim = FireSim(paper["poly"], grid, params)
    rend = FireRenderer(grid, sim.paper_mask, render_size, poly=paper["poly"], **(render_opts or {}))
    newK, _ = cv2.getOptimalNewCameraMatrix(tracker.K, tracker.dist, (w0, h0), 0)   # alpha 0: crop to valid pixels
    sx, sy = render_size[0] / w0, render_size[1] / h0
    Kr = newK.copy()
    Kr[0] *= sx
    Kr[1] *= sy
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wri = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=2, pixelformat="yuv420p")
    t0 = times[0] if times else 0.0
    last, drawn, t_render = None, 0, 0.0
    first_pose_t = next((times[i] if times else i / fps for i, s in enumerate(smooth) if s is not None), 0.0)
    for i, p in enumerate(paths):
        ts = (times[i] if times else i / fps) - t0
        frame = cv2.undistort(cv2.imread(p), tracker.K, tracker.dist, None, newK)
        frame = cv2.resize(frame, render_size, interpolation=cv2.INTER_AREA)
        pose = smooth[i] if smooth[i] is not None else last
        if smooth[i] is not None:
            last = smooth[i]
        if pose is None:
            out = frame
        else:
            sim.advance_to(int(round(max(0.0, ts - max(t_ignite, first_pose_t - t0)) * SIM_STEPS_PER_SECOND)))
            t1 = time.time()
            rgb = torch.tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), device="cuda", dtype=torch.float32) / 255.0
            comp = rend.render(rgb, Kr, pose[0], pose[1], sim.fuel(), sim.occupancy())
            out = cv2.cvtColor((comp * 255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
            torch.cuda.synchronize()
            t_render += time.time() - t1
            drawn += 1
        wri.append_data(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        if i % 100 == 0:
            cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(out_path)), f"frame_{i:04d}.png"), out)
            log(f"  frame {i}/{len(paths)} t={ts:.1f}s sim steps {sim.n_steps}")
    wri.close()
    report = {"frames": len(paths), "frames_with_fire": drawn, "calibration": None if cal is None else {"focal_px": float(cal["K"][0, 0]), "rms_px": cal["rms"], "views": cal["views"]},
              "paper": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in paper.items()},
              "render_s_per_frame": t_render / max(1, drawn), "total_s": time.time() - t_start}
    json.dump(report, open(os.path.splitext(out_path)[0] + "_report.json", "w"), indent=1)
    log(f"done: {out_path} | {drawn} frames with fire | render {1000 * t_render / max(1, drawn):.0f} ms/frame | total {time.time() - t_start:.0f}s")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ignite", type=float, default=1.5)
    a = ap.parse_args()
    run(a.frames, a.out, t_ignite=a.ignite)
