"""Fast mode, object + fuel step: replaces pipeline steps 2-9 (SAM-everything, scales, contrastive
features, part tree, VLM materials, material segmentation, voxel extraction) for a single object.

How it works
  1. Anchor: the point every camera of an orbit video looks at (least-squares intersection of the
     optical axes), snapped to the surface with the rendered depth of the best-aligned view.
     Override with --point U V --point_view I (fractions of the width/height of training view I).
  2. SAM (v1, point prompt) segments the object in up to --views training views where the anchor is
     visible. Each Gaussian visible in a view votes object / not object; a majority makes it fuel.
  3. The largest connected blob of fuel Gaussians is kept, voxelised into a cube fire box that has
     head-room above the object (flames rise along +z), and the ignition sphere is put at the anchor.

Writes the same files extract_voxel.py does (voxel_grid.npy, material_grid.npy, indices_pts_in_grids.pth,
mask_pts_in_grids.pth, simulation_voxel.yaml) plus previews in <model>/fast_select/, and fills
bounding_box / voxel_grid / ignition / render_camera into the --config_file YAML in place.

Usage: python fast_select_object.py -m output/<scene> --config_file output/<scene>/fast_fire.yaml
"""
import os
import sys
import time
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import yaml

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render_PGSR
from scene import Scene

WOOD = 0  # index of "wood" in vis_material_seg.DEFAULT_MATERIAL_LIBRARY


def cam_axes(cam):
    """World-space camera centre, forward (+z) and down (+y) axes (COLMAP convention)."""
    w2c = cam.world_view_transform.T.detach().cpu().numpy()
    R = w2c[:3, :3]
    return cam.camera_center.detach().cpu().numpy(), R[2], R[1]


def project(xyz, cam):
    """xyz (N,3) world -> pixel u, v and camera depth z (torch, on xyz.device)."""
    ones = torch.ones_like(xyz[:, :1])
    pc = torch.cat([xyz, ones], 1) @ cam.world_view_transform
    z = pc[:, 2]
    u = cam.Fx * pc[:, 0] / z.clamp(min=1e-6) + cam.Cx
    v = cam.Fy * pc[:, 1] / z.clamp(min=1e-6) + cam.Cy
    return u, v, z


def unproject(u, v, d, cam):
    x = (u - cam.Cx) / cam.Fx * d
    y = (v - cam.Cy) / cam.Fy * d
    c2w = torch.linalg.inv(cam.world_view_transform.T).detach().cpu().numpy()
    return (c2w @ np.array([x, y, d, 1.0]))[:3]


def look_at_point(cams):
    """Least-squares point closest to all optical axes."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c in cams:
        C, f, _ = cam_axes(c)
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ C
    return np.linalg.solve(A, b)


def depth_at(depth, u, v, r=3):
    H, W = depth.shape
    ui, vi = int(round(u)), int(round(v))
    patch = depth[max(0, vi - r):min(H, vi + r + 1), max(0, ui - r):min(W, ui + r + 1)]
    patch = patch[patch > 0]
    return float(np.median(patch)) if patch.size else 0.0


def pick_mask(masks, scores, max_frac=0.6):
    """Largest SAM mask that is not most of the image (a whole object rather than a sub-part)."""
    areas = masks.reshape(len(masks), -1).mean(1)
    ok = [i for i in range(len(masks)) if areas[i] < max_frac and scores[i] > 0.75]
    if not ok:
        return masks[int(np.argmax(scores))]
    return masks[max(ok, key=lambda i: areas[i])]


def largest_blob(xyz, keep, res=64):
    """Keep only the biggest 26-connected cluster of the selected points."""
    from scipy import ndimage
    pts = xyz[keep]
    lo, hi = pts.min(0), pts.max(0)
    cell = (hi - lo).max() / (res - 1) + 1e-9
    ijk = ((pts - lo) / cell).astype(int)
    occ = np.zeros((res, res, res), bool)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    occ = ndimage.binary_dilation(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return keep
    pl = lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    counts = np.bincount(pl, minlength=n + 1)
    counts[0] = 0
    best = counts.argmax()
    out = np.zeros_like(keep)
    out[np.flatnonzero(keep)[pl == best]] = True
    print(f"  connected blobs: {n}, kept the largest ({counts[best]} of {len(pts)} points)")
    return out


def main():
    t0 = time.time()
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--views", type=int, default=12, help="training views to segment with SAM")
    parser.add_argument("--point", type=float, nargs=2, default=None, help="object pixel as fractions U V")
    parser.add_argument("--point_view", type=int, default=None, help="training view index for --point")
    parser.add_argument("--sam_checkpoint", default="./checkpoints/sam_vit_h_4b8939.pth")
    parser.add_argument("--dims", type=int, default=128, help="simulation grid resolution")
    parser.add_argument("--box_scale", type=float, default=1.5, help="fire box side / object size")
    parser.add_argument("--ignite_radius", type=float, default=0.15, help="ignition radius / object size")
    args = get_combined_args(parser)
    out_dir = os.path.join(args.model_path, "fast_select")
    os.makedirs(out_dir, exist_ok=True)

    with torch.no_grad():
        gaussians = GaussianModel(model.extract(args).sh_degree)
        scene = Scene(model.extract(args), gaussians, load_iteration=args.iteration, shuffle=False)
        pipe = pipeline.extract(args)
        bg = torch.zeros(3, device="cuda")
        cams = scene.getTrainCameras()
        n = len(cams)
        xyz_t = gaussians.get_xyz.detach()
        opacity = gaussians.get_opacity.detach().squeeze().cpu().numpy()
        print(f"[select] {n} views, {xyz_t.shape[0]} Gaussians, scene loaded in {time.time() - t0:.0f}s")

        depth_cache = {}

        def depth_of(i):
            if i not in depth_cache:
                depth_cache[i] = render_PGSR(cams[i], gaussians, pipe, bg)["plane_depth"].squeeze().cpu().numpy()
            return depth_cache[i]

        # 1. Anchor point on the object's surface.
        args.point = getattr(args, "point", None)
        args.point_view = getattr(args, "point_view", None)
        if args.point is not None:
            ref = args.point_view if args.point_view is not None else n // 2
            u0, v0 = args.point[0] * cams[ref].image_width, args.point[1] * cams[ref].image_height
            how = f"--point {args.point} in view {ref}"
        else:
            p = look_at_point(cams)
            dev = []
            for c in cams:
                C, f, _ = cam_axes(c)
                d = p - C
                dev.append(np.arccos(np.clip(f @ d / np.linalg.norm(d), -1, 1)))
            ref = int(np.argmin(dev))
            uu, vv, _ = project(torch.tensor(p[None], dtype=torch.float32, device="cuda"), cams[ref])
            u0, v0 = float(uu[0]), float(vv[0])
            how = f"look-at point of all cameras ({np.degrees(np.median(dev)):.1f} deg median off-axis)"
        d0 = depth_at(depth_of(ref), u0, v0)
        if d0 <= 0:
            sys.exit("[select] no depth at the anchor pixel; pass --point U V --point_view I")
        anchor = unproject(u0, v0, d0, cams[ref])
        print(f"[select] anchor from {how}: view {ref} pixel ({u0:.0f}, {v0:.0f}) -> world {np.round(anchor, 3)}")

        # Rough check that +z is up (flames rise along the grid's +z axis).
        ups = np.array([-cam_axes(c)[2] for c in cams])
        up = ups.mean(0) / np.linalg.norm(ups.mean(0))
        tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
        print(f"[select] mean camera up = {np.round(up, 2)} ({tilt:.0f} deg from +z)")
        if tilt > 30:
            print("[select] WARNING: the scene is not z-up; flames may not rise vertically (set x_rotation)")

        # 2. Choose views: evenly spaced, plus the reference view.
        idxs = sorted(set(np.linspace(0, n - 1, args.views).round().astype(int).tolist()) | {ref})
        anchor_t = torch.tensor(anchor[None], dtype=torch.float32, device="cuda")
        prompts = {}
        for i in idxs:
            c = cams[i]
            u, v, z = (float(t[0]) for t in project(anchor_t, c))
            if z <= 0 or not (0.03 * c.image_width < u < 0.97 * c.image_width and 0.03 * c.image_height < v < 0.97 * c.image_height):
                continue
            dz = depth_at(depth_of(i), u, v)
            if dz <= 0 or z > dz * 1.08 + 0.02:  # the anchor is hidden behind something in this view
                continue
            prompts[i] = (u, v)
        print(f"[select] anchor visible in {len(prompts)} of {len(idxs)} candidate views")
        if len(prompts) < 2:
            sys.exit("[select] the object is visible in too few views; pass --point U V --point_view I")

        # Project every Gaussian into each prompt view now, so the renderer can leave the GPU before SAM.
        proj = {}
        for i in prompts:
            u, v, z = project(xyz_t, cams[i])
            proj[i] = (u.cpu().numpy(), v.cpu().numpy(), z.cpu().numpy())
        images = {i: (cams[i].get_image()[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for i in prompts}
        xyz = xyz_t.cpu().numpy()
        del scene, gaussians, xyz_t
        torch.cuda.empty_cache()

    # 3. SAM per view + visibility-aware voting.
    from segment_anything import SamPredictor, sam_model_registry
    t1 = time.time()
    sam = sam_model_registry["vit_h"](checkpoint=args.sam_checkpoint).to("cuda")
    predictor = SamPredictor(sam)
    fg = np.zeros(len(xyz), np.int32)
    bgv = np.zeros(len(xyz), np.int32)
    previews = []
    for i, (u0, v0) in prompts.items():
        img = images[i]
        H, W = img.shape[:2]
        predictor.set_image(img)
        masks, scores, _ = predictor.predict(point_coords=np.array([[u0, v0]]), point_labels=np.array([1]), multimask_output=True)
        m = pick_mask(masks, scores)
        u, v, z = proj[i]
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        inb = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        d = depth_of(i)
        vis = np.zeros(len(xyz), bool)
        vis[inb] = z[inb] <= d[vi[inb], ui[inb]] * 1.03 + 0.01
        inm = np.zeros(len(xyz), bool)
        inm[inb] = m[vi[inb], ui[inb]]
        fg += vis & inm
        bgv += vis & ~inm
        ov = img.copy()
        ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 80, 0])).astype(np.uint8)
        cv2.circle(ov, (int(u0), int(v0)), 6, (0, 255, 0), -1)
        previews.append(cv2.resize(ov, (W * 240 // H, 240)))
    del predictor, sam
    torch.cuda.empty_cache()
    print(f"[select] SAM on {len(prompts)} views in {time.time() - t1:.0f}s")

    sel = (fg >= 2) & (fg >= 1.5 * bgv) & (opacity > 0.05)
    print(f"[select] {sel.sum()} Gaussians voted object")
    if sel.sum() < 50:
        sys.exit("[select] almost nothing selected; pass --point U V --point_view I on the object")
    sel = largest_blob(xyz, sel)

    # 4. Fire box: cube around the object, object near the bottom so flames have room to rise.
    pts = xyz[sel]
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    size = float((hi - lo).max())
    side = size * args.box_scale
    centre = (lo + hi) / 2
    box_min = np.array([centre[0] - side / 2, centre[1] - side / 2, lo[2] - 0.08 * side])
    box_max = box_min + side
    dims = args.dims
    vs = side / dims
    inside = np.all((xyz >= box_min) & (xyz < box_max), axis=1)
    mask = sel & inside
    ijk = np.clip(((xyz[mask] - box_min) / vs).astype(np.int64), 0, dims - 1)
    voxel = np.zeros((dims, dims, dims), np.int32)
    voxel[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 1
    material = voxel.astype(np.int64) * (WOOD + 1)
    print(f"[select] object size {size:.3f}, fire box side {side:.3f}, voxel {vs:.4f}, {voxel.sum()} fuel voxels")

    # Ignition: the selected point nearest the anchor (so it sits on fuel).
    ign = pts[np.argmin(((pts - anchor) ** 2).sum(1))]
    ign_r = max(args.ignite_radius * size, 4 * vs)

    # Render camera: the view that shows the whole fire box largest, object near the centre.
    corners = np.array([[box_min[0] if a else box_max[0], box_min[1] if b else box_max[1], lo[2] if c else hi[2]]
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    best, best_score = n // 2, -1e9
    with torch.no_grad():
        ct = torch.tensor(corners, dtype=torch.float32, device="cuda")
        for i, c in enumerate(cams):
            u, v, z = (t.cpu().numpy() for t in project(ct, c))
            W, H = c.image_width, c.image_height
            if (z <= 0).any():
                continue
            inside_frac = np.mean((u > 0) & (u < W) & (v > 0) & (v < H))
            area = (np.ptp(np.clip(u, 0, W)) * np.ptp(np.clip(v, 0, H))) / (W * H)
            score = area + 2.0 * inside_frac
            if score > best_score:
                best, best_score = i, score

    m = args.model_path
    np.save(os.path.join(m, "voxel_grid.npy"), voxel)
    np.save(os.path.join(m, "material_grid.npy"), material)
    torch.save(torch.from_numpy(ijk), os.path.join(m, "indices_pts_in_grids.pth"))
    torch.save(torch.from_numpy(mask), os.path.join(m, "mask_pts_in_grids.pth"))
    np.save(os.path.join(m, "points_burnability_knn.npy"), np.where(sel, 0, 1).astype(np.int64))
    np.save(os.path.join(m, "points_materials_knn.npy"), np.full(len(xyz), WOOD, np.int64))
    grid_cfg = {"bounding_box": {"min": box_min.tolist(), "max": box_max.tolist()},
                "voxel_grid": {"dims": [dims] * 3, "voxel_size": float(vs)}}
    with open(os.path.join(m, "simulation_voxel.yaml"), "w") as f:
        yaml.safe_dump(grid_cfg, f, sort_keys=False)

    with open(args.config_file) as f:
        cfg = yaml.safe_load(f)
    cfg.update(grid_cfg)
    cfg["extract_voxel"] = {"bbox_min": lo.tolist(), "bbox_max": hi.tolist(), "scale_factor": args.box_scale, "voxel_size": dims}
    cfg["ignition"] = {"center": [float(x) for x in ign], "radius": float(ign_r)}
    cfg.setdefault("render_camera", int(best))
    with open(args.config_file, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Preview: SAM masks per view, and the fuel points + ignition drawn on the render camera.
    previews = [cv2.resize(p, previews[0].shape[1::-1]) for p in previews]
    previews += [np.zeros_like(previews[0])] * (-len(previews) % 6)
    rows = [np.concatenate(previews[k:k + 6], 1) for k in range(0, len(previews), 6)]
    cv2.imwrite(os.path.join(out_dir, "sam_views.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    print(f"[select] render camera {cfg['render_camera']}, ignition at {np.round(ign, 3)} r={ign_r:.3f}")
    print(f"[select] wrote fuel grid + {args.config_file} in {time.time() - t0:.0f}s total")
    np.save(os.path.join(out_dir, "fuel_points.npy"), xyz[mask])


if __name__ == "__main__":
    main()
