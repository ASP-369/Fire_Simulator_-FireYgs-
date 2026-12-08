"""Fast mode: one command from a phone video of an object to a video of that object on fire (~10-15 min on
an RTX 4050 laptop), instead of the full 10-step pipeline (~2 h).

  python fast_fire.py --video output/Cabin_New.mp4 --scene cabin

Steps (each is timed; the report is output/<scene>/fast_fire_report.json):
  frames    ~80 sharp frames, long side <= 960 px                     (skipped if data/<scene>/sparse/0 exists)
  colmap    feature extraction, sequential matching, mapper, undistort (skipped likewise)
  train     PGSR Gaussians, 3000 iterations, compressed schedule
  select    fast_select_object.py: SAM in ~12 views + Gaussian voting -> fuel voxels, fire box, ignition
  simulate  Taichi fire simulation (simulation/fire_main.py)
  render    fire renderer v2 from a fixed training camera (rendering/scene_render_fire.py)
  video     frames -> output/<scene>/<scene>_fire.mp4

Fallback: if the run is not finished after --fallback_after seconds (default 600), fallback_video.py is
started in parallel and makes a generated flame video from one frame of the input with Gemini (Veo) or OpenAI
(keys from GEMINI_API_KEY / OPENAI_API_KEY or .env). The main run keeps going; both videos are reported at the end.

On Windows the GPU steps run in WSL (--wsl_distro, --venv); COLMAP runs on Windows (--colmap). On Linux every
step runs directly (activate the environment first).
"""
import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

import yaml

REPO = os.path.dirname(os.path.abspath(__file__))
IS_WIN = os.name == "nt"
STEPS = ["frames", "colmap", "train", "select", "simulate", "render", "video"]


def wsl_path(p):
    p = os.path.abspath(p)
    if IS_WIN and len(p) > 1 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p.replace("\\", "/")


class Runner:
    def __init__(self, a, log_path):
        self.a = a
        self.log_path = log_path
        self.t_start = time.time()
        self.times = {}
        self.proc = None

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.t_start) / 60:4.1f} min] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _run(self, argv, step):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {step}: {' '.join(argv)}\n")
            f.flush()
            self.proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
            code = self.proc.wait()
        if code != 0:
            tail = open(self.log_path, encoding="utf-8", errors="replace").read().splitlines()[-25:]
            raise SystemExit(f"\n[fast_fire] step '{step}' failed (exit {code}). Last log lines:\n" + "\n".join(tail))

    def gpu(self, cmd, step):
        """Run a shell command in the GPU Python environment (WSL on Windows)."""
        if IS_WIN:
            script = f"export PYTHONUNBUFFERED=1; source {self.a.venv}/bin/activate && cd {wsl_path(REPO)} && ({cmd}) 2>&1"
            self._run(["wsl.exe", "-d", self.a.wsl_distro, "--", "bash", "-lc", script], step)
        else:
            self._run(["bash", "-lc", f"cd {REPO} && {cmd}"], step)

    def host(self, argv, step):
        self._run(argv, step)

    def step(self, name, fn):
        t = time.time()
        self.log(f"--- {name} ...")
        fn()
        self.times[name] = round(time.time() - t, 1)
        self.log(f"--- {name} done in {self.times[name] / 60:.1f} min")


def extract_frames(video, out_dir, num, long_side):
    import cv2
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise SystemExit(f"cannot read video {video}")
    os.makedirs(out_dir, exist_ok=True)
    # One sequential pass (seeking in 4K HEVC costs a keyframe decode per seek): grab() every frame, but
    # retrieve/resize/score only ~4 candidates per segment, and keep the sharpest of each segment.
    bounds = [round(i * total / num) for i in range(num + 1)]
    seg_of, cand = {}, set()
    for si, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        for idx in range(s, max(e, s + 1), max(1, (e - s) // 4)):
            cand.add(idx)
            seg_of[idx] = si
    best = {}
    for idx in range(total):
        if not cap.grab():
            break
        if idx not in cand:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if max(h, w) > long_side:
            k = long_side / max(h, w)
            frame = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        score = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        si = seg_of[idx]
        if si not in best or score > best[si][0]:
            best[si] = (score, frame)
    for kept, si in enumerate(sorted(best)):
        cv2.imwrite(os.path.join(out_dir, f"{kept:05d}.jpg"), best[si][1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return len(best)


def model_num_images(model_dir):
    p = os.path.join(model_dir, "images.bin")
    if not os.path.exists(p):
        return 0
    with open(p, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def run_colmap(r, src):
    a = r.a
    colmap = a.colmap if a.colmap else "colmap"
    db = os.path.join(src, "distorted", "database.db")
    sparse = os.path.join(src, "distorted", "sparse")
    shutil.rmtree(os.path.join(src, "distorted"), ignore_errors=True)
    os.makedirs(sparse, exist_ok=True)
    inp = os.path.join(src, "input")
    r.host([colmap, "feature_extractor", "--database_path", db, "--image_path", inp,
            "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV",
            "--FeatureExtraction.use_gpu", "1"], "colmap features")
    r.host([colmap, "sequential_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "1",
            "--SequentialMatching.overlap", "12", "--SequentialMatching.loop_detection", "0"], "colmap matching")
    r.host([colmap, "mapper", "--database_path", db, "--image_path", inp, "--output_path", sparse], "colmap mapper")
    models = [d for d in glob.glob(os.path.join(sparse, "*")) if os.path.isdir(d)]
    if not models:
        raise SystemExit("[fast_fire] COLMAP produced no model; film a slower orbit around the object")
    best = max(models, key=model_num_images)
    n_in = len(glob.glob(os.path.join(inp, "*.jpg")))
    n_reg = model_num_images(best)
    r.log(f"COLMAP: {len(models)} model(s), using {os.path.basename(best)} with {n_reg}/{n_in} frames registered")
    if n_reg < 0.6 * n_in:
        r.log("WARNING: under 60% of frames registered; the 3D scene will be partial")
    for d in ("images", "sparse", "stereo"):
        shutil.rmtree(os.path.join(src, d), ignore_errors=True)
    r.host([colmap, "image_undistorter", "--image_path", inp, "--input_path", best,
            "--output_path", src, "--output_type", "COLMAP"], "colmap undistort")
    s0 = os.path.join(src, "sparse", "0")
    os.makedirs(s0, exist_ok=True)
    for f in os.listdir(os.path.join(src, "sparse")):
        if f != "0":
            shutil.move(os.path.join(src, "sparse", f), os.path.join(s0, f))


def write_config(a, cfg_path):
    with open(os.path.join(REPO, "arguments", "fast_fire.yaml")) as f:
        cfg = yaml.safe_load(f)
    out = f"output/{a.scene}"
    cfg.update({
        "dataset_name": a.scene, "scene": a.scene, "fire_sim_root": f"{out}/sim_output",
        "load_path": f"{out}/voxel_grid.npy",
        "load_path_indices_pts_in_grids": f"{out}/indices_pts_in_grids.pth",
        "load_path_mask_pts_in_grids": f"{out}/mask_pts_in_grids.pth",
        "sim_frames": a.sim_frames,
    })
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def train_downscale(src, long_side):
    import cv2
    imgs = sorted(glob.glob(os.path.join(src, "images", "*")))
    h, w = cv2.imread(imgs[0]).shape[:2]
    r = 1
    while max(h, w) / r > long_side:
        r *= 2
    return r


def start_fallback(r, a, src):
    """Launch the OpenAI flame-video fallback in the background (does not stop the main run)."""
    frames = sorted(glob.glob(os.path.join(src, "images", "*"))) or sorted(glob.glob(os.path.join(src, "input", "*")))
    if not frames:
        r.log("fallback: no frame to animate yet, skipped")
        return None
    ref = frames[len(frames) // 2]
    out = os.path.join(REPO, "output", a.scene, "fallback", f"{a.scene}_fire_ai.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    argv = [a.fallback_python or sys.executable, os.path.join(REPO, "fallback_video.py"),
            "--image", ref, "--out", out, "--object", a.object]
    r.log(f"fallback: main run not done after {a.fallback_after / 60:.1f} min -> starting AI fallback video ({out})")
    logf = open(os.path.join(REPO, "output", a.scene, "fallback", "fallback.log"), "a", encoding="utf-8")
    return subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO), out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", help="input video (not needed if data/<scene> already has COLMAP output)")
    p.add_argument("--scene", required=True, help="name used for data/<scene> and output/<scene>")
    p.add_argument("--object", default="the object", help="what is burning, for the fallback prompt, e.g. 'chair'")
    p.add_argument("--from_step", choices=STEPS, default=None, help="resume: reuse outputs of earlier steps")
    p.add_argument("--redo_colmap", action="store_true", help="re-extract frames and rerun COLMAP even if present")
    p.add_argument("--num_frames", type=int, default=80)
    p.add_argument("--frame_long_side", type=int, default=960)
    p.add_argument("--train_long_side", type=int, default=960)
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--sim_frames", type=int, default=160)
    p.add_argument("--point", type=float, nargs=2, default=None, help="object pixel U V (fractions) in --point_view")
    p.add_argument("--point_view", type=int, default=None)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config key, e.g. --set render_camera=40")
    p.add_argument("--fallback_after", type=float, default=600, help="seconds before starting the AI fallback video")
    p.add_argument("--no_fallback", action="store_true")
    p.add_argument("--fallback_python", default=None, help="python with the openai package (default: this one)")
    p.add_argument("--colmap", default=r"D:\Tools\colmap\COLMAP.bat" if IS_WIN else "colmap")
    p.add_argument("--wsl_distro", default="Ubuntu-22.04")
    p.add_argument("--venv", default="~/venvs/fierygs")
    a = p.parse_args()

    src = os.path.join(REPO, "data", a.scene)
    out = os.path.join(REPO, "output", a.scene)
    first = STEPS.index(a.from_step) if a.from_step else 0
    if first <= STEPS.index("train") and os.path.isdir(out):
        for d in ("point_cloud", "app_model", "sim_output", "render_output", "fast_select"):
            shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    r = Runner(a, os.path.join(out, "fast_fire.log"))
    cfg_path = os.path.join(out, "fast_fire.yaml")
    cfg_rel = f"output/{a.scene}/fast_fire.yaml"
    r.log(f"fast_fire: scene '{a.scene}', starting at step '{STEPS[first]}'")

    fallback = {}
    timer = None
    if not a.no_fallback:
        def fire_fallback():
            res = start_fallback(r, a, src)
            if res:
                fallback["proc"], fallback["out"] = res
        timer = threading.Timer(a.fallback_after, fire_fallback)
        timer.daemon = True
        timer.start()

    have_colmap = os.path.isdir(os.path.join(src, "sparse", "0")) and os.path.isdir(os.path.join(src, "images"))
    redo = a.redo_colmap or not have_colmap
    try:
        if first <= 0:
            if redo:
                if not a.video:
                    raise SystemExit("--video is required (no COLMAP output in data/<scene> yet)")
                def frames():
                    shutil.rmtree(os.path.join(src, "input"), ignore_errors=True)
                    k = extract_frames(a.video, os.path.join(src, "input"), a.num_frames, a.frame_long_side)
                    r.log(f"kept {k} frames")
                r.step("frames", frames)
            else:
                r.log("frames + colmap: reusing data/%s (pass --redo_colmap to rebuild)" % a.scene)
        if first <= 1 and redo:
            r.step("colmap", lambda: run_colmap(r, src))

        if first <= 2:
            write_config(a, cfg_path)
            it = a.iterations
            rs = train_downscale(src, a.train_long_side)
            r.step("train", lambda: r.gpu(
                f"python train_scene_PGSR.py -s data/{a.scene} -m output/{a.scene} -r {rs} --data_device cpu --auto_up "
                f"--config_file {cfg_rel} --iterations {it} --position_lr_max_steps {it} "
                f"--densify_until_iter {it // 2} --opacity_reset_interval {it} "
                f"--single_view_weight_from_iter {int(it * 0.4)} --multi_view_weight_from_iter {it + 1} "
                f"--test_iterations {it + 1} --save_iterations {it}", "train"))
        elif not os.path.exists(cfg_path):
            write_config(a, cfg_path)

        if first <= 3:
            extra = ""
            if a.point:
                extra = f" --point {a.point[0]} {a.point[1]}" + (f" --point_view {a.point_view}" if a.point_view is not None else "")
            r.step("select", lambda: r.gpu(
                f"python fast_select_object.py -m output/{a.scene} --config_file {cfg_rel}{extra}", "select"))

        if first <= 4:
            r.step("simulate", lambda: r.gpu(f"python -m simulation.fire_main --config_file {cfg_rel}", "simulate"))

        if first <= 5:
            shutil.rmtree(os.path.join(out, "render_output"), ignore_errors=True)
            r.step("render", lambda: r.gpu(
                f"python -m rendering.scene_render_fire -m output/{a.scene} --config_file {cfg_rel}", "render"))

        video = os.path.join(out, f"{a.scene}_fire.mp4")
        with open(cfg_path) as f:
            fps = yaml.safe_load(f).get("video_fps", 20)
        r.step("video", lambda: r.gpu(
            f"python fast_fire.py --_assemble output/{a.scene}/render_output/renders "
            f"output/{a.scene}/{a.scene}_fire.mp4 {fps}", "video"))
    finally:
        if timer:
            timer.cancel()

    total = time.time() - r.t_start
    report = {"scene": a.scene, "total_min": round(total / 60, 2), "steps_s": r.times, "video": video}
    flog = f"output/{a.scene}/fallback/fallback.log"
    if fallback:
        code = fallback["proc"].poll()
        state = "running" if code is None else "done" if code == 0 else "failed"
        report["fallback"] = {"video": fallback["out"], "state": state, "log": flog}
    with open(os.path.join(out, "fast_fire_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    r.log(f"DONE in {total / 60:.1f} min -> {video}")
    for k, v in r.times.items():
        r.log(f"    {k:9s} {v / 60:5.1f} min")
    if fallback:
        if state == "failed":
            lines = open(os.path.join(REPO, flog), encoding="utf-8", errors="replace").read().strip().splitlines()
            r.log(f"fallback FAILED: {lines[-1] if lines else '?'}")
        else:
            r.log(f"fallback {state} in the background -> {fallback['out']} (log: {flog})")


def assemble(frames_dir, out, fps):
    import imageio.v2 as imageio
    frames = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if not frames:
        raise SystemExit(f"no frames in {frames_dir}")
    first = imageio.imread(frames[0])
    h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    with imageio.get_writer(out, fps=float(fps), codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=1) as wr:
        for f in frames:
            wr.append_data(imageio.imread(f)[:h, :w, :3])
    print(f"wrote {out}: {len(frames)} frames at {fps} fps")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--_assemble":
        assemble(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
