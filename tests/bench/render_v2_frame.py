"""Render one simulated frame with the v2 fire renderer, composite it over the photo, measure realism + speed.

  python tests/bench/render_v2_frame.py [--frame 150 --camera 102] [--sweep] [--sigma 2 --wb 3500 --intensity 1.5]
Compares against the reference golden layer written by bench_fire_pass.py.
"""
import argparse
import itertools
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests", "quality"))
from realism_metrics import frame_metrics  # noqa: E402
from rendering.fire_march import march_fire  # noqa: E402
from simulation.color_mapping import TemperatureToRGB  # noqa: E402
from simulation.fuel_temperature import FuelToTemperatureLUT  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="my_scene")
p.add_argument("--frame", type=int, default=150)
p.add_argument("--camera", type=int, default=102)
p.add_argument("--sigma", type=float, default=2.0)
p.add_argument("--wb", type=float, default=3500.0)
p.add_argument("--intensity", type=float, default=1.0)
p.add_argument("--exposure", type=float, default=0.8)
p.add_argument("--steps", type=int, default=128)
p.add_argument("--smoke", type=float, default=0.0)
p.add_argument("--sweep", action="store_true")
p.add_argument("--out", default=None, help="directory for composites")
a = p.parse_args()
dev = "cuda"

cfg = yaml.safe_load(open(os.path.join(REPO, "arguments", f"{a.scene}.yaml")))
fuel = np.load(os.path.join(REPO, "output", a.scene, "sim_output", "fuel", f"fuel_{a.frame}.npz"))["arr_0"]
query = torch.from_numpy(fuel).float().to(dev).unsqueeze(-1).permute(3, 2, 1, 0).unsqueeze(0)
cam = json.load(open(os.path.join(REPO, "output", a.scene, "cameras.json")))[a.camera]
W, H = cam["width"], cam["height"]
c2w = torch.tensor(cam["rotation"], dtype=torch.float32, device=dev)
ys, xs = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
rays_d = torch.nn.functional.normalize(torch.stack([(xs - W / 2) / cam["fx"], (ys - H / 2) / cam["fy"], torch.ones_like(xs)], -1) @ c2w.T, dim=-1)
rays_o = torch.tensor(cam["position"], dtype=torch.float32, device=dev).expand(H, W, 3).contiguous()
conv, f2t = TemperatureToRGB(T_max=cfg["T_white"], device=dev), FuelToTemperatureLUT(device=dev)
scale_ratio = float(cfg["T_max"] / cfg["T_white"])
photo8 = np.asarray(Image.open(os.path.join(REPO, "data", a.scene, "images", f"{a.camera:05d}.jpg")).convert("RGB"))
photo = torch.from_numpy(photo8).float().to(dev) / 255.0


def render(sigma, wb, intensity, exposure, steps, smoke):
    fire, T = march_fire(rays_o, rays_d, query, cfg["bounding_box"], conv, f2t, cfg["near"], cfg["far"], None, n_steps=steps,
                         sigma_a=sigma, intensity=intensity, scale_ratio=scale_ratio, wb_kelvin=wb, smoke_strength=smoke, exposure=exposure)
    return (fire + photo * T).clamp(0, 1)


def to8(x):
    return (x.clamp(0, 1) * 255).round().byte().cpu().numpy()


def timed(*args):
    render(*args)
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        render(*args)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts)


rows = []
ref_path = os.path.join(REPO, "tests", "golden", f"ref_{a.scene}_f{a.frame}_c{a.camera}.npz")
if os.path.exists(ref_path):
    g = np.load(ref_path)
    ref = (torch.from_numpy(g["fire"].astype(np.float32)).permute(1, 2, 0).to(dev) + photo * torch.from_numpy(g["transmittance"].astype(np.float32)).to(dev))
    m = frame_metrics(to8(ref), photo8)
    rows.append(("REFERENCE (tuned settings)", m, None, ref))

grid = (list(itertools.product([0.6, 1.2, 2.5, 5.0], [2800.0, 3500.0, 4500.0, 6500.0], [1.0, 2.0])) if a.sweep
        else [(a.sigma, a.wb, a.intensity)])
for sigma, wb, inten in grid:
    img = render(sigma, wb, inten, a.exposure, a.steps, a.smoke)
    rows.append((f"v2 sigma={sigma} wb={wb:.0f} I={inten}", frame_metrics(to8(img), photo8), None, img))

t_v2 = timed(*(grid[0][0], grid[0][1], grid[0][2], a.exposure, a.steps, a.smoke))
print(f"{torch.cuda.get_device_name(0)} | {W}x{H} | frame {a.frame} cam {a.camera} | v2 {a.steps} steps: {t_v2 * 1000:.0f} ms/frame (reference fire pass: ~9627 ms)")
print(f"{'setting':34s} {'area':>6s} {'ycl':>6s} {'wcl':>6s} {'grn':>5s} {'duv':>6s} {'p90':>6s} {'tex':>6s}")
for name, m, _, _ in rows:
    print(f"{name:34s} {m.get('flame_area_frac', 0):6.3f} {m.get('yellow_clip_frac', 0):6.3f} {m.get('white_clip_frac', 0):6.3f} "
          f"{m.get('green_dominant_frac', 0):5.3f} {m.get('median_duv', 0):6.4f} {m.get('p90_duv', 0):6.4f} {m.get('texture_std', 0):6.3f}")
if a.out:
    os.makedirs(a.out, exist_ok=True)
    for i, (name, m, _, img) in enumerate(rows):
        Image.fromarray(to8(img)).save(os.path.join(a.out, f"{i:02d}.png"))
    json.dump([{"i": i, "name": n, **m} for i, (n, m, _, _) in enumerate(rows)], open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
