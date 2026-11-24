"""Benchmark + golden image for the REFERENCE fire pass (the code path rendering/renderer_with_fire.py runs).

  python tests/bench/bench_fire_pass.py [--scene my_scene] [--frame 150] [--camera 102] [--runs 3]

Writes tests/baselines/reference_<gpu>.json (committed) and tests/golden/ (git-ignored, large).
The fire-pass code below is a deliberate FROZEN COPY of renderer_with_fire.py lines ~225-262, so it keeps
measuring the original algorithm even after the real renderer is rewritten.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from rendering.volume_utils import (batched_importance_sample_nerf_vmap, batched_importance_sample_nerf_vmap_chunked,  # noqa: E402
                                    render_coarse_image_XYZ, render_image_fire_smoke)
from simulation.color_mapping import TemperatureToRGB  # noqa: E402
from simulation.fuel_temperature import FuelToTemperatureLUT  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="my_scene")
p.add_argument("--frame", type=int, default=150)
p.add_argument("--camera", type=int, default=102)
p.add_argument("--runs", type=int, default=3)
a = p.parse_args()
dev = "cuda"

cfg = yaml.safe_load(open(os.path.join(REPO, "arguments", f"{a.scene}.yaml")))
args = SimpleNamespace(**cfg)
args.sigma_a = getattr(args, "sigma_a", 1.0)
args.dual_smoke = False
fuel = np.load(os.path.join(REPO, "output", a.scene, "sim_output", "fuel", f"fuel_{a.frame}.npz"))["arr_0"]
query = torch.from_numpy(fuel).float().to(dev).unsqueeze(-1).permute(3, 2, 1, 0).unsqueeze(0)
cam = json.load(open(os.path.join(REPO, "output", a.scene, "cameras.json")))[a.camera]
W, H = cam["width"], cam["height"]
c2w = torch.tensor(cam["rotation"], dtype=torch.float32, device=dev)
ys, xs = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
d_cam = torch.stack([(xs - W / 2) / cam["fx"], (ys - H / 2) / cam["fy"], torch.ones_like(xs)], -1)
rays_d = torch.nn.functional.normalize(d_cam @ c2w.T, dim=-1)
rays_o = torch.tensor(cam["position"], dtype=torch.float32, device=dev).expand(H, W, 3).contiguous()
conv, f2t = TemperatureToRGB(T_max=cfg["T_white"], device=dev), FuelToTemperatureLUT(device=dev)
scale_ratio = float(cfg["T_max"] / cfg["T_white"])


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def reference_fire_pass(phases=None):
    near, far = args.near, args.far
    nc, nf = args.num_samples_coarse, args.num_samples_fine
    fire = torch.zeros((3, H, W), device=dev)
    trans = torch.zeros((H, W, 1), device=dev)
    for s in range(0, W, 64):
        e = min(s + 64, W)
        ro, rd = rays_o[:, s:e], rays_d[:, s:e]
        t0 = sync()
        t_c = torch.linspace(near, far, nc, device=dev).view(1, 1, nc)
        fuel_s = render_coarse_image_XYZ(ro, rd, nc, t_c, query, is_norm_samples=True, args=args) + 1e-6
        t1 = sync()
        sm = getattr(args, "sampling_smooth_factor", 0.3)
        if nf > 1024:
            t_f = batched_importance_sample_nerf_vmap_chunked(t_c, fuel_s, num_samples=nf, smooth_factor=sm,
                                                              chunk_size=getattr(args, "sampling_chunk_size", 32))
        else:
            t_f = batched_importance_sample_nerf_vmap(t_c, fuel_s, num_samples=nf, smooth_factor=sm)
        t2 = sync()
        comb, _ = torch.sort(torch.cat([t_f, t_c.expand(t_f.shape[0], t_f.shape[1], nc)], 2), dim=2)
        col, tr = render_image_fire_smoke(
            ro, rd, nf, comb, query, conv, batch_size=128, strength=args.strength, sigma_a=args.sigma_a, is_norm_samples=True,
            args=args, depth_map=None, scale_ratio=scale_ratio, smoke_strengh=args.smoke_strength, exposure=0.8, threshold=0.6,
            fuel2temp=f2t, render_smoke=args.render_smoke)
        t3 = sync()
        fire[:, :, s:e] = col.permute(2, 0, 1)
        trans[:, s:e, :] = tr
        if phases is not None:
            phases["coarse_sampling_s"] += t1 - t0
            phases["importance_sampling_s"] += t2 - t1
            phases["ray_march_s"] += t3 - t2
    return fire, trans


gpu = torch.cuda.get_device_name(0)
print(f"{gpu} | {W}x{H} | scene {a.scene} frame {a.frame} cam {a.camera} | samples {args.num_samples_coarse}+{args.num_samples_fine}")
reference_fire_pass()  # warm-up (CUDA context, kernels, allocator)
times = []
torch.cuda.reset_peak_memory_stats()
for _ in range(a.runs):
    t0 = sync()
    fire, trans = reference_fire_pass()
    times.append(sync() - t0)
peak = torch.cuda.max_memory_allocated() / 2**20
phases = {"coarse_sampling_s": 0.0, "importance_sampling_s": 0.0, "ray_march_s": 0.0}
reference_fire_pass(phases)
res = {
    "gpu": gpu, "width": W, "height": H, "scene": a.scene, "frame": a.frame, "camera": a.camera,
    "samples_per_ray": args.num_samples_coarse + args.num_samples_fine, "runs": a.runs,
    "fire_pass_median_s": float(np.median(times)), "fire_pass_min_s": float(np.min(times)), "fire_pass_max_s": float(np.max(times)),
    "peak_gpu_mem_mib": round(peak, 1), "phases_s": {k: round(v, 3) for k, v in phases.items()},
    "fire_layer_mean_rgb": [round(float(x), 5) for x in fire.mean((1, 2)).cpu()],
    "mean_transmittance": round(float(trans.mean()), 5),
}
print(json.dumps(res, indent=1))
os.makedirs(os.path.join(REPO, "tests", "baselines"), exist_ok=True)
os.makedirs(os.path.join(REPO, "tests", "golden"), exist_ok=True)
tag = gpu.replace(" ", "_").replace("/", "_")
json.dump(res, open(os.path.join(REPO, "tests", "baselines", f"reference_{tag}.json"), "w"), indent=1)
np.savez_compressed(os.path.join(REPO, "tests", "golden", f"ref_{a.scene}_f{a.frame}_c{a.camera}.npz"),
                    fire=fire.cpu().numpy().astype(np.float16), transmittance=trans.cpu().numpy().astype(np.float16))
