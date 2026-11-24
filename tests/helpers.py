"""Synthetic scenes with known analytic answers for the fire volume renderer."""
from types import SimpleNamespace

import numpy as np
import torch

# The renderer under test. A faster implementation must expose the same signature
# and is registered here so every contract test runs against both.
from rendering.volume_utils import render_image_fire_smoke as REFERENCE_RENDERER


from rendering.fire_march import march_fire  # noqa: E402


def v2_renderer(rays_o, rays_d, num_samples, t_vals, query_tensor, temp_converter, batch_size=0, strength=1.0,
                sigma_a=1.0, is_norm_samples=True, args=None, depth_map=None, debug_mask=False, scale_ratio=0.12,
                smoke_color=None, threshold=0.6, smoke_strengh=0.0, exposure=1.0, render_smoke=True,
                fuel2temp=None, color_field=None):
    """Adapter giving march_fire the reference signature. `strength` is the v2 intensity (peak flame radiance)."""
    H, W = rays_o.shape[:2]
    depth = None if depth_map is None else depth_map.reshape(H, W)
    return march_fire(rays_o, rays_d, query_tensor, args.bounding_box, temp_converter, fuel2temp,
                      float(t_vals[..., 0].min()), float(t_vals[..., -1].max()), depth, n_steps=128,
                      sigma_a=sigma_a, intensity=strength, scale_ratio=scale_ratio, exposure=exposure, tonemap=render_smoke)


RENDERERS = {"reference": REFERENCE_RENDERER, "v2": v2_renderer}
# a sensible 'strength' per renderer for tests that look at colour (reference: calibrated by hand, v2: peak radiance)
STRENGTH = {"reference": 0.01, "v2": 1.0}


def make_args(bmin=(-1.0, -1.0, -1.0), bmax=(1.0, 1.0, 1.0)):
    return SimpleNamespace(bounding_box={"min": list(bmin), "max": list(bmax)}, dual_smoke=False)


def field_to_tensor(f_xyz, device):
    """f[x, y, z] -> [1, 1, Z, Y, X], the layout scene_render_fire.py gives the renderer."""
    f = np.ascontiguousarray(np.asarray(f_xyz, dtype=np.float32))
    return torch.from_numpy(f).permute(2, 1, 0)[None, None].to(device)


def slab_field(n=64, lo=0.25, hi=0.75, value=1.0):
    """Cube of constant `value` over [lo, hi]^3 in normalised box coordinates (world [-0.5, 0.5] for the unit box)."""
    f = np.zeros((n, n, n), dtype=np.float32)
    a, b = int(round(lo * (n - 1))), int(round(hi * (n - 1)))
    f[a : b + 1, a : b + 1, a : b + 1] = value
    return f


def ortho_rays(device, H=4, W=4, half=0.2, z0=-3.0):
    """Parallel rays along +z that stay well inside the slab's xy footprint (no edge effects)."""
    ys, xs = torch.meshgrid(torch.linspace(-half, half, H), torch.linspace(-half, half, W), indexing="ij")
    o = torch.stack([xs, ys, torch.full_like(xs, z0)], -1).to(device)
    d = torch.zeros_like(o)
    d[..., 2] = 1.0
    return o, d


def uniform_t(rays_o, near, far, n):
    H, W = rays_o.shape[:2]
    return torch.linspace(near, far, n, device=rays_o.device).view(1, 1, n).expand(H, W, n).contiguous()


def render(renderer, fuel_xyz, converter, fuel2temp, device, *, near=2.0, far=4.0, n=800, sigma_a=0.3,
           strength=0.001, batch_size=128, depth=None, render_smoke=False, scale_ratio=0.12, H=4, W=4, half=0.2):
    o, d = ortho_rays(device, H, W, half)
    t = uniform_t(o, near, far, n)
    q = field_to_tensor(fuel_xyz, device)
    depth_map = None if depth is None else torch.full((H, W), float(depth), device=device)
    rgb, T = renderer(
        o, d, n, t, q, converter, batch_size=batch_size, strength=strength, sigma_a=sigma_a,
        is_norm_samples=True, args=make_args(), depth_map=depth_map, scale_ratio=scale_ratio,
        smoke_strengh=0.1, exposure=0.8, threshold=0.6, fuel2temp=fuel2temp, render_smoke=render_smoke,
    )
    return rgb, T
