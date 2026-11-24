"""Fire volume renderer v2: emission-absorption ray marching with fixed steps inside the fire box.

Differences from rendering/volume_utils.render_image_fire_smoke (the frozen reference):
  * opacity is continuous in the fuel amount (reference: binary, any fuel > 0 gets full sigma_a)
  * emission follows Kirchhoff's law, weight = T_in * (1 - exp(-sigma*dt)); it can never exceed the
    blackbody radiance of the local temperature, so the core cannot blow out to flat yellow
  * exact exponential transmittance (reference: (1 - sigma*dt) product, wrong at large sigma*dt, and it
    drops one sample's absorption at every batch boundary)
  * rays are clipped to the fire box and sampled at `n_steps` uniform steps (reference: ~1150 samples over
    the whole near..far range, 70 % of the time spent in importance sampling)
  * colour: Planck radiance -> XYZ (CIE 1931 table) normalised so the PEAK flame temperature has Y = 1,
    von Kries (CAT02) white balance from `wb_kelvin` to D65, linear sRGB
"""
import torch
from torch.nn import functional as F

_H, _C, _K = 6.62607015e-34, 299792458.0, 1.380649e-23
_D65 = (0.95047, 1.0, 1.08883)
_lut_cache = {}


def build_colour_lut(converter, scale_ratio, wb_kelvin=3500.0, n=1024):
    """LUT[i] = linear-sRGB radiance of a blackbody, index i <-> normalised temperature i/(n-1) * scale_ratio."""
    key = (str(converter.device), float(converter.T_max), float(scale_ratio), float(wb_kelvin), n)
    if key in _lut_cache:
        return _lut_cache[key]
    lam = converter.wavelengths.detach().double().cpu() * 1e-9
    cmf = converter.cmf.detach().double().cpu()
    M = converter.M_CAT02.detach().double().cpu()
    Minv = torch.linalg.inv(M)
    to_srgb = converter.M_XYZ_to_sRGB.detach().double().cpu()

    def planck_xyz(T):
        b = 2 * _H * _C**2 / lam**5 / torch.expm1(_H * _C / (lam * _K * T))
        return (b[:, None] * cmf).sum(0)

    kelvin = 273.0 + torch.linspace(0, 1, n, dtype=torch.float64) * float(scale_ratio) * float(converter.T_max)
    xyz = torch.stack([planck_xyz(float(T)) for T in kelvin])
    peak = planck_xyz(273.0 + float(scale_ratio) * float(converter.T_max))
    xyz = xyz / peak[1]                                        # peak flame temperature has luminance Y = 1
    white_src = planck_xyz(float(wb_kelvin))
    white_src = white_src / white_src[1]
    gain = (torch.tensor(_D65, dtype=torch.float64) @ M.T) / (white_src @ M.T)
    rgb = (((xyz @ M.T) * gain) @ Minv.T) @ to_srgb.T          # CAT02 adaptation then XYZ -> linear sRGB
    lut = rgb.clamp(min=0).float().to(converter.device)
    _lut_cache[key] = lut
    return lut


def _lut_lookup(lut, x):
    """Linear interpolation of the colour LUT at normalised temperature x in [0, 1] (fuel2temp output)."""
    n = lut.shape[0]
    f = (x.clamp(0, 1) * (n - 1))
    i0 = f.floor().long().clamp(0, n - 2)
    w = (f - i0).unsqueeze(-1)
    return lut[i0] * (1 - w) + lut[i0 + 1] * w


def _aces(x, exposure):
    x = x * exposure
    return torch.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def _srgb_encode(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def march_fire(rays_o, rays_d, query_tensor, bounding_box, converter, fuel2temp, near, far, depth=None, *,
               n_steps=128, sigma_a=1.0, intensity=1.0, scale_ratio=0.12, wb_kelvin=3500.0,
               smoke_strength=0.0, smoke_threshold=0.6, exposure=0.8, tonemap=True, edge_fade=0.0,
               max_samples_per_chunk=6_000_000):
    """Returns (rgb [H,W,3], transmittance [H,W,1]). rgb is a display-referred fire layer in [0,1] when `tonemap`,
    else raw linear-light radiance (peak flame radiance = `intensity`)."""
    dev = rays_o.device
    H, W = rays_o.shape[:2]
    o_all, d_all = rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)
    dep_all = None if depth is None else depth.reshape(-1).to(dev).float()
    bmin = torch.tensor(bounding_box["min"], dtype=torch.float32, device=dev)
    bmax = torch.tensor(bounding_box["max"], dtype=torch.float32, device=dev)
    vol = torch.cat([query_tensor, fuel2temp(query_tensor)], dim=1)            # [1, 2, Z, Y, X]: fuel, temperature
    lut = build_colour_lut(converter, scale_ratio, wb_kelvin)
    s_frac = (torch.arange(n_steps, device=dev, dtype=torch.float32) + 0.5) / n_steps
    out_rgb = torch.zeros(H * W, 3, device=dev)
    out_T = torch.ones(H * W, 1, device=dev)
    chunk = max(1, max_samples_per_chunk // n_steps)

    for i in range(0, H * W, chunk):
        o, d = o_all[i:i + chunk], d_all[i:i + chunk]
        inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
        ta, tb = (bmin - o) * inv, (bmax - o) * inv
        t0 = torch.minimum(ta, tb).amax(-1).clamp(min=near)
        t1 = torch.maximum(ta, tb).amin(-1).clamp(max=far)
        if dep_all is not None:
            t1 = torch.minimum(t1, dep_all[i:i + chunk])
        length = (t1 - t0).clamp(min=0)
        dt = length / n_steps
        t = t0[:, None] + length[:, None] * s_frac                              # [R, N]
        p = o[:, None, :] + d[:, None, :] * t[..., None]
        pn = (p - bmin) / (bmax - bmin) * 2.0 - 1.0
        smp = F.grid_sample(vol, pn.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="zeros", align_corners=True)
        R = o.shape[0]
        fuel = smp[0, 0].reshape(R, n_steps).clamp(0, 1)
        temp = smp[0, 1].reshape(R, n_steps)
        if edge_fade > 0:
            # Hides the hard cut where the simulated fire meets the edge of its domain: fuel fades out smoothly over the
            # outer `edge_fade` fraction (of the half-width) of the box. The real fix is a bigger simulation domain.
            w = ((1.0 - pn.abs()).clamp(0, 1) / edge_fade).clamp(0, 1)
            fuel = fuel * (w * w * (3 - 2 * w)).prod(-1)
        tau_f = sigma_a * fuel * dt[:, None]                                    # flame absorption per step
        if smoke_strength > 0:
            smoke = (fuel / smoke_threshold).clamp(0, 1) * (fuel < smoke_threshold)
            tau_s = smoke_strength * smoke * dt[:, None]
        else:
            tau_s = torch.zeros_like(tau_f)
        tau = tau_f + tau_s
        cum = torch.cumsum(tau, dim=1)
        T_in = torch.exp(-(cum - tau))                                          # transmittance before each step
        alpha = -torch.expm1(-tau_f)                                            # only the flame emits
        col = _lut_lookup(lut, temp)                                            # temp is already normalised 0..1
        out_rgb[i:i + chunk] = ((T_in * alpha).unsqueeze(-1) * col).sum(1) * intensity
        out_T[i:i + chunk] = torch.exp(-cum[:, -1:])

    rgb = out_rgb.view(H, W, 3)
    if tonemap:
        rgb = _srgb_encode(_aces(rgb, exposure)).clamp(0, 1)
    return rgb, out_T.view(H, W, 1)
