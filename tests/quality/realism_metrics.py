"""Objective 'does this look like fire or a heat map' metrics.

All colour science is computed here from first principles (Planck's law + the repo's CIE 1931 table +
the standard sRGB matrix), so the metrics do not depend on the renderer under test.
"""
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_H, _C, _K = 6.62607015e-34, 299792458.0, 1.380649e-23
_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
_cmf_cache = None


def _cmf():
    global _cmf_cache
    if _cmf_cache is None:
        a = np.loadtxt(os.path.join(REPO, "simulation", "cie-cmf.txt"), usecols=(0, 1, 2, 3))
        _cmf_cache = (a[:, 0] * 1e-9, a[:, 1:4])
    return _cmf_cache


def planck_xyz(T):
    lam, cmf = _cmf()
    b = 2 * _H * _C**2 / lam**5 / np.expm1(_H * _C / (lam * _K * T))
    return (b[:, None] * cmf).sum(0)


def _uv_from_xyz(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    d = X + 15 * Y + 3 * Z
    return np.stack([4 * X / d, 6 * Y / d], -1)  # CIE 1960 (u, v): the space Duv is defined in


def locus_uv(t_min=1000.0, t_max=10000.0, n=600):
    return _uv_from_xyz(np.stack([planck_xyz(T) for T in np.linspace(t_min, t_max, n)]))


def srgb_to_linear(c8):
    c = np.asarray(c8, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def duv_to_planckian(rgb8):
    """Distance in CIE 1960 uv from each pixel's chromaticity to the blackbody locus (1000-10000 K)."""
    px = np.asarray(rgb8).reshape(-1, 3)
    xyz = srgb_to_linear(px) @ _SRGB_TO_XYZ.T
    ok = xyz.sum(1) > 1e-4
    out = np.full(len(px), np.nan)
    if ok.any():
        uv = _uv_from_xyz(xyz[ok])
        loc = locus_uv()
        out[ok] = np.sqrt(((uv[:, None, :] - loc[None, :, :]) ** 2).sum(-1)).min(1)
    return out


def flame_mask(render8, photo8, thresh=40.0):
    """Pixels changed by the effect: mean abs difference to the fire-free photo above `thresh` (0-255)."""
    return np.abs(render8.astype(np.float32) - photo8.astype(np.float32)).mean(-1) > thresh


def frame_metrics(render8, photo8, thresh=40.0):
    m = flame_mask(render8, photo8, thresh)
    n = int(m.sum())
    res = {"flame_px": n, "flame_area_frac": n / m.size}
    if n == 0:
        return res
    px = render8[m].astype(np.int32)
    R, G, B = px[:, 0], px[:, 1], px[:, 2]
    luma = (0.2126 * R + 0.7152 * G + 0.0722 * B) / 255.0
    d = duv_to_planckian(px)
    res.update({
        "white_clip_frac": float(((R >= 245) & (G >= 245) & (B >= 245)).mean()),
        "yellow_clip_frac": float(((R >= 245) & (G >= 245) & (B < 200)).mean()),
        # A blackbody below ~6500 K always has R >= G >= B. Green beating red cannot be thermal emission.
        "green_dominant_frac": float((G > R + 8).mean()),
        "median_duv": float(np.nanmedian(d)),
        "p90_duv": float(np.nanpercentile(d, 90)),
        "texture_std": float(luma.std()),
    })
    return res
