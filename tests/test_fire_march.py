"""Physics and accuracy tests specific to the v2 renderer (rendering/fire_march.py)."""
import math
import time

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from helpers import field_to_tensor, make_args, ortho_rays, slab_field
from rendering.fire_march import build_colour_lut, march_fire

pytestmark = pytest.mark.gpu
BOX = make_args().bounding_box


def march(field, converter, fuel2temp, device, *, rays=None, near=2.0, far=4.0, **kw):
    o, d = rays if rays is not None else ortho_rays(device)
    return march_fire(o, d, field_to_tensor(field, device), BOX, converter, fuel2temp, near, far, **kw)


def test_optically_thin_emission_follows_kirchhoff(converter, fuel2temp, device):
    """Thin limit: radiance = sigma * fuel * L * B(T_peak). Checks emission, normalisation and density together."""
    sigma, fuel, L = 0.01, 0.7, 1.0                       # fuel 0.7 -> peak temperature (fuel2temp(0.7) == 1.0)
    rgb, _ = march(slab_field(64, value=fuel), converter, fuel2temp, device, sigma_a=sigma, tonemap=False, n_steps=256)
    expected = build_colour_lut(converter, 0.12)[-1].cpu().numpy() * sigma * fuel * L
    got = rgb.mean((0, 1)).cpu().numpy()
    assert np.allclose(got, expected, rtol=0.08, atol=1e-6), (got, expected)


def test_optically_thick_emission_follows_the_absorption_law(converter, fuel2temp, device):
    """Uniform-temperature slab: sum T_in*alpha*B = B*(1 - exp(-tau)). Catches a wrong T_in inside the emission sum
    (the final-transmittance test alone cannot)."""
    sigma, fuel, L = 3.0, 0.7, 1.0                        # tau = 2.1
    rgb, T = march(slab_field(64, value=fuel), converter, fuel2temp, device, sigma_a=sigma, tonemap=False, n_steps=256)
    peak = build_colour_lut(converter, 0.12)[-1].cpu().numpy()
    expected = peak * (1 - math.exp(-sigma * fuel * L))
    assert np.allclose(rgb.mean((0, 1)).cpu().numpy(), expected, rtol=0.06), (rgb.mean((0, 1)), expected)
    assert abs(T.mean().item() - math.exp(-sigma * fuel * L)) < 0.03


def test_intensity_scales_the_emission_linearly(converter, fuel2temp, device):
    f = slab_field(64, value=0.7)
    a, _ = march(f, converter, fuel2temp, device, sigma_a=0.5, tonemap=False, intensity=1.0)
    b, _ = march(f, converter, fuel2temp, device, sigma_a=0.5, tonemap=False, intensity=2.5)
    assert torch.allclose(b, 2.5 * a, rtol=1e-5, atol=1e-8) and a.max().item() > 0


def test_edge_fade_leaves_the_interior_untouched(converter, fuel2temp, device):
    f = slab_field(64, value=0.7)                          # slab spans normalised +-0.5, far from the box faces
    a, Ta = march(f, converter, fuel2temp, device, sigma_a=2.0, tonemap=False)
    b, Tb = march(f, converter, fuel2temp, device, sigma_a=2.0, tonemap=False, edge_fade=0.2)
    assert torch.allclose(a, b, atol=1e-7) and torch.allclose(Ta, Tb, atol=1e-7)


@pytest.mark.parametrize("thickness, max_ratio", [(1, 0.01), (2, 0.05)])  # measured: 0.001 and 0.028
def test_edge_fade_removes_fuel_at_the_box_faces(converter, fuel2temp, device, thickness, max_ratio):
    f = np.zeros((64, 64, 64), np.float32)
    for sl in (np.s_[:thickness], np.s_[-thickness:]):     # fuel only in the outermost shell of the box
        f[sl] = 0.7
        f[:, sl] = 0.7
        f[:, :, sl] = 0.7
    o, d = ortho_rays(device, 5, 5, half=0.9)
    kw = dict(rays=(o, d), near=1.0, far=5.0, sigma_a=3.0, tonemap=False, n_steps=256)
    raw, T0 = march(f, converter, fuel2temp, device, **kw)
    faded, T1 = march(f, converter, fuel2temp, device, edge_fade=0.2, **kw)
    assert raw.max().item() > 0 and T0.min().item() < 0.99   # the shell really is visible without the fade
    assert faded.max().item() < max_ratio * raw.max().item() and T1.min().item() > 0.98


@pytest.mark.parametrize("sigma", [0.5, 5.0, 500.0])
def test_emission_never_exceeds_peak_blackbody_radiance(converter, fuel2temp, device, sigma):
    """Compositing weights sum to <= 1, so no colour channel can exceed the hottest sample's radiance: no blow-out."""
    rgb, _ = march(slab_field(64, value=0.7), converter, fuel2temp, device, sigma_a=sigma, tonemap=False, n_steps=256)
    peak = build_colour_lut(converter, 0.12).max(0).values
    assert (rgb.amax((0, 1)) <= peak * 1.001).all()


def test_rays_that_miss_the_box_are_untouched(converter, fuel2temp, device):
    o, d = ortho_rays(device, half=0.2)
    o = o.clone()
    o[..., 0] += 5.0                                      # shifted far outside the box in x
    rgb, T = march(slab_field(32, value=0.7), converter, fuel2temp, device, rays=(o, d), sigma_a=3.0, tonemap=False)
    assert rgb.abs().max().item() == 0.0 and torch.equal(T, torch.ones_like(T))


def test_transmittance_is_exactly_exponential(converter, fuel2temp, device):
    f = slab_field(64, value=1.0)
    sigma = 4.0                                           # tau ~ 4: the reference's (1 - sigma*dt) product is visibly off here
    _, T = march(f, converter, fuel2temp, device, sigma_a=sigma, n_steps=512)
    assert abs(T.mean().item() - math.exp(-sigma * 1.0)) < 0.01 + sigma * 2 * (2 / 63) * math.exp(-sigma)


def _coherent_field(n=48, seed=3):
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.random((n, n, n)).astype(np.float32), 2.0)
    return ((f - f.min()) / (f.max() - f.min())).astype(np.float32)


def test_result_converges_as_steps_increase(converter, fuel2temp, device):
    """Quantifies the speed/accuracy trade-off of fixed stepping against a 512-step ground truth."""
    o, d = ortho_rays(device, 12, 12, half=0.6)
    f = _coherent_field()
    kw = dict(rays=(o, d), near=2.0, far=4.0, sigma_a=2.0, tonemap=False)
    truth, _ = march(f, converter, fuel2temp, device, n_steps=512, **kw)
    err = {}
    for n in (32, 64, 128, 256):
        got, _ = march(f, converter, fuel2temp, device, n_steps=n, **kw)
        err[n] = ((got - truth).norm() / truth.norm()).item()
    assert err[32] > err[64] > err[128] > err[256]
    assert err[128] < 0.03, err                            # the default step count is accurate to < 3 %


@pytest.mark.parametrize("wb", [3000.0, 3500.0, 4500.0])
def test_colour_lut_is_physical(converter, wb):
    lut = build_colour_lut(converter, 0.12, wb_kelvin=wb).cpu().numpy()
    luma = lut @ np.array([0.2126, 0.7152, 0.0722])
    assert (np.diff(luma) >= -1e-9).all(), "hotter must never be darker"
    assert (lut[:, 0] >= lut[:, 1] - 1e-9).all() and (lut[:, 1] >= lut[:, 2] - 1e-9).all(), "thermal colour: R >= G >= B"
    assert lut[0].max() < 1e-6, "ambient temperature must emit nothing visible"


def test_v2_is_much_faster_than_the_reference_on_a_full_frame(converter, fuel2temp, device):
    """Budget, not a benchmark: the reference needs ~9.6 s for this frame on the RTX 4050 (tests/baselines)."""
    H, W = 839, 468
    ys, xs = torch.meshgrid(torch.arange(H, device=device) + 0.5, torch.arange(W, device=device) + 0.5, indexing="ij")
    d = torch.nn.functional.normalize(torch.stack([(xs - W / 2) / 600, (ys - H / 2) / 600, torch.ones_like(xs)], -1), dim=-1)
    o = torch.zeros(H, W, 3, device=device)
    o[..., 2] = -5.0
    f = _coherent_field(128)
    q = field_to_tensor(f, device)
    run = lambda: march_fire(o, d, q, BOX, converter, fuel2temp, 1.0, 12.0, n_steps=128, sigma_a=2.0)  # noqa: E731
    run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    assert min(ts) < 1.5, f"v2 full frame took {min(ts):.3f}s (budget 1.5 s)"
