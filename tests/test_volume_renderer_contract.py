"""Contract tests for the fire volume renderer, on synthetic scenes with known answers.

Every renderer registered in RENDERERS must pass the same tests: a faster rewrite is only acceptable
if it is indistinguishable from the reference on these properties.
"""
import math

import numpy as np
import pytest
import torch

from helpers import RENDERERS, STRENGTH, render, slab_field

pytestmark = pytest.mark.gpu


@pytest.fixture(params=list(RENDERERS))
def name(request):
    return request.param


@pytest.fixture
def R(name):
    return RENDERERS[name]


def reference_keeps_flaw(name, flaw_is_absent):
    """The frozen reference must STILL show its known flaw; every other renderer must not have it."""
    if name == "reference":
        assert not flaw_is_absent, "the reference renderer changed: it no longer shows its documented flaw"
    else:
        assert flaw_is_absent


def go(R, converter, fuel2temp, device, field, **kw):
    return render(R, field, converter, fuel2temp, device, **kw)


# ---- geometry / physics with analytic answers ------------------------------------------------------------------
def test_empty_volume_emits_nothing_and_is_fully_transparent(R, converter, fuel2temp, device):
    rgb, T = go(R, converter, fuel2temp, device, np.zeros((32, 32, 32), np.float32))
    assert rgb.abs().max().item() < 1e-6
    assert torch.allclose(T, torch.ones_like(T))


def test_homogeneous_slab_transmittance_matches_beer_lambert(R, converter, fuel2temp, device):
    sigma, L, n_grid = 0.3, 1.0, 64
    voxel = 2.0 / (n_grid - 1)
    _, T = go(R, converter, fuel2temp, device, slab_field(n_grid), sigma_a=sigma)
    expected = math.exp(-sigma * L)
    # trilinear interpolation can widen the slab by at most one voxel per side
    assert abs(T.mean().item() - expected) < 0.01 + sigma * 2 * voxel


def test_transmittance_is_a_valid_probability(R, converter, fuel2temp, device):
    rng = np.random.default_rng(0)
    f = rng.random((24, 24, 24)).astype(np.float32)
    _, T = go(R, converter, fuel2temp, device, f, sigma_a=2.0, H=6, W=6, half=0.7)
    assert T.min().item() >= 0.0 and T.max().item() <= 1.0 + 1e-6


def test_thicker_medium_is_never_more_transparent(R, converter, fuel2temp, device):
    Ts = [go(R, converter, fuel2temp, device, slab_field(64, 0.5 - h, 0.5 + h))[1].mean().item() for h in (0.05, 0.15, 0.25)]
    assert Ts[0] >= Ts[1] >= Ts[2]


def test_fire_behind_the_scene_depth_is_hidden(R, converter, fuel2temp, device):
    # slab spans world z in [-0.5, 0.5] -> t in [2.5, 3.5]; a surface at t=2.0 hides all of it
    rgb, T = go(R, converter, fuel2temp, device, slab_field(), depth=2.0)
    assert rgb.abs().max().item() < 1e-6
    assert torch.allclose(T, torch.ones_like(T))


def test_surface_inside_the_fire_shows_only_the_part_in_front(R, converter, fuel2temp, device):
    full, _ = go(R, converter, fuel2temp, device, slab_field(), depth=10.0)
    half, _ = go(R, converter, fuel2temp, device, slab_field(), depth=3.0)
    assert 0 < half.mean().item() < full.mean().item()


def test_smoke_pass_output_is_a_displayable_image(R, converter, fuel2temp, device):
    rng = np.random.default_rng(1)
    rgb, _ = go(R, converter, fuel2temp, device, rng.random((24, 24, 24)).astype(np.float32), render_smoke=True, H=6, W=6, half=0.7)
    assert torch.isfinite(rgb).all() and rgb.min().item() >= 0.0 and rgb.max().item() <= 1.0


# ---- properties an optimised renderer relies on ------------------------------------------------------------------
def test_deterministic(R, converter, fuel2temp, device):
    f = slab_field(32, value=0.7)
    a, _ = go(R, converter, fuel2temp, device, f)
    b, _ = go(R, converter, fuel2temp, device, f)
    assert torch.equal(a, b)


def test_sampling_far_outside_the_box_changes_nothing(R, converter, fuel2temp, device):
    """Licenses ray-box clipping: samples outside the fire box must contribute exactly zero."""
    f = slab_field(32, value=0.7)
    a, Ta = go(R, converter, fuel2temp, device, f, near=2.0, far=4.0, n=801)       # step 0.0025
    b, Tb = go(R, converter, fuel2temp, device, f, near=0.5, far=6.0, n=2201)      # same step, wider range
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(Ta, Tb, atol=1e-5)


# ---- pre-existing flaws the current renderer is KNOWN to have; they define the work to do -------------------------
def test_result_does_not_depend_on_sample_batching(name, R, converter, fuel2temp, device):
    """Known flaw of the reference: update_transmittance() drops the last sample's absorption at every batch boundary."""
    f = slab_field(32, value=0.7)
    one, T1 = go(R, converter, fuel2temp, device, f, n=800, batch_size=800)
    many, T2 = go(R, converter, fuel2temp, device, f, n=800, batch_size=100)
    reference_keeps_flaw(name, torch.allclose(T1, T2, atol=1e-4) and torch.allclose(one, many, rtol=1e-3, atol=1e-6))


def test_opacity_follows_fuel_amount(name, R, converter, fuel2temp, device):
    """Thin fuel must be more transparent than dense fuel. Known flaw of the reference: density is binary
    (any voxel with fuel > 0 gets the full sigma_a, volume_utils.py line ~220)."""
    _, T_thin = go(R, converter, fuel2temp, device, slab_field(64, value=0.05))
    _, T_dense = go(R, converter, fuel2temp, device, slab_field(64, value=1.0))
    reference_keeps_flaw(name, T_thin.mean().item() > T_dense.mean().item() + 0.05)


@pytest.mark.parametrize("fuel", [0.5, 0.7, 0.9])
def test_flame_hue_obeys_blackbody_ordering(name, R, converter, fuel2temp, device, fuel):
    """Thermal emission below ~6500 K is red >= green >= blue. Green beating red is not fire."""
    rgb, _ = go(R, converter, fuel2temp, device, slab_field(64, value=fuel), strength=STRENGTH[name])
    r, g, b = (rgb[..., i].mean().item() for i in range(3))
    assert r >= g - 1e-3 and g >= b - 1e-3, f"R={r:.3f} G={g:.3f} B={b:.3f}"
