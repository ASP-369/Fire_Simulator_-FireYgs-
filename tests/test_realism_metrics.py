"""Tests of the measuring instrument itself: a metric that is not verified proves nothing."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "quality"))
import realism_metrics as rm  # noqa: E402


def _blackbody_rgb8(T):
    lin = np.linalg.solve(rm._SRGB_TO_XYZ, rm.planck_xyz(T))
    lin = lin / lin.max()  # normalise brightness only
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("T", [2500, 3000, 4000, 5000])
def test_true_blackbody_colours_have_near_zero_duv(T):
    assert rm.duv_to_planckian(_blackbody_rgb8(T))[0] < 0.006


def test_pure_green_is_far_from_the_locus():
    assert rm.duv_to_planckian(np.array([0, 255, 0], np.uint8))[0] > 0.05


def test_neon_yellow_green_is_flagged_but_orange_is_not():
    neon = np.array([200, 255, 0], np.uint8)
    orange = _blackbody_rgb8(2500)
    assert rm.duv_to_planckian(neon)[0] > 5 * rm.duv_to_planckian(orange)[0] + 0.01


def test_black_pixels_are_excluded_not_crashing():
    assert np.isnan(rm.duv_to_planckian(np.zeros((1, 3), np.uint8))[0])


def test_flame_mask_selects_exactly_the_changed_pixels():
    photo = np.full((20, 20, 3), 100, np.uint8)
    render = photo.copy()
    render[5:10, 5:10] = (250, 160, 30)
    m = rm.flame_mask(render, photo)
    assert m.sum() == 25 and m[5:10, 5:10].all()


def test_frame_metrics_known_values():
    photo = np.full((20, 20, 3), 100, np.uint8)
    render = photo.copy()
    render[:10, :10] = (255, 255, 0)  # 100 px of neon yellow: clipped R,G, green not dominant
    render[10:, :10] = (60, 220, 60)  # 100 px of green-dominant
    r = rm.frame_metrics(render, photo)
    assert r["flame_px"] == 200
    assert r["yellow_clip_frac"] == pytest.approx(0.5)
    assert r["green_dominant_frac"] == pytest.approx(0.5)
    assert r["white_clip_frac"] == 0.0


def test_no_change_gives_no_flame():
    photo = np.full((8, 8, 3), 90, np.uint8)
    assert rm.frame_metrics(photo.copy(), photo)["flame_px"] == 0
