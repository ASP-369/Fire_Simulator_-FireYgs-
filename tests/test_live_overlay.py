"""Geometry, paper measurement and fire simulation for the live overlay."""
import math
import time

import cv2
import numpy as np
import pytest
import torch

from live.board_tracker import BoardTracker
from live.fire_overlay import (PAPER_K0, PAPER_K1, FireSim, backproject_to_board, detect_paper_in_frame, make_sim_grid, order_corners,
                               pixel_rays, plane_hit, rasterise_polygon)
from test_live_board import K_TRUE, H, W, look_at_pose, synth


@pytest.mark.gpu
def test_pixel_to_table_round_trip(device):
    """Project known board points to pixels, then cast rays through those pixels: they must hit the same points."""
    R, t = look_at_pose(11, 20, 25)
    pts = np.array([[1.0, 1.0, 0], [6.5, 4.0, 0], [3.5, 2.5, 0], [0.2, 4.8, 0]], np.float32)
    px = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], t, K_TRUE, None)[0].reshape(-1, 2)
    o, d = pixel_rays(K_TRUE, (W, H), R, t, device)
    hit, ok = plane_hit(o, d, 0.0)
    for (u, v), p in zip(px, pts):
        got = hit[int(round(v)), int(round(u))].cpu().numpy()
        assert ok[int(round(v)), int(round(u))]
        assert np.abs(got - p[:2]).max() < 0.03, (got, p)          # sub-pixel rounding only


def test_backproject_matches_the_ray_cast():
    R, t = look_at_pose(12, -15, 30)
    pts = np.array([[0.0, 0.0, 0], [7.0, 5.0, 0], [2.0, 4.0, 0]], np.float32)
    px = cv2.projectPoints(pts, cv2.Rodrigues(R)[0], t, K_TRUE, None)[0].reshape(-1, 2)
    assert np.abs(backproject_to_board(px, K_TRUE, np.zeros(5), R, t) - pts[:, :2]).max() < 1e-4


def test_paper_outline_is_measured_in_board_units():
    """The synthetic sheet has a 0.5-square white margin: its corners are at (-0.5,-0.5) .. (7.5,5.5)."""
    R, t = look_at_pose(10, 12, 25)
    img = synth(R, t, table=70)
    tr = BoardTracker((W, H), K=K_TRUE)
    pose = tr.track(img)
    corners = detect_paper_in_frame(img, pose, tr)
    assert corners is not None
    poly = order_corners(backproject_to_board(corners, K_TRUE, np.zeros(5), pose["R"], pose["t"]))
    truth = np.array([[-0.5, -0.5], [7.5, -0.5], [7.5, 5.5], [-0.5, 5.5]])
    assert np.abs(poly - truth).max() < 0.1, poly


def test_order_corners_is_stable_under_input_permutation():
    sq = np.array([[10, 10], [90, 12], [88, 70], [8, 68]], float)
    ref = order_corners(sq)
    for k in range(4):
        assert np.allclose(order_corners(np.roll(sq, k, axis=0)), ref)
    assert np.allclose(order_corners(sq[::-1]), ref)


def test_polygon_raster_area_matches():
    poly = np.array([[1.0, 1.0], [9.0, 1.0], [9.0, 7.0], [1.0, 7.0]])
    grid = make_sim_grid(poly)
    m = rasterise_polygon(poly, grid)
    assert abs(m.sum() * grid["dx"] ** 2 - 8.0 * 6.0) / 48.0 < 0.06


@pytest.mark.gpu
def test_fire_sim_burns_the_paper_stably(device):
    poly = np.array([[1.0, 1.0], [9.0, 1.0], [9.0, 7.0], [1.0, 7.0]])
    grid = make_sim_grid(poly)
    sim = FireSim(poly, grid)
    occ0 = sim.occupancy()
    assert abs(float((occ0[:, :, PAPER_K0:PAPER_K1] > 0).sum()) / 2 * grid["dx"] ** 2 - 48.0) / 48.0 < 0.06
    t0 = time.time()
    sim.advance_to(120)
    per_step = (time.time() - t0) / 120
    fuel, occ = sim.fuel(), sim.occupancy()
    assert torch.isfinite(fuel).all() and torch.isfinite(occ).all()
    # the solver's decay `fuel - k*dt` can undershoot zero by at most k*dt = 0.012; the renderer clamps fuel to [0, 1]
    assert -0.02 <= fuel.min().item() and fuel.max().item() <= 1.0 + 1e-4
    assert fuel.max().item() > 0.5, "no flame after 120 steps"
    assert occ[:, :, PAPER_K0:PAPER_K1].sum() < occ0[:, :, PAPER_K0:PAPER_K1].sum(), "the paper did not burn"
    # flames rise (sim +z): the fuel centre of mass must be well above the paper layer
    k = torch.arange(fuel.shape[2], device=fuel.device, dtype=torch.float32)
    assert float((fuel.sum((0, 1)) * k).sum() / fuel.sum()) > PAPER_K1 + 3.0
    print(f"\nsim step {per_step * 1000:.1f} ms at {grid['dims']}")
    assert per_step < 0.25


@pytest.mark.gpu
def test_paper_outline_mask_is_exact_and_antialiased(device):
    from live.fire_overlay import FireRenderer

    poly = np.array([[1.0, 1.0], [9.0, 1.0], [9.0, 7.0], [1.0, 7.0]])
    grid = make_sim_grid(poly)
    r = FireRenderer(grid, rasterise_polygon(poly, grid), poly=poly)
    pts = torch.tensor([[5.0, 4.0], [1.0, 4.0], [0.8, 4.0], [10.0, 4.0], [5.0, 1.02], [5.0, 0.9]], device=device)
    inside = r._inside(pts[None])[0]
    assert inside[0] == 1.0                                   # centre
    assert abs(inside[1].item() - 0.5) < 1e-5                 # exactly on the edge
    assert inside[2] == 0.0 and inside[3] == 0.0              # outside
    assert 0.5 < inside[4].item() < 1.0 and inside[5] == 0.0  # just inside / just outside the top edge
    # the same polygon given in the opposite winding must behave identically
    r2 = FireRenderer(grid, rasterise_polygon(poly, grid), poly=poly[::-1].copy())
    assert torch.allclose(r2._inside(pts[None]), r._inside(pts[None]))
