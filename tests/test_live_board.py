"""Board tracking and lens calibration, on synthetic views with an exactly known camera (CPU only)."""
import math

import cv2
import numpy as np
import pytest

from live.board_tracker import BoardTracker, default_K, is_new_view, make_board, rotation_angle_deg

W, H = 1920, 1080
K_TRUE = default_K(W, H, 62.0)                      # deliberately different from the tracker's default 65 deg
PAD = 50


def look_at_pose(distance, yaw_deg, pitch_deg, roll_deg=0.0, shift=(0.0, 0.0)):
    """Board -> camera pose for a camera `distance` squares away, looking at the board centre (3.5, 2.5)."""
    centre = np.array([3.5, 2.5, 0.0])
    yaw, pitch, roll = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    Rx = cv2.Rodrigues(np.array([pitch, 0, 0]))[0]                 # R = I is a frontal view (board x right, y down, z away)
    Ry = cv2.Rodrigues(np.array([0, yaw, 0]))[0]
    Rz = cv2.Rodrigues(np.array([0, 0, roll]))[0]
    R = Rz @ Rx @ Ry
    t = -R @ centre + np.array([shift[0], shift[1], distance])
    return R, t


def synth(R, t, K=K_TRUE, noise=0.0, blur=0, occlude=None, seed=0, table=150):
    board = make_board()
    img = board.generateImage((700, 500), marginSize=0, borderBits=1)
    img = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ np.array([[0.01, 0, -PAD * 0.01], [0, 0.01, -PAD * 0.01], [0, 0, 1]])
    canvas = np.full((H, W), table, np.uint8)                        # table
    warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(img, 255), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    canvas[mask] = warped[mask]
    out = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    if occlude is not None:                                          # a 'hand' covering part of the image
        x0, y0, x1, y1 = occlude
        out[y0:y1, x0:x1] = (60, 80, 120)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if noise:
        out = np.clip(out.astype(np.float32) + np.random.default_rng(seed).normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return out


def check_pose(est, R, t, rot_tol_deg, t_tol_frac):
    assert est is not None, "board not found"
    assert rotation_angle_deg(est["R"], R) < rot_tol_deg, rotation_angle_deg(est["R"], R)
    assert np.linalg.norm(est["t"] - t) / np.linalg.norm(t) < t_tol_frac, (est["t"], t)


@pytest.fixture(scope="module")
def tracker():
    return BoardTracker((W, H), K=K_TRUE)


@pytest.mark.parametrize("dist,yaw,pitch", [(10, 0, 0), (12, 20, 25), (9, -30, 15), (16, 10, 40)])
def test_pose_is_recovered_accurately(tracker, dist, yaw, pitch):
    R, t = look_at_pose(dist, yaw, pitch)
    check_pose(tracker.track(synth(R, t)), R, t, rot_tol_deg=1.0, t_tol_frac=0.01)


def test_pose_survives_noise_and_blur(tracker):
    R, t = look_at_pose(11, 15, 20)
    check_pose(tracker.track(synth(R, t, noise=6.0, blur=1.2)), R, t, rot_tol_deg=2.0, t_tol_frac=0.02)


def test_pose_survives_a_hand_covering_part_of_the_board(tracker):
    R, t = look_at_pose(10, 10, 15)
    est = tracker.track(synth(R, t, occlude=(700, 300, 1250, 640)))
    check_pose(est, R, t, rot_tol_deg=2.0, t_tol_frac=0.03)
    assert est["n_markers"] < 17


@pytest.mark.parametrize("roll", [90, 180, 270])
def test_no_orientation_ambiguity_when_the_camera_is_rolled(tracker, roll):
    """Unique marker ids mean a rolled camera never mirrors or flips the board (a plain rectangle would)."""
    R, t = look_at_pose(11, 10, 20, roll_deg=roll)
    check_pose(tracker.track(synth(R, t)), R, t, rot_tol_deg=1.5, t_tol_frac=0.02)


def test_empty_scene_returns_none(tracker):
    assert tracker.track(np.full((H, W, 3), 120, np.uint8)) is None


def test_calibration_recovers_the_lens(tracker):
    rng = np.random.default_rng(7)
    views = []
    for k in range(14):
        R, t = look_at_pose(rng.uniform(8, 15), rng.uniform(-35, 35), rng.uniform(5, 40), rng.uniform(-20, 20),
                            shift=(rng.uniform(-1, 1), rng.uniform(-1, 1)))
        v = tracker.charuco_view(synth(R, t, noise=3.0, blur=0.8, seed=k))
        if v is not None:
            views.append(v)
    assert len(views) >= 10, f"only {len(views)} usable views"
    cal = BoardTracker((W, H))                               # starts from the wrong default lens
    K, dist, rms = cal.calibrate(views)
    assert rms < 1.0, rms
    assert abs(K[0, 0] - K_TRUE[0, 0]) / K_TRUE[0, 0] < 0.02, (K[0, 0], K_TRUE[0, 0])
    assert abs(K[0, 2] - K_TRUE[0, 2]) < 15 and abs(K[1, 2] - K_TRUE[1, 2]) < 15
    assert np.abs(dist[:2]).max() < 0.05                     # the synthetic lens has no distortion


def test_view_diversity_gate():
    R0, t0 = look_at_pose(10, 0, 20)
    R1, t1 = look_at_pose(10, 0, 21)                         # 1 degree away: duplicate
    R2, t2 = look_at_pose(10, 30, 20)                        # clearly different
    p = lambda R, t: {"R": R, "t": t}  # noqa: E731
    assert not is_new_view(p(R1, t1), [p(R0, t0)])
    assert is_new_view(p(R2, t2), [p(R0, t0)])
