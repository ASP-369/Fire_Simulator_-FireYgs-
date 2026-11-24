"""ChArUco board tracking and lens calibration for the live fire overlay.

Board coordinates: origin at the board's top-left outer corner, x right, y down, z = 0, unit = one square.
The pose returned is board -> camera (cv2 convention: x_cam = R * X + t).
"""
import math

import cv2
import numpy as np

BOARD_SQUARES = (7, 5)          # the printed board: 7 x 5 squares, 17 markers (ids 0..16)
MARKER_RATIO = 0.73             # marker side / square side; fitted on a real recording (pose error 13.2 px at 0.62 -> 4.3 px at 0.73)
DICTIONARY = cv2.aruco.DICT_5X5_50


def make_board(squares=BOARD_SQUARES, marker_ratio=MARKER_RATIO):
    return cv2.aruco.CharucoBoard(squares, 1.0, marker_ratio, cv2.aruco.getPredefinedDictionary(DICTIONARY))


def default_K(width, height, hfov_deg=65.0):
    f = (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def rotation_angle_deg(R_a, R_b):
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class BoardTracker:
    def __init__(self, image_size=(1920, 1080), K=None, dist=None, squares=BOARD_SQUARES, marker_ratio=MARKER_RATIO):
        self.board = make_board(squares, marker_ratio)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco = cv2.aruco.ArucoDetector(self.board.getDictionary(), params)
        self.charuco = cv2.aruco.CharucoDetector(self.board)
        self.obj_by_id = {int(i): p.reshape(4, 3).astype(np.float32)
                          for i, p in zip(self.board.getIds().ravel(), self.board.getObjPoints())}
        self.image_size = image_size
        self.K = default_K(*image_size) if K is None else np.asarray(K, dtype=np.float64)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)

    # ---- per-frame tracking -------------------------------------------------------------------------------------
    def detect_markers(self, bgr):
        corners, ids, _ = self.aruco.detectMarkers(bgr)
        return corners, (np.zeros(0, int) if ids is None else ids.ravel())

    def pose(self, corners, ids):
        """Board -> camera pose from every detected marker corner. None if nothing usable."""
        keep = [k for k, i in enumerate(ids) if int(i) in self.obj_by_id]
        if not keep:
            return None
        obj = np.concatenate([self.obj_by_id[int(ids[k])] for k in keep])
        img = np.concatenate([np.asarray(corners[k], dtype=np.float32).reshape(4, 2) for k in keep])
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        R, _ = cv2.Rodrigues(rvec)
        if tvec[2, 0] <= 0:                      # board behind the camera: a flipped planar solution
            return None
        return {"R": R, "t": tvec.reshape(3), "rvec": rvec, "tvec": tvec, "rms_px": rms, "n_markers": len(keep)}

    def track(self, bgr):
        corners, ids = self.detect_markers(bgr)
        return self.pose(corners, ids)

    # ---- lens calibration ---------------------------------------------------------------------------------------
    def charuco_view(self, bgr, min_corners=12):
        c, i, _, _ = self.charuco.detectBoard(bgr)
        return None if c is None or len(c) < min_corners else (c, i)

    def calibrate(self, views, image_size=None):
        """views: list of (charuco_corners, charuco_ids). Returns (K, dist, rms_px)."""
        size = image_size or self.image_size
        obj_pts, img_pts = [], []
        for c, i in views:
            o, im = self.board.matchImagePoints(c, i)
            obj_pts.append(o.reshape(-1, 3).astype(np.float32))
            img_pts.append(im.reshape(-1, 2).astype(np.float32))
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
        rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, default_K(*size).copy(), np.zeros(5), flags=flags)
        self.K, self.dist = K, dist.reshape(-1)[:5]
        return K, self.dist, float(rms)


    def reproj_rms(self, views, K, dist):
        """RMS reprojection error (px) of charuco views under a given lens model."""
        tot, n = 0.0, 0
        for c, i in views:
            o, im = self.board.matchImagePoints(c, i)
            o, im = o.reshape(-1, 3).astype(np.float32), im.reshape(-1, 2).astype(np.float32)
            ok, rv, tv = cv2.solvePnP(o, im, K, dist, flags=cv2.SOLVEPNP_IPPE)
            rv, tv = cv2.solvePnPRefineLM(o, im, K, dist, rv, tv)
            pr = cv2.projectPoints(o, rv, tv, K, dist)[0].reshape(-1, 2)
            tot += float(((pr - im) ** 2).sum())
            n += len(im)
        return math.sqrt(tot / max(1, n))

    def calibrate_limited(self, views, image_size=None, hfov_deg=62.0, apply=True):
        """For recordings with little tilt (the full model is then ill-conditioned: it can put the image centre anywhere):
        only the focal length and one radial distortion term are free; principal point = image centre."""
        size = image_size or self.image_size
        obj_pts, img_pts = [], []
        for c, i in views:
            o, im = self.board.matchImagePoints(c, i)
            obj_pts.append(o.reshape(-1, 3).astype(np.float32))
            img_pts.append(im.reshape(-1, 2).astype(np.float32))
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
                 cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, default_K(*size, hfov_deg).copy(), np.zeros(5), flags=flags)
        dist = dist.reshape(-1)[:5]
        if apply:
            self.K, self.dist = K, dist
        return K, dist, float(rms)


def is_new_view(pose, accepted, min_rot_deg=8.0, min_shift_frac=0.15):
    """Calibration needs varied viewpoints: accept a frame only if it differs enough from those already kept."""
    for p in accepted:
        if rotation_angle_deg(pose["R"], p["R"]) < min_rot_deg and \
                np.linalg.norm(pose["t"] - p["t"]) < min_shift_frac * np.linalg.norm(p["t"]):
            return False
    return True
