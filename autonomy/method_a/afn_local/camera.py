"""Avata camera projection for the benchmark env (contract section 4).

Ported unchanged in behaviour from Skye's (ld331) personal adapter
projects/ue_airsim_drone_rl/runs/ld331/camera_avata_20261027/avata_camera.py (2026-10-27); the profile is
configs/camera/avata1_jpg_brown4_rectified_v1.json (her camera_profile.json, byte-identical).
Avata JPG intrinsics adopted for a rectified 224x126 navigation image.

Pixel centres have integer coordinates. Resizing uses OpenCV's half-pixel
convention: c' = s * (c + 0.5) - 0.5. Simulator images are already pinhole;
only real camera frames use the supplied Brown distortion coefficients.
"""
import json
from pathlib import Path

import cv2
import numpy as np


class AvataCamera:
    def __init__(self, profile):
        path = Path(profile)
        self.profile = json.loads(path.read_text())
        self.size = tuple(self.profile['output_size'])
        self.K = np.array(self.profile['output_camera_matrix'], dtype=np.float64)
        sim = self.profile['simulator']
        self.raw_size = tuple(sim['raw_size'])
        self.sim_K = np.array(sim['camera_matrix'], dtype=np.float64)
        self.sim_maps = cv2.initUndistortRectifyMap(
            self.sim_K, np.zeros(5), None, self.K, self.size, cv2.CV_32FC1)
        self.real_maps = cv2.initUndistortRectifyMap(
            self.K, np.array(self.profile['distortion_coefficients']),
            None, self.K, self.size, cv2.CV_32FC1)
        self._check_bounds(self.sim_maps, self.raw_size)
        self._check_bounds(self.real_maps, self.size)

    @staticmethod
    def _check_bounds(maps, size):
        x, y = maps
        w, h = size
        if not (np.isfinite(x).all() and np.isfinite(y).all()
                and x.min() >= 0 and x.max() <= w - 1
                and y.min() >= 0 and y.max() <= h - 1):
            raise ValueError('Camera mapping leaves the source image')

    def from_sim(self, image, *, depth=False):
        """Same rays for RGB and DepthPlanar; depth stays in metres (axial depth)."""
        if tuple(image.shape[1::-1]) != self.raw_size:
            raise ValueError(f'Expected simulator size {self.raw_size}, got {image.shape}')
        return cv2.remap(image, *self.sim_maps,
                         cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR)

    def from_real(self, frame):
        """Resize then undistort a raw, unrotated 16:9 frame, preserving channel order.

        Video/link use assumes the same crop and lens processing as the JPGs,
        at the user's direction. This assumption has not been validated.
        Do not pass an already undistorted frame.
        """
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0 or w * 9 != h * 16:
            raise ValueError('Expected an unrotated 16:9 frame with the original full crop')
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return cv2.remap(small, *self.real_maps, cv2.INTER_LINEAR)
