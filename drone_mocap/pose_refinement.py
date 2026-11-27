"""Per-solve reprojection cache for a fixed LED correspondence and camera rig."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .calibration import camera_parameters


class FixedPoseReprojection:
    """The existing six-variable objective, with its analytic derivative.

    Requires fixed observations, marker geometry and calibration. Produces
    residuals/Jacobians only; no pose acceptance, history or hardware actions.
    Copies are local to one solve, so a later calibration or association cannot
    reuse stale data. Returned arrays are copies: SciPy's robust loss may mutate
    both residuals and Jacobians in place.
    """

    def __init__(self, objects, observations, calibration):
        self.objects = np.array(objects, dtype=np.float64, copy=True)
        self.cameras = []
        for name, pixels in observations.items():
            K, distortion, transform = camera_parameters(calibration, name)
            self.cameras.append((K.copy(), distortion.copy(),
                                 transform[:3, :3].copy(), transform[:3, 3].copy(),
                                 np.array(pixels, dtype=np.float64, copy=True)))
        self._x = None
        self._residual = None
        self._jacobian = None
        self.fun_calls = 0
        self.jac_calls = 0
        self.evaluations = 0
        self.elapsed_ms = 0.0

    def _evaluate(self, parameters):
        x = np.asarray(parameters, dtype=np.float64)
        if self._x is not None and np.array_equal(x, self._x):
            return
        started = time.perf_counter()
        rotation, derivative = cv2.Rodrigues(x[:3])
        # Rodrigues(vector) returns rows dR/dr_i, flattened row-major.
        d_rotated = np.einsum('kij,nj->nik', derivative.reshape(3, 3, 3), self.objects)
        rig_points = self.objects @ rotation.T + x[3:]
        residuals, jacobians = [], []
        for K, distortion, camera_rotation, camera_translation, observed in self.cameras:
            camera_points = rig_points @ camera_rotation.T + camera_translation
            if np.any(camera_points[:, 2] <= 0.05):
                # Preserve the old constant penalty and its zero derivative.
                residuals.append(np.full(2 * len(self.objects), 500.0))
                jacobians.append(np.zeros((2 * len(self.objects), 6)))
                continue
            projected, projection_jac = cv2.projectPoints(
                camera_points, np.zeros(3), np.zeros(3), K, distortion,
            )
            # At identity extrinsics, translation derivatives are derivatives
            # with respect to each camera-frame point. Chain through R_cam R(r).
            d_pixel_d_point = projection_jac[:, 3:6].reshape(-1, 2, 3)
            d_point_d_rotation = np.einsum('ij,njk->nik', camera_rotation, d_rotated)
            jac = np.empty((len(self.objects), 2, 6))
            jac[:, :, :3] = d_pixel_d_point @ d_point_d_rotation
            jac[:, :, 3:] = d_pixel_d_point @ camera_rotation
            residuals.append((projected.reshape(-1, 2) - observed).reshape(-1))
            jacobians.append(jac.reshape(-1, 6))
        self._residual = np.concatenate(residuals)
        self._jacobian = np.concatenate(jacobians)
        self._x = x.copy()
        self.evaluations += 1
        self.elapsed_ms += (time.perf_counter() - started) * 1000.0

    def fun(self, parameters):
        self.fun_calls += 1
        self._evaluate(parameters)
        return self._residual.copy()

    def jac(self, parameters):
        self.jac_calls += 1
        self._evaluate(parameters)
        return self._jacobian.copy()
