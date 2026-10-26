"""
SilhouetteFit - Thin-Plate Spline (TPS) Deformation Engine
NumPy, SciPy, and OpenCV supported, mathematically rigorous
2D image warping and coordinate mapping implementation.
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def tps_radial_basis(r: np.ndarray) -> np.ndarray:
    """
    TPS Radial Basis Function (RBF):
    U(r) = r^2 * ln(r) if r > 0, else 0.
    """
    r_safe = np.maximum(r, 1e-9)
    u = (r_safe ** 2) * np.log(r_safe)
    # At r == 0, value must strictly be 0.0
    u[r <= 1e-9] = 0.0
    return u


class ThinPlateSpline:
    """
    Parametric TPS Mapper:
    Calculates the 2D surface interpolation minimizing bending energy
    between source and target landmarks.
    """

    def __init__(self, regularization: float = 1e-4):
        """
        :param regularization: Tikhonov regularization factor (lambda) to prevent numerical instability and over-bending.
        """
        self.regularization = regularization
        self.src_pts = None
        self.dst_pts = None
        self.weights = None
        self.affine = None
        self.is_fitted = False

    def fit(self, src_points: np.ndarray, dst_points: np.ndarray) -> "ThinPlateSpline":
        """
        Solves TPS coefficients from source (src) to destination (dst) points.
        Points shape: (N, 2) [x, y].
        """
        src = np.asarray(src_points, dtype=np.float64)
        dst = np.asarray(dst_points, dtype=np.float64)

        if src.shape != dst.shape:
            raise ValueError(f"Source and destination point dimensions do not match: {src.shape} vs {dst.shape}")
        n = src.shape[0]
        if n < 3:
            raise ValueError("TPS requires at least 3 control points.")

        self.src_pts = src
        self.dst_pts = dst

        # K matrix: K_ij = U(||P_i - P_j||)
        # Pairwise Euclidean distances
        diff = src[:, np.newaxis, :] - src[np.newaxis, :, :]  # (N, N, 2)
        dist = np.linalg.norm(diff, axis=-1)  # (N, N)
        K = tps_radial_basis(dist)

        # Diagonal regularization for numerical stability
        K += np.eye(n, dtype=np.float64) * self.regularization

        # P matrix: [1, x, y]
        P = np.hstack([np.ones((n, 1), dtype=np.float64), src])  # (N, 3)

        # Block linear system L:
        # [ K   P ] [ W ]   [ dst ]
        # [ P^T 0 ] [ A ] = [  0  ]
        L_top = np.hstack([K, P])
        L_bottom = np.hstack([P.T, np.zeros((3, 3), dtype=np.float64)])
        L = np.vstack([L_top, L_bottom])  # (N+3, N+3)

        # Right-hand side vector
        Y = np.vstack([dst, np.zeros((3, 2), dtype=np.float64)])  # (N+3, 2)

        # Solve linear system
        try:
            params = np.linalg.solve(L, Y)
        except np.linalg.LinAlgError:
            # Fall back to least squares pseudoinverse for singular matrices
            params = np.linalg.lstsq(L, Y, rcond=None)[0]

        self.weights = params[:n, :]  # (N, 2)
        self.affine = params[n:, :]   # (3, 2) -> [a0, ax, ay]
        self.is_fitted = True
        return self

    def transform(self, points: np.ndarray) -> np.ndarray:
        """
        Transforms given coordinates over the TPS surface.
        points: (M, 2)
        Returns: (M, 2)
        """
        if not self.is_fitted:
            raise RuntimeError("TPS is not fitted yet (call fit() first).")

        pts = np.asarray(points, dtype=np.float64)
        m = pts.shape[0]

        # Distances between query points and source control points
        # pts: (M, 1, 2), src: (1, N, 2)
        diff = pts[:, np.newaxis, :] - self.src_pts[np.newaxis, :, :]  # (M, N, 2)
        dist = np.linalg.norm(diff, axis=-1)  # (M, N)
        U = tps_radial_basis(dist)  # (M, N)

        # Affine term: [1, x, y] @ affine
        P_pts = np.hstack([np.ones((m, 1), dtype=np.float64), pts])  # (M, 3)
        affine_part = P_pts @ self.affine  # (M, 2)

        # Radial term: U @ weights
        radial_part = U @ self.weights  # (M, 2)

        return affine_part + radial_part


def _interpolation_matrix(n_fine: int, n_coarse: int, step: int) -> np.ndarray:
    """(n_fine, n_coarse) linear interpolation weights from a grid sampled every `step` pixels."""
    weights = np.zeros((n_fine, n_coarse), dtype=np.float64)
    if n_coarse == 1:
        weights[:, 0] = 1.0
        return weights
    pos = np.arange(n_fine, dtype=np.float64) / step
    i0 = np.minimum(np.floor(pos).astype(int), n_coarse - 2)
    t = pos - i0
    rows = np.arange(n_fine)
    weights[rows, i0] = 1.0 - t
    weights[rows, i0 + 1] = t
    return weights


def evaluate_tps_grid(tps: ThinPlateSpline, min_x: int, min_y: int,
                      box_w: int, box_h: int, grid_step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates the mapping for every pixel of a box. With grid_step > 1 the TPS is
    only solved on a coarse lattice and expanded bilinearly; the surface is smooth,
    so the error stays far below a pixel while the work drops by ~grid_step².
    """
    step = max(1, int(grid_step))
    nx = (box_w - 1) // step + 2 if step > 1 else box_w
    ny = (box_h - 1) // step + 2 if step > 1 else box_h
    grid_x, grid_y = np.meshgrid(min_x + np.arange(nx) * step, min_y + np.arange(ny) * step)
    mapped = tps.transform(np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64))
    map_x, map_y = mapped[:, 0].reshape(ny, nx), mapped[:, 1].reshape(ny, nx)
    if step > 1:
        wy, wx = _interpolation_matrix(box_h, ny, step), _interpolation_matrix(box_w, nx, step)
        map_x, map_y = wy @ map_x @ wx.T, wy @ map_y @ wx.T
    return map_x.astype(np.float32), map_y.astype(np.float32)


def warp_image_tps(
    src_img_rgba: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    output_shape: Tuple[int, int] = (1000, 800),
    regularization: float = 1e-4,
    bounding_box_margin: int = 40,
    grid_step: int = 4,
) -> np.ndarray:
    """
    Deforms image via Inverse Warping:
    For every pixel on the destination canvas, its corresponding coordinate
    in the source image is computed via inverse TPS and bicubic-sampled with cv2.remap.

    :param src_img_rgba: Source image (uint8 RGBA format)
    :param src_points: Source control points (N, 2)
    :param dst_points: Target control points (N, 2)
    :param output_shape: (Height, Width)
    :param regularization: Regularization factor
    :param bounding_box_margin: Margin around the target bounding box
    :param grid_step: Pixel spacing of the lattice the TPS is solved on (1 = every pixel)
    :return: Warped RGBA image (output_shape[0], output_shape[1], 4)
    """
    out_h, out_w = output_shape

    # Inverse TPS: Map from destination points to source points
    # dst_points -> src_points
    inv_tps = ThinPlateSpline(regularization=regularization)
    inv_tps.fit(src_points=dst_points, dst_points=src_points)

    # Performance optimization: Compute bounding box around target points
    # to evaluate inverse mapping only over the active region rather than the entire canvas
    min_x = max(0, int(np.floor(np.min(dst_points[:, 0]))) - bounding_box_margin)
    max_x = min(out_w - 1, int(np.ceil(np.max(dst_points[:, 0]))) + bounding_box_margin)
    min_y = max(0, int(np.floor(np.min(dst_points[:, 1]))) - bounding_box_margin)
    max_y = min(out_h - 1, int(np.ceil(np.max(dst_points[:, 1]))) + bounding_box_margin)

    box_w = max_x - min_x + 1
    box_h = max_y - min_y + 1

    if box_w <= 0 or box_h <= 0:
        return np.zeros((out_h, out_w, 4), dtype=np.uint8)

    # Inverse transformation: target (u, v) -> source (x, y)
    map_x, map_y = evaluate_tps_grid(inv_tps, min_x, min_y, box_w, box_h, grid_step)

    # Sample cropped patch from source image using cv2.remap with bicubic interpolation
    warped_patch = cv2.remap(
        src_img_rgba,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    # Place patch onto full output canvas
    warped_full = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    warped_full[min_y:max_y + 1, min_x:max_x + 1] = warped_patch

    return warped_full
