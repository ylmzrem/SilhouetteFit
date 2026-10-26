"""
SilhouetteFit - Thin-Plate Spline (TPS) and Image Deformation Tests
"""

import numpy as np
import pytest
from app.vision.tps import ThinPlateSpline, tps_radial_basis, warp_image_tps


def test_tps_radial_basis():
    # U(0) must equal 0
    zeros = np.zeros(5)
    u_zeros = tps_radial_basis(zeros)
    assert np.allclose(u_zeros, 0.0)

    # U(r) is r^2 * ln(r) for positive r
    r = np.array([1.0, 2.0, np.e])
    u = tps_radial_basis(r)
    assert np.isclose(u[0], 0.0)  # 1 * ln(1) = 0
    assert np.isclose(u[2], (np.e ** 2) * 1.0)  # e^2 * ln(e) = e^2


def test_tps_identity_mapping():
    # If source and destination points are identical, mapping must be identity
    src = np.array([
        [100.0, 100.0],
        [300.0, 100.0],
        [300.0, 400.0],
        [100.0, 400.0],
        [200.0, 250.0],
    ])
    dst = src.copy()

    tps = ThinPlateSpline(regularization=1e-6)
    tps.fit(src, dst)

    mapped = tps.transform(src)
    assert np.allclose(mapped, dst, atol=1e-2)


def test_tps_affine_translation():
    # 50 units x, 30 units y translation
    src = np.array([
        [100.0, 100.0],
        [200.0, 100.0],
        [200.0, 200.0],
        [100.0, 200.0],
    ])
    dst = src + np.array([50.0, 30.0])

    tps = ThinPlateSpline(regularization=1e-6)
    tps.fit(src, dst)

    query = np.array([[150.0, 150.0]])
    res = tps.transform(query)
    expected = np.array([[200.0, 180.0]])
    assert np.allclose(res, expected, atol=1e-2)


def test_warp_image_tps_output():
    # Create a small RGBA test image
    img = np.zeros((200, 200, 4), dtype=np.uint8)
    img[50:150, 50:150] = [200, 100, 50, 255]

    src_pts = np.array([
        [50.0, 50.0],
        [150.0, 50.0],
        [150.0, 150.0],
        [50.0, 150.0],
    ])
    # Slight downward and rightward deformation
    dst_pts = np.array([
        [60.0, 70.0],
        [160.0, 65.0],
        [155.0, 160.0],
        [45.0, 155.0],
    ])

    out = warp_image_tps(
        src_img_rgba=img,
        src_points=src_pts,
        dst_points=dst_pts,
        output_shape=(300, 300),
        regularization=1e-4,
    )

    assert out.shape == (300, 300, 4)
    # Warped image must contain non-zero alpha pixels
    assert np.sum(out[:, :, 3] > 0) > 0


def test_coarse_grid_matches_exact_tps():
    from app.vision.tps import evaluate_tps_grid
    rng = np.random.default_rng(3)
    src = rng.uniform(0, 400, size=(15, 2))
    dst = src + rng.normal(0, 25, size=src.shape)
    tps = ThinPlateSpline(regularization=1e-3).fit(src, dst)

    exact_x, exact_y = evaluate_tps_grid(tps, 10, 20, 333, 411, grid_step=1)
    coarse_x, coarse_y = evaluate_tps_grid(tps, 10, 20, 333, 411, grid_step=4)
    assert coarse_x.shape == exact_x.shape == (411, 333)
    assert np.abs(coarse_x - exact_x).max() < 0.5  # sub-pixel
    assert np.abs(coarse_y - exact_y).max() < 0.5  # sub-pixel
