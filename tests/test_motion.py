import math

import numpy as np
import pytest

from sim.motion import dls, fit_frame, min_jerk, quat_to_matrix, rotation_error


def _axis_angle(axis, angle):
    """Rotation matrix by Rodrigues' formula."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def test_min_jerk_starts_ends_and_clamps():
    assert min_jerk(-1.0) == min_jerk(0.0) == 0.0
    assert min_jerk(1.0) == min_jerk(2.0) == 1.0
    assert min_jerk(0.5) == pytest.approx(0.5)


def test_dls_recovers_joint_step_of_consistent_error():
    rng = np.random.default_rng(0)
    jacobian = rng.normal(size=(6, 4))
    dq = rng.normal(size=4)
    np.testing.assert_allclose(dls(jacobian, jacobian @ dq, damping=1e-3), dq, atol=1e-4)


def test_dls_damping_shortens_step():
    jacobian, error = np.eye(3), np.ones(3)
    assert np.linalg.norm(dls(jacobian, error, 1.0)) < np.linalg.norm(dls(jacobian, error, 0.0))


def test_quat_to_matrix_takes_scalar_first():
    half = math.radians(90) / 2
    rotation = quat_to_matrix([math.cos(half), 0.0, 0.0, math.sin(half)])  # 90 deg about z
    np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation, _axis_angle([0, 0, 1], math.radians(90)), atol=1e-12)


@pytest.mark.parametrize("angle", [0.0, 1e-8, 0.3, 2.0, math.pi - 1e-4, math.pi])
def test_rotation_error_recovers_axis_times_angle(angle):
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    current = _axis_angle([0.2, 0.9, -0.4], 1.1)
    error = rotation_error(_axis_angle(axis, angle) @ current, current)
    if angle > 3.0:  # a half turn either way round the axis is the same rotation
        error = error * np.sign(error @ axis)
    np.testing.assert_allclose(error, angle * axis, atol=1e-6)


def test_fit_frame_keeps_matching_frames():
    frame = np.full((4, 6, 3), 7, dtype=np.uint8)
    assert fit_frame(frame, 6, 4) is frame


def test_fit_frame_letterboxes_wider_frame():
    frame = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    fitted = fit_frame(frame, 4, 4)
    assert fitted.shape == (4, 4, 3)
    assert not fitted[[0, 3]].any()
    np.testing.assert_array_equal(fitted[1:3], frame)


def test_fit_frame_scales_up_to_fill():
    fitted = fit_frame(np.full((1, 1, 3), 255, dtype=np.uint8), 2, 2)
    assert (fitted == 255).all()
