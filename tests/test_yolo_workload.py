import numpy as np

from workloads.yolo_boundary import quantize, fixed_affine, fold_batch_norm, dot_rows


def test_half_away_and_ring_endpoints():
    values = np.array([-2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5]) / 4096
    np.testing.assert_array_equal(quantize(values), [-3, -2, -1, 0, 1, 2, 3])
    np.testing.assert_array_equal(quantize(np.array([-2**31, 2**31-1])/4096),
                                  [-2**31, 2**31-1])
    import pytest
    with pytest.raises(ValueError):
        quantize(np.array([2**31/4096]))
    below = np.nextafter(0.5, 0)
    above = np.nextafter(0.5, 1)
    np.testing.assert_array_equal(
        quantize(np.array([below, above, -below, -above]) / 4096), [0, 1, 0, -1])


def test_fixed_affine_bias_scale_and_signed_ties():
    x = np.array([[2048], [-2048]], dtype=np.int64)
    w = np.array([[1], [1]], dtype=np.int64)
    np.testing.assert_array_equal(fixed_affine(x, w, np.array([0, 0])), [1, -1])
    np.testing.assert_array_equal(fixed_affine(x, w, np.array([2, -2])), [3, -3])
