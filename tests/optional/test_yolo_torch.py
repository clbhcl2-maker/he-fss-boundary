import torch
import numpy as np
from workloads.yolo_boundary import fold_batch_norm, dot_rows

def test_grouped_convolution_fold_and_row_mapping():
    torch.manual_seed(7)
    conv = torch.nn.Conv2d(4, 6, 3, stride=2, padding=2, dilation=2, groups=2, bias=True).eval()
    bn = torch.nn.BatchNorm2d(6).eval()
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(6))
        bn.running_var.copy_(torch.rand(6) + 0.5)
        bn.weight.copy_(torch.randn(6))
        bn.bias.copy_(torch.randn(6))
        x = torch.randn(1, 4, 9, 11)
        w, b = fold_batch_norm(conv, bn)
        xr, wr, br, z, full, indices, coords, error = dot_rows(x, w, b, conv, 4096)
        np.testing.assert_allclose(full.numpy(), bn(conv(x)).numpy(), rtol=1e-5, atol=1e-6)
        assert len(z) == full.numel() < 4096
        np.testing.assert_array_equal(indices, np.arange(full.numel()))
        np.testing.assert_allclose(z, full.numpy().reshape(-1)[indices], atol=1e-11)
        assert xr.shape == wr.shape == (len(z), 18)
        assert coords.shape == (len(z), 4)
        assert error < 1e-11
        _, _, _, sparse, _, selected, _, _ = dot_rows(x, w, b, conv, 7)
        assert len(sparse) == 7
        np.testing.assert_allclose(sparse, full.numpy().reshape(-1)[selected], atol=1e-11)
