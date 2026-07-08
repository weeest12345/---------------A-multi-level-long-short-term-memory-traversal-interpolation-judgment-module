import numpy as np
import pytest
from lagrange_fir_interp import lagrange_interp_kernel, lagrange_upfirdn

# ===================== 测试插值核生成 =====================
def test_lagrange_kernel_basic():
    # 测试 0 阶插值（零阶保持）
    kernel_0 = lagrange_interp_kernel(0, up=1)
    assert np.allclose(kernel_0, np.array([1.0]))

    # 测试 1 阶插值（线性），up=2
    kernel_1 = lagrange_interp_kernel(1, up=2)
    assert np.allclose(kernel_1, np.array([0.25, 0.75, 0.75, 0.25]))

    # 测试 3 阶插值（立方），up=2
    kernel_3 = lagrange_interp_kernel(3, up=2)
    expected = np.array([-0.015625, 0.140625, 0.421875, 0.421875, 0.140625, -0.015625])
    assert np.allclose(kernel_3, expected)

def test_lagrange_kernel_normalization():
    # 所有阶数的核必须归一化（和为 1）
    for order in [0, 1, 3, 5]:
        kernel = lagrange_interp_kernel(order, up=3)
        assert np.isclose(kernel.sum(), 1.0, atol=1e-10)

def test_lagrange_kernel_exceptions():
    # 测试非法参数
    with pytest.raises(ValueError, match="order must be non-negative integer"):
        lagrange_interp_kernel(-1, up=1)
    with pytest.raises(ValueError, match="up must be integer >=1"):
        lagrange_interp_kernel(1, up=0)

# ===================== 测试 upfirdn 对接 =====================
def test_lagrange_upfirdn_1d():
    # 一维信号 2 倍上采样（线性插值）
    x = np.array([1, 3, 5], dtype=np.float64)
    y = lagrange_upfirdn(x, order=1, up=2, down=1)
    expected = np.array([1.0, 1.75, 2.5, 3.75, 4.5, 5.0])
    assert np.allclose(y, expected)

def test_lagrange_upfirdn_2d():
    # 二维信号插值（指定 axis=0）
    x = np.array([[1, 2], [3, 4]], dtype=np.float64)
    y = lagrange_upfirdn(x, order=1, up=2, down=1, axis=0)
    assert y.shape == (2*2 - 1, 2)  # upfirdn 输出长度：len(x)*up - (len(h)-1)

def test_lagrange_upfirdn_compatibility():
    # 与原生 upfirdn 对比：手动传入核 vs 封装函数
    x = np.array([1, 3, 5])
    h = lagrange_interp_kernel(1, up=2)
    y1 = upfirdn(h, x, up=2, down=1)
    y2 = lagrange_upfirdn(x, order=1, up=2, down=1)
    assert np.allclose(y1, y2)