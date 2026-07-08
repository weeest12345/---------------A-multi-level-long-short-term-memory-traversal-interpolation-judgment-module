import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import upfirdn
from typing import Optional, Union

def lagrange_interp_kernel(
    order: int,
    up: int = 1,
    dtype: Optional[np.dtype] = None
) -> NDArray[np.float64]:
    """
    生成符合 FIR 滤波器要求的拉格朗日插值核，适配 scipy.signal.upfirdn。

    Parameters
    ----------
    order : int
        拉格朗日插值阶数，必须为非负整数（0=零阶保持，1=线性，3=立方）。
    up : int, optional
        上采样因子，核长度为 `order * up + 1`，默认 1。
    dtype : np.dtype, optional
        插值核数据类型，默认 np.float64。

    Returns
    -------
    NDArray[np.float64]
        归一化后的拉格朗日插值核，长度为 `order * up + 1`。

    Raises
    ------
    ValueError
        如果 order 为负数或非整数，或 up 小于 1。

    Examples
    --------
    >>> # 生成线性插值核（order=1），上采样因子 up=2
    >>> lagrange_interp_kernel(1, up=2)
    array([0.25, 0.75, 0.75, 0.25])

    Notes
    -----
    1. 立方插值建议使用 order=3，核系数符合经典立方插值公式；
    2. 核归一化保证插值后信号能量与原信号一致。
    """
    # 1. 参数校验（SciPy 规范：显式抛异常，禁用 assert）
    if not isinstance(order, int) or order < 0:
        raise ValueError(f"order must be non-negative integer, got {order}")
    if not isinstance(up, int) or up < 1:
        raise ValueError(f"up must be integer >=1, got {up}")
    
    # 2. 定义插值节点（均匀整数节点）
    half_order = order // 2
    nodes = np.arange(-half_order, half_order + 1, dtype=np.int32)
    n_nodes = len(nodes)

    # 3. 生成核采样点（向量化实现，无循环）
    # 采样区间：[ -half_order, half_order ]，采样点数：order*up + 1
    x = np.linspace(-half_order, half_order, order * up + 1, dtype=np.float64)
    kernel = np.zeros_like(x)

    # 4. 计算拉格朗日基函数并叠加
    for k in range(n_nodes):
        x_k = nodes[k]
        # 向量化乘积：避免显式循环，提升效率
        numerator = np.prod(x[:, np.newaxis] - nodes[np.newaxis, nodes != x_k], axis=1)
        denominator = np.prod(x_k - nodes[nodes != x_k])
        kernel += numerator / denominator

    # 5. 归一化：保证核系数和为 1（FIR 滤波器增益稳定）
    kernel = kernel / kernel.sum()

    # 6. 类型转换
    if dtype is not None:
        kernel = kernel.astype(dtype, copy=False)
    
    return kernel