"""
简单测试拉格朗日插值核功能
"""

import numpy as np
from lagrange_fir_interp import lagrange_interp_kernel, lagrange_upfirdn

def main():
    print("=== 拉格朗日插值核测试 ===\n")
    
    # 测试1：生成1阶线性插值核（2倍上采样）
    print("1. 1阶线性插值核（up=2）：")
    kernel_1 = lagrange_interp_kernel(1, up=2)
    print(f"   核值: {kernel_1}")
    print(f"   核长度: {len(kernel_1)}")
    print(f"   核和: {kernel_1.sum():.6f}")
    
    # 测试2：生成3阶立方插值核（2倍上采样）
    print("\n2. 3阶立方插值核（up=2）：")
    kernel_3 = lagrange_interp_kernel(3, up=2)
    print(f"   核值: {kernel_3}")
    print(f"   核长度: {len(kernel_3)}")
    print(f"   核和: {kernel_3.sum():.6f}")
    
    # 测试3：信号重采样测试
    print("\n3. 信号重采样测试：")
    x = np.array([1, 3, 5], dtype=np.float64)
    print(f"   输入信号: {x}")
    
    # 1阶线性插值，2倍上采样
    y_linear = lagrange_upfirdn(x, order=1, up=2, down=1)
    print(f"   1阶线性插值结果: {y_linear}")
    
    # 3阶立方插值，2倍上采样
    y_cubic = lagrange_upfirdn(x, order=3, up=2, down=1)
    print(f"   3阶立方插值结果: {y_cubic}")
    
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    main()