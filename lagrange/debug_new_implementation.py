"""
调试新版本的拉格朗日插值实现
"""

import numpy as np

def debug_lagrange_basis(t, k, M):
    """调试拉格朗日基函数"""
    print(f"\n=== 调试基函数: t={t}, k={k}, M={M} ===")
    
    # 生成窗口内所有节点
    j_list = np.arange(-M, M+1)
    print(f"所有节点: {j_list}")
    
    # 排除j=k
    j_list_filtered = np.delete(j_list, k + M)
    print(f"排除k={k}后的节点: {j_list_filtered}")
    
    # 计算分子
    numerator = np.prod(t - j_list_filtered)
    print(f"分子: ∏(t-j) = {numerator}")
    
    # 计算分母
    denominator = np.prod(k - j_list_filtered)
    print(f"分母: ∏(k-j) = {denominator}")
    
    result = numerator / denominator
    print(f"基函数值: {result}")
    
    return result

def debug_fir_coeffs(order, up):
    """调试FIR插值核生成"""
    print(f"\n=== 调试FIR插值核: order={order}, up={up} ===")
    
    M = order // 2
    N = order + 1
    coeffs = np.zeros((up, N), dtype=np.float64)
    
    print(f"M={M}, N={N}")
    print(f"插值核矩阵形状: {coeffs.shape}")
    
    for m in range(up):
        t = m / up
        print(f"\n--- 偏移m={m}, t={t:.3f} ---")
        
        for idx, k in enumerate(range(-M, M+1)):
            basis_val = debug_lagrange_basis(t, k, M)
            coeffs[m, idx] = basis_val
            print(f"k={k}, 基函数值: {basis_val:.6f}")
    
    # 归一化前
    print(f"\n归一化前每行和: {coeffs.sum(axis=1)}")
    
    # 归一化
    coeffs /= coeffs.sum(axis=1, keepdims=True)
    print(f"归一化后每行和: {coeffs.sum(axis=1)}")
    
    return coeffs

def test_linear_interpolation_manual():
    """手动计算线性插值验证"""
    print("\n=== 手动线性插值验证 ===")
    
    # 对于1阶线性插值，M=1，节点[-1, 0, 1]
    M = 1
    up = 2
    
    print("\n1. 偏移m=0 (t=0.0):")
    for k in [-1, 0, 1]:
        val = debug_lagrange_basis(0.0, k, M)
        print(f"k={k}: {val}")
    
    print("\n2. 偏移m=1 (t=0.5):")
    for k in [-1, 0, 1]:
        val = debug_lagrange_basis(0.5, k, M)
        print(f"k={k}: {val}")

def main():
    print("=== 新版本拉格朗日插值实现调试 ===")
    
    # 测试1阶线性插值
    print("\n" + "="*60)
    print("测试1: 1阶线性插值核 (order=1, up=2)")
    coeffs = debug_fir_coeffs(1, 2)
    print(f"\n最终插值核矩阵:")
    print(coeffs)
    
    # 手动验证
    test_linear_interpolation_manual()

if __name__ == "__main__":
    main()