"""
调试拉格朗日插值核实现
"""

import numpy as np

def debug_lagrange_kernel(order, up):
    """调试版本的拉格朗日插值核生成器"""
    
    # 定义插值节点
    if order == 1:
        nodes = np.array([0, 1], dtype=np.int32)
    elif order == 3:
        nodes = np.array([-1, 0, 1, 2], dtype=np.int32)
    else:
        half_order = order // 2
        nodes = np.arange(-half_order, half_order + 1, dtype=np.int32)
    
    print(f"阶数: {order}, 上采样: {up}")
    print(f"插值节点: {nodes}")
    
    # 生成采样点
    x = np.linspace(nodes.min(), nodes.max(), order * up + 1, dtype=np.float64)
    print(f"采样点: {x}")
    
    kernel = np.zeros_like(x)
    n_nodes = len(nodes)
    
    # 计算每个基函数
    for k in range(n_nodes):
        x_k = nodes[k]
        other_nodes = nodes[nodes != x_k]
        
        print(f"\n基函数 {k}: 节点 x_k = {x_k}")
        print(f"其他节点: {other_nodes}")
        
        # 计算分子
        numerator = np.ones_like(x)
        for j in other_nodes:
            numerator *= (x - j)
        
        # 计算分母
        denominator = 1.0
        for j in other_nodes:
            denominator *= (x_k - j)
        
        print(f"分子: {numerator}")
        print(f"分母: {denominator}")
        
        base_function = numerator / denominator
        print(f"基函数值: {base_function}")
        
        kernel += base_function
    
    print(f"\n原始核: {kernel}")
    
    # 归一化
    kernel = kernel / kernel.sum()
    print(f"归一化后核: {kernel}")
    print(f"核和: {kernel.sum():.6f}")
    
    return kernel

def test_simple_interpolation():
    """测试简单插值"""
    print("=== 简单插值测试 ===")
    
    # 手动计算线性插值
    x = np.array([1, 3, 5])
    print(f"输入信号: {x}")
    
    # 手动实现2倍上采样
    result = []
    for i in range(len(x) - 1):
        # 原始点
        result.append(x[i])
        # 插值点（线性插值）
        interpolated = (x[i] + x[i+1]) / 2
        result.append(interpolated)
    result.append(x[-1])  # 最后一个点
    
    print(f"手动线性插值结果: {result}")

def main():
    print("=== 调试拉格朗日插值核 ===\n")
    
    # 测试1阶线性插值核
    print("1. 1阶线性插值核（up=2）:")
    kernel_1 = debug_lagrange_kernel(1, 2)
    print(f"最终核值: {kernel_1}")
    
    print("\n" + "="*50 + "\n")
    
    # 测试简单插值
    test_simple_interpolation()

if __name__ == "__main__":
    main()