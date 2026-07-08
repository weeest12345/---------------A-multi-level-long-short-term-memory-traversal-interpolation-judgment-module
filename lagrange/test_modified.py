"""
测试修改后的拉格朗日插值核生成器
测试1阶线性插值、2倍上采样功能
"""

import sys
import numpy as np

# 导入修改后的模块
import importlib.util
spec = importlib.util.spec_from_file_location('lagrange_module', 'lagrange_fir_interp order=1, up=2, down=1.py')
lagrange_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lagrange_module)

def test_kernel_generation():
    """测试1阶线性插值核生成"""
    print('=== 测试1阶线性插值核 ===')
    
    # 测试1阶线性插值核
    kernel = lagrange_module.lagrange_interp_kernel(order=1, up=2)
    print(f'核长度: {len(kernel)}')
    print(f'核值: {kernel}')
    print(f'核和: {kernel.sum():.6f}')
    
    # 验证核长度
    expected_length = 1 * 2 + 1  # order * up + 1
    assert len(kernel) == expected_length, f"核长度应为{expected_length}, 实际为{len(kernel)}"
    
    # 验证归一化
    assert abs(kernel.sum() - 1.0) < 1e-10, "核未正确归一化"
    
    print('✓ 核生成测试通过')

def test_signal_resampling():
    """测试信号重采样"""
    print('\n=== 测试信号重采样 ===')
    
    # 创建测试信号
    signal = np.array([1, 2, 3, 4, 5], dtype=np.float64)
    print(f'原始信号: {signal}')
    print(f'原始信号长度: {len(signal)}')
    
    # 进行2倍上采样
    resampled = lagrange_module.lagrange_upfirdn(signal, order=1, up=2, down=1)
    print(f'重采样后信号: {resampled}')
    print(f'重采样后信号长度: {len(resampled)}')
    
    # 验证长度
    expected_length = len(signal) * 2
    assert len(resampled) == expected_length, f"重采样后信号长度应为{expected_length}, 实际为{len(resampled)}"
    
    print('✓ 信号重采样测试通过')

def test_linear_interpolation():
    """测试线性插值效果"""
    print('\n=== 测试线性插值效果 ===')
    
    # 创建简单信号 [1, 3]
    signal = np.array([1, 3], dtype=np.float64)
    print(f'原始信号: {signal}')
    
    # 进行2倍上采样
    resampled = lagrange_module.lagrange_upfirdn(signal, order=1, up=2, down=1)
    print(f'重采样后信号: {resampled}')
    
    # 验证线性插值效果
    # 期望结果: [1, 2, 3] (在1和3之间线性插值得到2)
    expected_values = [1, 2, 3]
    for i, (actual, expected) in enumerate(zip(resampled[:3], expected_values)):
        assert abs(actual - expected) < 0.1, f"第{i}个值应为{expected}, 实际为{actual}"
    
    print('✓ 线性插值测试通过')

def main():
    """主测试函数"""
    try:
        test_kernel_generation()
        test_signal_resampling()
        test_linear_interpolation()
        print('\n🎉 所有测试通过！修改成功！')
        print('\n修改总结:')
        print('- 插值阶数: 3阶立方 → 1阶线性')
        print('- 上采样因子: 1倍 → 2倍')
        print('- 插值原数据点: [-1, 0, 1, 2] → [0, 1]')
        print('- 核长度: 3*1+1=4 → 1*2+1=3')
        
    except Exception as e:
        print(f'\n❌ 测试失败: {e}')
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())