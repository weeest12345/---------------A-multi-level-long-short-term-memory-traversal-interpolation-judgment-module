# -*- coding: utf-8 -*-
"""测试增强版实际数据处理程序"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import enhanced_real_data_processing as erp
    print("✓ 成功导入增强版实际数据处理模块")
    
    # 测试数据加载
    print("\n=== 测试数据加载 ===")
    time_data, amplitude_data = erp.load_enhanced_data()
    
    if time_data is not None and amplitude_data is not None:
        print(f"✓ 数据加载成功")
        print(f"时间数据点数: {len(time_data)}")
        print(f"振幅数据点数: {len(amplitude_data)}")
        print(f"时间范围: {time_data.min():.1f} - {time_data.max():.1f}")
        print(f"振幅范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f}")
        
        # 测试拉格朗日拟合
        print("\n=== 测试拉格朗日拟合 ===")
        fitted_time, fitted_amplitude, mse = erp.enhanced_lagrange_fit(time_data, amplitude_data)
        print(f"✓ 拉格朗日拟合成功")
        print(f"拟合点数: {len(fitted_amplitude)}")
        print(f"均方误差: {mse:.6f}")
        
        # 测试峰值检测
        print("\n=== 测试峰值检测 ===")
        peaks = erp.advanced_peak_detection(fitted_amplitude)
        print(f"✓ 峰值检测成功")
        print(f"检测到峰值数: {len(peaks)}")
        
        # 测试FFT分析
        print("\n=== 测试FFT分析 ===")
        frequencies, fft_magnitude = erp.enhanced_fft_analysis(time_data, amplitude_data)
        print(f"✓ FFT分析成功")
        print(f"频率成分数: {len(frequencies)}")
        
        # 测试滤波处理
        print("\n=== 测试滤波处理 ===")
        filtered_results = erp.multi_filter_processing(fitted_time, fitted_amplitude)
        print(f"✓ 滤波处理成功")
        print(f"应用滤波器数: {len(filtered_results)}")
        
        print("\n🎉 所有测试通过！增强版实际数据处理程序工作正常")
        
    else:
        print("✗ 数据加载失败")
        
except Exception as e:
    print(f"✗ 测试失败: {e}")
    import traceback
    traceback.print_exc()

if __name__ == "__main__":
    print("开始测试增强版实际数据处理程序...")
    print("=" * 60)