# -*- coding: utf-8 -*-
"""
主处理流程 - 集成拉格朗日拟合、峰值查找、FFT变换、滤波处理
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks
import sys
import os

# 导入自定义模块
sys.path.append(os.path.dirname(__file__))
from lagrange_interpolation import LagrangeInterpolation
from advanced_filtering import AdvancedFiltering

def load_data(file_path):
    """加载数据文件"""
    try:
        df = pd.read_excel(file_path)
        print(f"数据文件加载成功: {file_path}")
        print(f"数据形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None

def select_data_points(df, start_row, end_row, time_col='F', amplitude_col='D'):
    """选择数据点"""
    # 调整行索引（Excel行号从1开始，pandas从0开始）
    start_idx = start_row - 1
    end_idx = end_row - 1
    
    # 提取时间数据和振幅数据
    time_data = df.iloc[start_idx:end_idx+1][time_col].values
    amplitude_data = df.iloc[start_idx:end_idx+1][amplitude_col].values
    
    print(f"选择数据点范围: 第{start_row}-{end_row}行")
    print(f"时间数据点数: {len(time_data)}")
    print(f"振幅数据点数: {len(amplitude_data)}")
    
    return time_data, amplitude_data

def dynamic_point_selection(time_data, amplitude_data, selection_method='auto', start_point=None, num_points=None):
    """动态选点功能"""
    if selection_method == 'auto':
        # 自动选择：基于数据特征选择最佳区间
        if len(amplitude_data) >= 20:
            # 选择振幅变化最大的区间
            amplitude_diff = np.abs(np.diff(amplitude_data))
            max_diff_start = np.argmax(amplitude_diff)
            start_idx = max(0, max_diff_start - 5)
            end_idx = min(len(amplitude_data), start_idx + 10)
        else:
            # 数据较少，选择中间区间
            start_idx = max(0, len(amplitude_data) // 2 - 5)
            end_idx = min(len(amplitude_data), start_idx + 10)
    
    elif selection_method == 'manual' and start_point is not None and num_points is not None:
        # 手动选择
        start_idx = start_point - 1
        end_idx = start_idx + num_points
    else:
        # 默认选择前10个点
        start_idx = 0
        end_idx = min(10, len(amplitude_data))
    
    # 确保索引有效
    start_idx = max(0, start_idx)
    end_idx = min(len(amplitude_data), end_idx)
    
    selected_time = time_data[start_idx:end_idx]
    selected_amplitude = amplitude_data[start_idx:end_idx]
    
    print(f"动态选点结果: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_amplitude)}")
    
    return selected_time, selected_amplitude, start_idx, end_idx

def main_processing_pipeline():
    """主处理流程"""
    print("=== 振动信号处理流程 ===")
    
    # 1. 数据加载
    file_path = r"d:\PELT\scipy\date\f-7.xlsx"
    df = load_data(file_path)
    
    if df is None:
        print("数据加载失败，程序退出")
        return
    
    # 2. 选择数据范围 (118-299行)
    start_row, end_row = 118, 299
    time_data, amplitude_data = select_data_points(df, start_row, end_row)
    
    # 3. 动态选点
    print("\n=== 步骤1: 动态选点 ===")
    selected_time, selected_amplitude, start_idx, end_idx = dynamic_point_selection(
        time_data, amplitude_data, selection_method='auto'
    )
    
    # 4. 拉格朗日拟合
    print("\n=== 步骤2: 拉格朗日拟合 ===")
    lagrange_system = LagrangeInterpolation(selected_time, selected_amplitude)
    
    # 生成拟合曲线
    fitted_time = np.linspace(selected_time.min(), selected_time.max(), 1000)
    fitted_amplitude = lagrange_system.interpolate(fitted_time)
    
    print(f"拉格朗日拟合完成，生成{len(fitted_time)}个拟合点")
    
    # 5. 峰值查找与尖点去除
    print("\n=== 步骤3: 峰值查找与尖点去除 ===")
    
    # 在拟合曲线上查找峰值
    peaks, properties = find_peaks(fitted_amplitude, height=0, distance=10, prominence=0.1)
    
    print(f"找到 {len(peaks)} 个峰值点")
    
    # 去除尖点（平滑处理）
    from scipy.signal import savgol_filter
    smoothed_amplitude = savgol_filter(fitted_amplitude, window_length=51, polyorder=3)
    
    # 再次查找峰值（平滑后）
    smoothed_peaks, _ = find_peaks(smoothed_amplitude, height=0, distance=10, prominence=0.1)
    
    print(f"平滑后找到 {len(smoothed_peaks)} 个峰值点")
    
    # 6. FFT变换
    print("\n=== 步骤4: FFT变换 (时域转频域) ===")
    
    # 计算采样频率
    dt = np.mean(np.diff(fitted_time))
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    
    # 执行FFT
    fft_result = fft(smoothed_amplitude)
    frequencies = fftfreq(len(smoothed_amplitude), dt)
    
    # 取正频率部分
    positive_freq_idx = frequencies > 0
    positive_frequencies = frequencies[positive_freq_idx]
    positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
    
    print(f"FFT变换完成，频率范围: {positive_frequencies.min():.2f} - {positive_frequencies.max():.2f} Hz")
    
    # 7. 滤波处理
    print("\n=== 步骤5: 滤波处理 ===")
    
    filter_system = AdvancedFiltering(smoothed_amplitude, sampling_rate=sampling_freq)
    
    # 应用多种滤波器
    filter_configs = {
        'butterworth': {'lowcut': 0.1, 'highcut': 0.4, 'order': 4},
        'median_1d': {'kernel_size': 5},
        'wiener': {'mysize': 5},
        'sosfiltfilt': {'lowcut': 0.1, 'highcut': 0.4, 'order': 4}
    }
    
    filtered_results = filter_system.apply_all_filters(filter_configs)
    print(f"应用了 {len(filtered_results)} 种滤波器")
    
    # 8. 结果可视化
    print("\n=== 步骤6: 结果可视化 ===")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # 原始数据与选点
    axes[0, 0].plot(time_data, amplitude_data, 'b-', alpha=0.7, label='原始数据')
    axes[0, 0].plot(selected_time, selected_amplitude, 'ro-', markersize=6, label='选点数据')
    axes[0, 0].set_title('原始数据与选点')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('振幅 (mm)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 拉格朗日拟合
    axes[0, 1].plot(selected_time, selected_amplitude, 'ro-', markersize=6, label='选点数据')
    axes[0, 1].plot(fitted_time, fitted_amplitude, 'g-', linewidth=2, label='拉格朗日拟合')
    axes[0, 1].set_title('拉格朗日拟合结果')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('振幅 (mm)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 峰值查找
    axes[1, 0].plot(fitted_time, fitted_amplitude, 'g-', alpha=0.5, label='拟合曲线')
    axes[1, 0].plot(fitted_time, smoothed_amplitude, 'b-', linewidth=2, label='平滑后曲线')
    axes[1, 0].plot(fitted_time[peaks], fitted_amplitude[peaks], 'r^', markersize=8, label='原始峰值')
    axes[1, 0].plot(fitted_time[smoothed_peaks], smoothed_amplitude[smoothed_peaks], 'mv', markersize=8, label='平滑后峰值')
    axes[1, 0].set_title('峰值查找结果')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('振幅 (mm)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # FFT频谱
    axes[1, 1].plot(positive_frequencies, positive_fft_magnitude, 'b-', linewidth=2)
    axes[1, 1].set_title('FFT频谱分析')
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('幅值')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(0, min(10, positive_frequencies.max()))
    
    # 滤波效果比较
    axes[2, 0].plot(fitted_time, smoothed_amplitude, 'k-', alpha=0.5, label='平滑信号')
    for i, (filter_name, filtered_signal) in enumerate(filtered_results.items()):
        axes[2, 0].plot(fitted_time, filtered_signal, linewidth=2, label=filter_name)
    axes[2, 0].set_title('滤波效果比较')
    axes[2, 0].set_xlabel('时间 (s)')
    axes[2, 0].set_ylabel('振幅 (mm)')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    # 滤波后FFT比较
    axes[2, 1].plot(positive_frequencies, positive_fft_magnitude, 'k-', alpha=0.5, label='原始频谱')
    for i, (filter_name, filtered_signal) in enumerate(filtered_results.items()):
        filtered_fft = fft(filtered_signal)
        filtered_magnitude = np.abs(filtered_fft[positive_freq_idx])
        axes[2, 1].plot(positive_frequencies, filtered_magnitude, linewidth=2, label=f'{filter_name}频谱')
    axes[2, 1].set_title('滤波后频谱比较')
    axes[2, 1].set_xlabel('频率 (Hz)')
    axes[2, 1].set_ylabel('幅值')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].set_xlim(0, min(10, positive_frequencies.max()))
    
    plt.tight_layout()
    plt.show()
    
    # 9. 结果统计
    print("\n=== 处理结果统计 ===")
    print(f"原始数据点数: {len(amplitude_data)}")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"拟合曲线点数: {len(fitted_amplitude)}")
    print(f"峰值数量 (原始): {len(peaks)}")
    print(f"峰值数量 (平滑后): {len(smoothed_peaks)}")
    print(f"主要频率成分: {positive_frequencies[np.argmax(positive_fft_magnitude)]:.3f} Hz")
    print(f"应用滤波器数量: {len(filtered_results)}")

def interactive_point_selection():
    """交互式选点功能"""
    print("\n=== 交互式选点模式 ===")
    
    # 加载数据
    file_path = r"d:\PELT\scipy\date\f-7.xlsx"
    df = load_data(file_path)
    
    if df is None:
        return
    
    # 选择数据范围
    start_row, end_row = 118, 299
    time_data, amplitude_data = select_data_points(df, start_row, end_row)
    
    while True:
        print("\n选点选项:")
        print("1. 自动选点")
        print("2. 手动输入起始点和点数")
        print("3. 退出")
        
        choice = input("请选择 (1-3): ").strip()
        
        if choice == '1':
            # 自动选点
            selected_time, selected_amplitude, start_idx, end_idx = dynamic_point_selection(
                time_data, amplitude_data, selection_method='auto'
            )
            break
        
        elif choice == '2':
            # 手动选点
            try:
                start_point = int(input("请输入起始点 (1-{}): ".format(len(amplitude_data))))
                num_points = int(input("请输入点数 (至少10个): "))
                
                if num_points < 10:
                    print("点数必须至少10个")
                    continue
                
                if start_point < 1 or start_point > len(amplitude_data):
                    print("起始点超出范围")
                    continue
                
                selected_time, selected_amplitude, start_idx, end_idx = dynamic_point_selection(
                    time_data, amplitude_data, selection_method='manual', 
                    start_point=start_point, num_points=num_points
                )
                break
                
            except ValueError:
                print("输入无效，请输入数字")
        
        elif choice == '3':
            print("退出选点模式")
            return None, None, None, None
        
        else:
            print("无效选择，请重新输入")
    
    return selected_time, selected_amplitude, start_idx, end_idx

if __name__ == "__main__":
    # 运行主处理流程
    main_processing_pipeline()
    
    # 可选：交互式选点模式
    # selected_time, selected_amplitude, start_idx, end_idx = interactive_point_selection()
    # if selected_time is not None:
    #     # 使用选定的点进行后续处理
    #     pass