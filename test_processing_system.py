# -*- coding: utf-8 -*-
"""
测试处理系统 - 使用模拟数据演示完整处理流程
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, savgol_filter, butter, filtfilt
import sys
import os

# 导入自定义模块
sys.path.append(os.path.dirname(__file__))

def create_test_data():
    """创建测试数据"""
    print("=== 创建测试数据 ===")
    
    # 生成模拟振动数据
    t = np.linspace(0, 10, 182)  # 118-299行共182个数据点
    
    # 模拟振动信号：基础频率 + 高频噪声 + 随机尖点
    signal = (
        2.0 * np.sin(2 * np.pi * 0.5 * t) +  # 基础振动
        0.5 * np.sin(2 * np.pi * 2.0 * t) +  # 高频成分
        0.3 * np.sin(2 * np.pi * 0.1 * t) +  # 低频漂移
        0.2 * np.random.randn(len(t))         # 随机噪声
    )
    
    # 添加一些明显的尖点
    signal[30] += 1.5  # 尖点1
    signal[80] += 2.0  # 尖点2
    signal[120] += 1.8 # 尖点3
    signal[160] += 2.2 # 尖点4
    
    # 创建DataFrame模拟Excel结构
    df = pd.DataFrame({
        '时间列F': t,
        '振幅列D': signal
    })
    
    print(f"测试数据创建完成")
    print(f"数据点数: {len(df)}")
    print(f"时间范围: {t.min():.2f} - {t.max():.2f} s")
    print(f"振幅范围: {signal.min():.3f} - {signal.max():.3f} mm")
    
    return df, t, signal

def dynamic_point_selection(time_data, amplitude_data, selection_method='auto', start_point=None, num_points=None):
    """动态选点功能"""
    
    if selection_method == 'auto':
        # 自动选择：基于振幅变化最大的区间
        amplitude_diff = np.abs(np.diff(amplitude_data))
        max_diff_start = np.argmax(amplitude_diff)
        start_idx = max(0, max_diff_start - 5)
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

def lagrange_interpolation(selected_time, selected_amplitude):
    """拉格朗日拟合"""
    print("\n=== 拉格朗日拟合 ===")
    
    # 创建拉格朗日插值多项式
    poly = lagrange(selected_time, selected_amplitude)
    
    # 生成拟合曲线
    fitted_time = np.linspace(selected_time.min(), selected_time.max(), 1000)
    fitted_amplitude = poly(fitted_time)
    
    print(f"拉格朗日拟合完成")
    print(f"多项式阶数: {len(selected_time) - 1}")
    print(f"拟合点数: {len(fitted_time)}")
    
    return fitted_time, fitted_amplitude, poly

def peak_detection_and_smoothing(fitted_amplitude):
    """峰值检测与尖点去除"""
    print("\n=== 峰值检测与尖点去除 ===")
    
    # 查找峰值
    peaks, properties = find_peaks(fitted_amplitude, height=0, distance=50, prominence=0.1)
    
    print(f"原始峰值数量: {len(peaks)}")
    
    # 平滑处理去除尖点
    smoothed_amplitude = savgol_filter(fitted_amplitude, window_length=51, polyorder=3)
    
    # 平滑后再次查找峰值
    smoothed_peaks, _ = find_peaks(smoothed_amplitude, height=0, distance=50, prominence=0.1)
    
    print(f"平滑后峰值数量: {len(smoothed_peaks)}")
    
    return peaks, smoothed_peaks, smoothed_amplitude

def fft_transform(smoothed_amplitude, dt):
    """FFT变换"""
    print("\n=== FFT变换 (时域转频域) ===")
    
    # 执行FFT
    fft_result = fft(smoothed_amplitude)
    frequencies = fftfreq(len(smoothed_amplitude), dt)
    
    # 取正频率部分
    positive_freq_idx = frequencies > 0
    positive_frequencies = frequencies[positive_freq_idx]
    positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
    
    # 找到主要频率成分
    main_freq_idx = np.argmax(positive_fft_magnitude)
    main_frequency = positive_frequencies[main_freq_idx]
    
    print(f"频率范围: {positive_frequencies.min():.3f} - {positive_frequencies.max():.3f} Hz")
    print(f"主要频率成分: {main_frequency:.3f} Hz")
    
    return positive_frequencies, positive_fft_magnitude, fft_result

def filtering_processing(smoothed_amplitude, sampling_freq):
    """滤波处理"""
    print("\n=== 滤波处理 ===")
    
    filtered_signals = {}
    
    # 1. 巴特沃斯滤波器
    nyquist = 0.5 * sampling_freq
    low = 0.1 / nyquist
    high = 0.4 / nyquist
    b, a = butter(4, [low, high], btype='band')
    butterworth_filtered = filtfilt(b, a, smoothed_amplitude)
    filtered_signals['butterworth'] = butterworth_filtered
    
    # 2. 中值滤波
    from scipy.signal import medfilt
    median_filtered = medfilt(smoothed_amplitude, kernel_size=5)
    filtered_signals['median'] = median_filtered
    
    # 3. 维纳滤波
    from scipy.signal import wiener
    wiener_filtered = wiener(smoothed_amplitude, mysize=5)
    filtered_signals['wiener'] = wiener_filtered
    
    print(f"应用了 {len(filtered_signals)} 种滤波器")
    
    return filtered_signals

def visualize_results(time_data, amplitude_data, selected_time, selected_amplitude, 
                     fitted_time, fitted_amplitude, peaks, smoothed_peaks, smoothed_amplitude,
                     positive_frequencies, positive_fft_magnitude, filtered_signals):
    """可视化结果"""
    print("\n=== 结果可视化 ===")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # 1. 原始数据与选点
    axes[0, 0].plot(time_data, amplitude_data, 'b-', alpha=0.7, label='原始数据')
    axes[0, 0].plot(selected_time, selected_amplitude, 'ro-', markersize=6, label='选点数据')
    axes[0, 0].set_title('原始数据与动态选点')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('振幅 (mm)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 拉格朗日拟合
    axes[0, 1].plot(selected_time, selected_amplitude, 'ro-', markersize=6, label='选点数据')
    axes[0, 1].plot(fitted_time, fitted_amplitude, 'g-', linewidth=2, label='拉格朗日拟合')
    axes[0, 1].set_title('拉格朗日插值拟合')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('振幅 (mm)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 峰值检测
    axes[1, 0].plot(fitted_time, fitted_amplitude, 'g-', alpha=0.5, label='拟合曲线')
    axes[1, 0].plot(fitted_time, smoothed_amplitude, 'b-', linewidth=2, label='平滑后曲线')
    axes[1, 0].plot(fitted_time[peaks], fitted_amplitude[peaks], 'r^', markersize=8, label='原始峰值')
    axes[1, 0].plot(fitted_time[smoothed_peaks], smoothed_amplitude[smoothed_peaks], 'mv', markersize=8, label='平滑后峰值')
    axes[1, 0].set_title('峰值检测与尖点去除')
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('振幅 (mm)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. FFT频谱
    axes[1, 1].plot(positive_frequencies, positive_fft_magnitude, 'b-', linewidth=2)
    axes[1, 1].set_title('FFT频谱分析')
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('幅值')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(0, min(3, positive_frequencies.max()))
    
    # 5. 滤波效果比较
    axes[2, 0].plot(fitted_time, smoothed_amplitude, 'k-', alpha=0.5, label='平滑信号')
    colors = ['r', 'g', 'm', 'c']
    for i, (filter_name, filtered_signal) in enumerate(filtered_signals.items()):
        axes[2, 0].plot(fitted_time, filtered_signal, color=colors[i % len(colors)], 
                       linewidth=2, label=filter_name)
    axes[2, 0].set_title('滤波效果比较')
    axes[2, 0].set_xlabel('时间 (s)')
    axes[2, 0].set_ylabel('振幅 (mm)')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    # 6. 滤波后频谱比较
    axes[2, 1].plot(positive_frequencies, positive_fft_magnitude, 'k-', alpha=0.5, label='原始频谱')
    for i, (filter_name, filtered_signal) in enumerate(filtered_signals.items()):
        filtered_fft = fft(filtered_signal)
        filtered_magnitude = np.abs(filtered_fft)[:len(positive_frequencies)]
        axes[2, 1].plot(positive_frequencies, filtered_magnitude, 
                       color=colors[i % len(colors)], linewidth=2, label=f'{filter_name}频谱')
    axes[2, 1].set_title('滤波后频谱比较')
    axes[2, 1].set_xlabel('频率 (Hz)')
    axes[2, 1].set_ylabel('幅值')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].set_xlim(0, min(3, positive_frequencies.max()))
    
    plt.tight_layout()
    plt.show()

def main_processing_pipeline():
    """主处理流程"""
    print("=== 振动信号处理系统演示 ===")
    
    # 1. 创建测试数据
    df, time_data, amplitude_data = create_test_data()
    
    # 2. 动态选点
    selected_time, selected_amplitude, start_idx, end_idx = dynamic_point_selection(
        time_data, amplitude_data, selection_method='auto'
    )
    
    # 3. 拉格朗日拟合
    fitted_time, fitted_amplitude, poly = lagrange_interpolation(selected_time, selected_amplitude)
    
    # 4. 峰值检测与尖点去除
    peaks, smoothed_peaks, smoothed_amplitude = peak_detection_and_smoothing(fitted_amplitude)
    
    # 5. FFT变换
    dt = np.mean(np.diff(fitted_time))
    positive_frequencies, positive_fft_magnitude, fft_result = fft_transform(smoothed_amplitude, dt)
    
    # 6. 滤波处理
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    filtered_signals = filtering_processing(smoothed_amplitude, sampling_freq)
    
    # 7. 可视化结果
    visualize_results(time_data, amplitude_data, selected_time, selected_amplitude,
                     fitted_time, fitted_amplitude, peaks, smoothed_peaks, smoothed_amplitude,
                     positive_frequencies, positive_fft_magnitude, filtered_signals)
    
    # 8. 结果统计
    print("\n=== 处理结果统计 ===")
    print(f"原始数据点数: {len(amplitude_data)}")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"拟合曲线点数: {len(fitted_amplitude)}")
    print(f"峰值数量 (原始): {len(peaks)}")
    print(f"峰值数量 (平滑后): {len(smoothed_peaks)}")
    print(f"主要频率成分: {positive_frequencies[np.argmax(positive_fft_magnitude)]:.3f} Hz")
    print(f"应用滤波器数量: {len(filtered_signals)}")
    
    # 9. 多项式系数输出
    coefficients = poly.coeffs
    print(f"\n拉格朗日多项式系数 (从高次到低次):")
    for i, coef in enumerate(coefficients):
        print(f"x^{len(coefficients)-i-1}: {coef:.6f}")

def interactive_processing():
    """交互式处理模式"""
    
    print("\n=== 交互式信号处理 ===")
    
    # 创建测试数据
    df, time_data, amplitude_data = create_test_data()
    
    while True:
        print("\n处理选项:")
        print("1. 自动选点处理")
        print("2. 手动输入选点参数")
        print("3. 显示数据统计")
        print("4. 运行完整处理流程")
        print("5. 退出")
        
        choice = input("请选择 (1-5): ").strip()
        
        if choice == '1':
            # 自动选点处理
            selected_time, selected_amplitude, _, _ = dynamic_point_selection(
                time_data, amplitude_data, selection_method='auto'
            )
            
            # 执行完整处理流程
            fitted_time, fitted_amplitude, poly = lagrange_interpolation(selected_time, selected_amplitude)
            peaks, smoothed_peaks, smoothed_amplitude = peak_detection_and_smoothing(fitted_amplitude)
            dt = np.mean(np.diff(fitted_time))
            positive_frequencies, positive_fft_magnitude, _ = fft_transform(smoothed_amplitude, dt)
            sampling_freq = 1.0 / dt if dt > 0 else 1.0
            filtered_signals = filtering_processing(smoothed_amplitude, sampling_freq)
            
            # 可视化
            visualize_results(time_data, amplitude_data, selected_time, selected_amplitude,
                            fitted_time, fitted_amplitude, peaks, smoothed_peaks, smoothed_amplitude,
                            positive_frequencies, positive_fft_magnitude, filtered_signals)
        
        elif choice == '2':
            try:
                start_point = int(input("请输入起始点 (1-{}): ".format(len(amplitude_data))))
                num_points = int(input("请输入点数 (至少10个): "))
                
                if num_points < 10:
                    print("点数必须至少10个")
                    continue
                
                if start_point < 1 or start_point > len(amplitude_data):
                    print("起始点超出范围")
                    continue
                
                # 手动选点处理
                selected_time, selected_amplitude, _, _ = dynamic_point_selection(
                    time_data, amplitude_data, selection_method='manual', 
                    start_point=start_point, num_points=num_points
                )
                
                # 执行完整处理流程
                fitted_time, fitted_amplitude, poly = lagrange_interpolation(selected_time, selected_amplitude)
                peaks, smoothed_peaks, smoothed_amplitude = peak_detection_and_smoothing(fitted_amplitude)
                dt = np.mean(np.diff(fitted_time))
                positive_frequencies, positive_fft_magnitude, _ = fft_transform(smoothed_amplitude, dt)
                sampling_freq = 1.0 / dt if dt > 0 else 1.0
                filtered_signals = filtering_processing(smoothed_amplitude, sampling_freq)
                
                # 可视化
                visualize_results(time_data, amplitude_data, selected_time, selected_amplitude,
                                fitted_time, fitted_amplitude, peaks, smoothed_peaks, smoothed_amplitude,
                                positive_frequencies, positive_fft_magnitude, filtered_signals)
                
            except ValueError:
                print("输入无效，请输入数字")
        
        elif choice == '3':
            print(f"数据统计:")
            print(f"数据点数: {len(time_data)}")
            print(f"时间范围: {time_data.min():.3f} - {time_data.max():.3f} s")
            print(f"振幅范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f} mm")
            print(f"振幅均值: {amplitude_data.mean():.3f} mm")
            print(f"振幅标准差: {amplitude_data.std():.3f} mm")
        
        elif choice == '4':
            # 运行完整处理流程
            main_processing_pipeline()
        
        elif choice == '5':
            print("退出处理系统")
            break
        
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    # 运行主处理流程
    main_processing_pipeline()
    
    # 可选：交互式处理模式
    # interactive_processing()