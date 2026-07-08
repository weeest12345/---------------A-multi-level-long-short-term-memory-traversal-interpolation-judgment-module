# -*- coding: utf-8 -*-
"""
简化测试程序 - 不使用图形显示
"""

import numpy as np
import pandas as pd
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, savgol_filter, butter, filtfilt, wiener, medfilt, sosfiltfilt

def create_test_data():
    """创建测试数据"""
    print("=== 创建测试数据 ===")
    
    # 生成模拟振动数据 (118-299行共182个数据点)
    t = np.linspace(0, 10, 182)
    
    # 模拟振动信号
    signal = (
        2.0 * np.sin(2 * np.pi * 0.5 * t) +  # 基础振动
        0.5 * np.sin(2 * np.pi * 2.0 * t) +  # 高频成分
        0.3 * np.sin(2 * np.pi * 0.1 * t) +  # 低频漂移
        0.2 * np.random.randn(len(t))         # 随机噪声
    )
    
    # 添加尖点
    signal[30] += 1.5
    signal[80] += 2.0
    signal[120] += 1.8
    signal[160] += 2.2
    
    print(f"数据点数: {len(t)}")
    print(f"时间范围: {t.min():.2f} - {t.max():.2f} s")
    print(f"振幅范围: {signal.min():.3f} - {signal.max():.3f} mm")
    
    return t, signal

def dynamic_point_selection(time_data, amplitude_data):
    """动态选点功能"""
    print("\n=== 步骤1: 动态选点 ===")
    
    # 自动选择振幅变化最大的区间
    amplitude_diff = np.abs(np.diff(amplitude_data))
    max_diff_start = np.argmax(amplitude_diff)
    start_idx = max(0, max_diff_start - 5)
    end_idx = min(len(amplitude_data), start_idx + 10)
    
    selected_time = time_data[start_idx:end_idx]
    selected_amplitude = amplitude_data[start_idx:end_idx]
    
    print(f"选点范围: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"时间范围: {selected_time.min():.3f} - {selected_time.max():.3f} s")
    print(f"振幅范围: {selected_amplitude.min():.3f} - {selected_amplitude.max():.3f} mm")
    
    return selected_time, selected_amplitude

def lagrange_interpolation(selected_time, selected_amplitude):
    """拉格朗日拟合"""
    print("\n=== 步骤2: 拉格朗日拟合 ===")
    
    # 创建拉格朗日插值多项式
    poly = lagrange(selected_time, selected_amplitude)
    
    # 生成拟合曲线
    fitted_time = np.linspace(selected_time.min(), selected_time.max(), 1000)
    fitted_amplitude = poly(fitted_time)
    
    print(f"多项式阶数: {len(selected_time) - 1}")
    print(f"拟合点数: {len(fitted_time)}")
    
    # 计算拟合误差
    y_pred = poly(selected_time)
    error = y_pred - selected_amplitude
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    
    print(f"拟合误差 - MAE: {mae:.6f}, RMSE: {rmse:.6f}")
    
    return fitted_time, fitted_amplitude, poly

def peak_detection_and_smoothing(fitted_amplitude):
    """峰值检测与尖点去除"""
    print("\n=== 步骤3: 峰值检测与尖点去除 ===")
    
    # 查找峰值
    peaks, properties = find_peaks(fitted_amplitude, height=0, distance=50, prominence=0.1)
    
    print(f"原始峰值数量: {len(peaks)}")
    
    # 平滑处理去除尖点
    smoothed_amplitude = savgol_filter(fitted_amplitude, window_length=51, polyorder=3)
    
    # 平滑后再次查找峰值
    smoothed_peaks, _ = find_peaks(smoothed_amplitude, height=0, distance=50, prominence=0.1)
    
    print(f"平滑后峰值数量: {len(smoothed_peaks)}")
    
    # 分析峰值属性
    if len(peaks) > 0:
        peak_values = fitted_amplitude[peaks]
        print(f"峰值振幅范围: {peak_values.min():.3f} - {peak_values.max():.3f}")
    
    return peaks, smoothed_peaks, smoothed_amplitude

def fft_transform(smoothed_amplitude, dt):
    """FFT变换"""
    print("\n=== 步骤4: FFT变换 (时域转频域) ===")
    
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
    main_amplitude = positive_fft_magnitude[main_freq_idx]
    
    print(f"频率范围: {positive_frequencies.min():.3f} - {positive_frequencies.max():.3f} Hz")
    print(f"主要频率: {main_frequency:.3f} Hz (幅值: {main_amplitude:.3f})")
    
    # 找到前3个主要频率
    top3_idx = np.argsort(positive_fft_magnitude)[-3:][::-1]
    print("前3个主要频率成分:")
    for i, idx in enumerate(top3_idx):
        print(f"  第{i+1}名: {positive_frequencies[idx]:.3f} Hz (幅值: {positive_fft_magnitude[idx]:.3f})")
    
    return positive_frequencies, positive_fft_magnitude

def filtering_processing(smoothed_amplitude, sampling_freq):
    """滤波处理"""
    print("\n=== 步骤5: 滤波处理 ===")
    
    filtered_signals = {}
    
    # 1. 巴特沃斯滤波器
    nyquist = 0.5 * sampling_freq
    low = 0.1 / nyquist
    high = 0.4 / nyquist
    b, a = butter(4, [low, high], btype='band')
    butterworth_filtered = filtfilt(b, a, smoothed_amplitude)
    filtered_signals['butterworth'] = butterworth_filtered
    
    # 2. 中值滤波
    median_filtered = medfilt(smoothed_amplitude, kernel_size=5)
    filtered_signals['median'] = median_filtered
    
    # 3. 维纳滤波
    wiener_filtered = wiener(smoothed_amplitude, mysize=5)
    filtered_signals['wiener'] = wiener_filtered
    
    # 4. 二阶节滤波
    sos = butter(4, [low, high], btype='band', analog=False, output='sos')
    sos_filtered = sosfiltfilt(sos, smoothed_amplitude)
    filtered_signals['sosfiltfilt'] = sos_filtered
    
    print(f"应用了 {len(filtered_signals)} 种滤波器:")
    for filter_name in filtered_signals.keys():
        print(f"  - {filter_name}")
    
    # 计算滤波效果
    print("\n滤波效果比较 (标准差降低百分比):")
    original_std = np.std(smoothed_amplitude)
    for filter_name, filtered_signal in filtered_signals.items():
        filtered_std = np.std(filtered_signal)
        reduction = (original_std - filtered_std) / original_std * 100
        print(f"  {filter_name}: {reduction:.1f}% 噪声降低")
    
    return filtered_signals

def main_processing_pipeline():
    """主处理流程"""
    print("=== 振动信号处理系统演示 ===")
    print("基于scipy库的完整信号处理流程")
    print("=" * 50)
    
    # 1. 创建测试数据
    time_data, amplitude_data = create_test_data()
    
    # 2. 动态选点
    selected_time, selected_amplitude = dynamic_point_selection(time_data, amplitude_data)
    
    # 3. 拉格朗日拟合
    fitted_time, fitted_amplitude, poly = lagrange_interpolation(selected_time, selected_amplitude)
    
    # 4. 峰值检测与尖点去除
    peaks, smoothed_peaks, smoothed_amplitude = peak_detection_and_smoothing(fitted_amplitude)
    
    # 5. FFT变换
    dt = np.mean(np.diff(fitted_time))
    positive_frequencies, positive_fft_magnitude = fft_transform(smoothed_amplitude, dt)
    
    # 6. 滤波处理
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    filtered_signals = filtering_processing(smoothed_amplitude, sampling_freq)
    
    # 7. 结果统计
    print("\n" + "=" * 50)
    print("=== 处理结果统计 ===")
    print(f"原始数据点数: {len(amplitude_data)}")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"拟合曲线点数: {len(fitted_amplitude)}")
    print(f"峰值数量 (原始): {len(peaks)}")
    print(f"峰值数量 (平滑后): {len(smoothed_peaks)}")
    print(f"主要频率成分: {positive_frequencies[np.argmax(positive_fft_magnitude)]:.3f} Hz")
    print(f"应用滤波器数量: {len(filtered_signals)}")
    
    # 8. 多项式系数输出
    coefficients = poly.coeffs
    print(f"\n拉格朗日多项式系数 (从高次到低次):")
    for i, coef in enumerate(coefficients):
        power = len(coefficients) - i - 1
        print(f"  x^{power}: {coef:.6f}")
    
    print("\n" + "=" * 50)
    print("处理流程完成!")

if __name__ == "__main__":
    main_processing_pipeline()