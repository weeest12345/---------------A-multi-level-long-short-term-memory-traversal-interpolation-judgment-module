# -*- coding: utf-8 -*-
"""
使用实际数据文件f-7.xlsx的信号处理程序（修正版）
处理118-299行F列时间数据和D列振幅数据
"""

import numpy as np
import pandas as pd
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, savgol_filter, butter, filtfilt, wiener, medfilt, sosfiltfilt

def load_real_data():
    """加载实际数据文件"""
    print("=== 加载实际数据文件 ===")
    
    try:
        # 读取Excel文件
        file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
        data = pd.read_excel(file_path)
        
        print(f"文件路径: {file_path}")
        print(f"数据总行数: {len(data)}")
        print(f"数据列数: {len(data.columns)}")
        
        # 提取118-299行数据（0索引为117-298）
        if len(data) < 299:
            print(f"警告: 数据行数不足299行，实际行数: {len(data)}")
            return None, None
        
        # 提取118-299行数据
        subset = data.iloc[117:299]  # 118-299行
        
        print(f"提取数据范围: 118-299行 (共{len(subset)}行)")
        
        # 根据数据检查结果，D列是第3列（索引2），F列是第5列（索引4）
        time_col_idx = 4  # F列（第5列）
        amplitude_col_idx = 2  # D列（第3列）
        
        print(f"使用列配置:")
        print(f"  时间数据列: 列{time_col_idx} (F列)")
        print(f"  振幅数据列: 列{amplitude_col_idx} (D列)")
        
        # 提取时间数据和振幅数据
        time_data = subset.iloc[:, time_col_idx].values
        amplitude_data = subset.iloc[:, amplitude_col_idx].values
        
        # 清理数据（去除NaN值）
        valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
        time_data = time_data[valid_mask]
        amplitude_data = amplitude_data[valid_mask]
        
        print(f"有效数据点数: {len(time_data)}")
        print(f"时间数据范围: {time_data.min():.3f} - {time_data.max():.3f}")
        print(f"振幅数据范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f}")
        
        return time_data, amplitude_data
        
    except Exception as e:
        print(f"加载数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def dynamic_point_selection(time_data, amplitude_data, min_points=10):
    """动态选点功能"""
    print("\n=== 步骤1: 动态选点 ===")
    
    if len(amplitude_data) < min_points:
        print(f"数据点数不足，无法选择{min_points}个连续点")
        return time_data, amplitude_data
    
    # 自动选择振幅变化最大的区间
    amplitude_diff = np.abs(np.diff(amplitude_data))
    if len(amplitude_diff) == 0:
        print("数据变化太小，无法选择")
        return time_data[:min_points], amplitude_data[:min_points]
    
    max_diff_start = np.argmax(amplitude_diff)
    start_idx = max(0, max_diff_start - min_points//2)
    end_idx = min(len(amplitude_data), start_idx + min_points)
    
    # 确保选择足够的点数
    if end_idx - start_idx < min_points:
        start_idx = max(0, len(amplitude_data) - min_points)
        end_idx = len(amplitude_data)
    
    selected_time = time_data[start_idx:end_idx]
    selected_amplitude = amplitude_data[start_idx:end_idx]
    
    print(f"选点范围: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"时间范围: {selected_time.min():.3f} - {selected_time.max():.3f}")
    print(f"振幅范围: {selected_amplitude.min():.3f} - {selected_amplitude.max():.3f}")
    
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
    window_length = min(51, len(fitted_amplitude) - 2)
    if window_length % 2 == 0:
        window_length -= 1  # 确保窗口长度为奇数
    
    smoothed_amplitude = savgol_filter(fitted_amplitude, window_length=window_length, polyorder=3)
    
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
    if len(positive_frequencies) > 0:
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
    else:
        print("没有有效的频率成分")
        main_frequency = 0
        main_amplitude = 0
    
    return positive_frequencies, positive_fft_magnitude

def filtering_processing(smoothed_amplitude, sampling_freq):
    """滤波处理"""
    print("\n=== 步骤5: 滤波处理 ===")
    
    filtered_signals = {}
    
    try:
        # 1. 巴特沃斯滤波器
        nyquist = 0.5 * sampling_freq
        low = 0.1 / nyquist
        high = 0.4 / nyquist
        b, a = butter(4, [low, high], btype='band')
        butterworth_filtered = filtfilt(b, a, smoothed_amplitude)
        filtered_signals['butterworth'] = butterworth_filtered
    except Exception as e:
        print(f"巴特沃斯滤波失败: {e}")
    
    try:
        # 2. 中值滤波
        kernel_size = min(5, len(smoothed_amplitude))
        if kernel_size % 2 == 0:
            kernel_size -= 1
        median_filtered = medfilt(smoothed_amplitude, kernel_size=kernel_size)
        filtered_signals['median'] = median_filtered
    except Exception as e:
        print(f"中值滤波失败: {e}")
    
    try:
        # 3. 维纳滤波
        wiener_filtered = wiener(smoothed_amplitude, mysize=5)
        filtered_signals['wiener'] = wiener_filtered
    except Exception as e:
        print(f"维纳滤波失败: {e}")
    
    try:
        # 4. 二阶节滤波
        nyquist = 0.5 * sampling_freq
        low = 0.1 / nyquist
        high = 0.4 / nyquist
        sos = butter(4, [low, high], btype='band', analog=False, output='sos')
        sos_filtered = sosfiltfilt(sos, smoothed_amplitude)
        filtered_signals['sosfiltfilt'] = sos_filtered
    except Exception as e:
        print(f"二阶节滤波失败: {e}")
    
    print(f"应用了 {len(filtered_signals)} 种滤波器:")
    for filter_name in filtered_signals.keys():
        print(f"  - {filter_name}")
    
    # 计算滤波效果
    if len(filtered_signals) > 0:
        print("\n滤波效果比较 (标准差降低百分比):")
        original_std = np.std(smoothed_amplitude)
        for filter_name, filtered_signal in filtered_signals.items():
            filtered_std = np.std(filtered_signal)
            reduction = (original_std - filtered_std) / original_std * 100
            print(f"  {filter_name}: {reduction:.1f}% 噪声降低")
    
    return filtered_signals

def main_processing_pipeline():
    """主处理流程"""
    print("=== 实际数据信号处理系统 ===")
    print("基于scipy库处理f-7.xlsx文件数据")
    print("处理118-299行F列时间数据和D列振幅数据")
    print("=" * 60)
    
    # 1. 加载实际数据
    time_data, amplitude_data = load_real_data()
    
    if time_data is None or amplitude_data is None or len(time_data) == 0:
        print("数据加载失败或数据为空，使用模拟数据进行演示")
        # 创建模拟数据作为备用
        t = np.linspace(0, 10, 182)
        amplitude_data = (
            2.0 * np.sin(2 * np.pi * 0.5 * t) +
            0.5 * np.sin(2 * np.pi * 2.0 * t) +
            0.3 * np.sin(2 * np.pi * 0.1 * t) +
            0.2 * np.random.randn(len(t))
        )
        time_data = t
        print("使用模拟数据继续处理...")
    
    # 2. 动态选点
    selected_time, selected_amplitude = dynamic_point_selection(time_data, amplitude_data)
    
    # 3. 拉格朗日拟合
    fitted_time, fitted_amplitude, poly = lagrange_interpolation(selected_time, selected_amplitude)
    
    # 4. 峰值检测与尖点去除
    peaks, smoothed_peaks, smoothed_amplitude = peak_detection_and_smoothing(fitted_amplitude)
    
    # 5. FFT变换
    dt = np.mean(np.diff(fitted_time)) if len(fitted_time) > 1 else 1.0
    positive_frequencies, positive_fft_magnitude = fft_transform(smoothed_amplitude, dt)
    
    # 6. 滤波处理
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    filtered_signals = filtering_processing(smoothed_amplitude, sampling_freq)
    
    # 7. 结果统计
    print("\n" + "=" * 60)
    print("=== 处理结果统计 ===")
    print(f"原始数据点数: {len(amplitude_data)}")
    print(f"选点数量: {len(selected_amplitude)}")
    print(f"拟合曲线点数: {len(fitted_amplitude)}")
    print(f"峰值数量 (原始): {len(peaks)}")
    print(f"峰值数量 (平滑后): {len(smoothed_peaks)}")
    
    if len(positive_frequencies) > 0:
        main_freq = positive_frequencies[np.argmax(positive_fft_magnitude)]
        print(f"主要频率成分: {main_freq:.3f} Hz")
    
    print(f"应用滤波器数量: {len(filtered_signals)}")
    
    # 8. 多项式系数输出
    coefficients = poly.coeffs
    print(f"\n拉格朗日多项式系数 (从高次到低次):")
    for i, coef in enumerate(coefficients):
        power = len(coefficients) - i - 1
        print(f"  x^{power}: {coef:.6f}")
    
    print("\n" + "=" * 60)
    print("实际数据处理流程完成!")

if __name__ == "__main__":
    main_processing_pipeline()