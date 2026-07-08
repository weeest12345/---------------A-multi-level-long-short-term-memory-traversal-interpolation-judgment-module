# -*- coding: utf-8 -*-
"""
增强版实际数据处理程序
基于f-7.xlsx文件的完整信号处理流程
"""

import numpy as np
import pandas as pd
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt, medfilt
import matplotlib.pyplot as plt

def load_enhanced_data():
    """增强版数据加载函数"""
    print("=== 增强版数据加载 ===")
    
    try:
        # 加载f-7.xlsx文件
        file_path = 'd:\\PELT\\51\\date\\f-7.xlsx'
        data = pd.read_excel(file_path)
        
        print(f"✓ 文件加载成功: {file_path}")
        print(f"原始数据形状: {data.shape}")
        
        # 提取118-299行数据
        subset = data.iloc[117:299]
        
        # 多列数据提取和分析 - 简化处理
        print("\n=== 各列数据分析 ===")
        for i in range(min(5, subset.shape[1])):  # 只分析前5列
            col_data = subset.iloc[:, i]
            valid_data = col_data.dropna()
            if len(valid_data) > 0:
                try:
                    # 尝试数值化处理
                    numeric_data = pd.to_numeric(valid_data, errors='coerce')
                    numeric_data = numeric_data.dropna()
                    if len(numeric_data) > 0:
                        print(f"列{i}: {len(numeric_data)}个有效数值, "
                              f"范围: {numeric_data.min():.3f} - {numeric_data.max():.3f}")
                except:
                    print(f"列{i}: {len(valid_data)}个有效值 (非数值类型)")
        
        # 确定时间列和振幅列（基于数据分析）
        time_col_idx = 4  # F列
        amplitude_col_idx = 2  # D列
        
        # 数值化处理时间数据
        time_raw = subset.iloc[:, time_col_idx]
        time_data = pd.to_numeric(time_raw, errors='coerce').values
        
        # 数值化处理振幅数据
        amplitude_raw = subset.iloc[:, amplitude_col_idx]
        amplitude_data = pd.to_numeric(amplitude_raw, errors='coerce').values
        
        # 数据清理
        valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
        time_data = time_data[valid_mask]
        amplitude_data = amplitude_data[valid_mask]
        
        print(f"\n✓ 数据提取完成")
        print(f"时间数据列: 第{time_col_idx}列")
        print(f"振幅数据列: 第{amplitude_col_idx}列")
        print(f"有效数据点数: {len(time_data)}")
        print(f"时间范围: {time_data.min():.1f} - {time_data.max():.1f}")
        print(f"振幅范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f}")
        
        return time_data, amplitude_data
        
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return None, None

def enhanced_lagrange_fit(time_data, amplitude_data, degree=None):
    """增强版拉格朗日拟合"""
    print("\n=== 增强版拉格朗日拟合 ===")
    
    if degree is None:
        degree = min(len(time_data) - 1, 10)  # 降低最大阶数避免数值不稳定
    
    # 数据标准化处理
    time_mean = np.mean(time_data)
    time_std = np.std(time_data)
    amplitude_mean = np.mean(amplitude_data)
    amplitude_std = np.std(amplitude_data)
    
    # 标准化数据
    normalized_time = (time_data - time_mean) / time_std if time_std > 0 else time_data
    normalized_amplitude = (amplitude_data - amplitude_mean) / amplitude_std if amplitude_std > 0 else amplitude_data
    
    # 选择拟合点
    if len(normalized_time) > degree + 1:
        # 均匀选择点
        indices = np.linspace(0, len(normalized_time)-1, degree+1, dtype=int)
        fit_time = normalized_time[indices]
        fit_amplitude = normalized_amplitude[indices]
    else:
        fit_time = normalized_time
        fit_amplitude = normalized_amplitude
    
    try:
        poly = lagrange(fit_time, fit_amplitude)
        fitted_time_normalized = np.linspace(normalized_time.min(), normalized_time.max(), 1000)
        fitted_amplitude_normalized = poly(fitted_time_normalized)
        
        # 反标准化
        fitted_time = fitted_time_normalized * time_std + time_mean
        fitted_amplitude = fitted_amplitude_normalized * amplitude_std + amplitude_mean
        
        # 计算拟合误差
        original_interp = np.interp(fitted_time, time_data, amplitude_data)
        mse = np.mean((fitted_amplitude - original_interp) ** 2)
        
        print(f"拟合阶数: {degree}")
        print(f"拟合点数: {len(fit_time)}")
        print(f"均方误差: {mse:.6f}")
        
        return fitted_time, fitted_amplitude, mse
        
    except Exception as e:
        print(f"拉格朗日拟合失败: {e}")
        # 使用线性插值作为备选方案
        fitted_time = np.linspace(time_data.min(), time_data.max(), 1000)
        fitted_amplitude = np.interp(fitted_time, time_data, amplitude_data)
        mse = 0.0
        
        print(f"使用线性插值作为备选方案")
        print(f"拟合点数: {len(fitted_amplitude)}")
        print(f"均方误差: {mse:.6f}")
        
        return fitted_time, fitted_amplitude, mse

def advanced_peak_detection(amplitude_data, prominence=0.1, distance=10):
    """高级峰值检测"""
    print("\n=== 高级峰值检测 ===")
    
    # 多参数峰值检测
    peaks_results = {}
    
    # 方法1: 基于高度
    peaks1, properties1 = find_peaks(amplitude_data, 
                                    height=np.mean(amplitude_data) + prominence * np.std(amplitude_data),
                                    distance=distance)
    
    # 方法2: 基于突出度
    peaks2, properties2 = find_peaks(amplitude_data, 
                                    prominence=prominence * np.std(amplitude_data),
                                    distance=distance)
    
    # 方法3: 基于宽度
    peaks3, properties3 = find_peaks(amplitude_data, 
                                    width=2,
                                    distance=distance)
    
    # 合并结果
    all_peaks = np.unique(np.concatenate([peaks1, peaks2, peaks3]))
    
    print(f"方法1检测到峰值: {len(peaks1)}个")
    print(f"方法2检测到峰值: {len(peaks2)}个")
    print(f"方法3检测到峰值: {len(peaks3)}个")
    print(f"合并后峰值总数: {len(all_peaks)}个")
    
    if len(all_peaks) > 0:
        peak_amplitudes = amplitude_data[all_peaks]
        main_peak_idx = all_peaks[np.argmax(peak_amplitudes)]
        print(f"主要峰值位置: {main_peak_idx}, 幅度: {peak_amplitudes.max():.3f}")
    
    return all_peaks

def enhanced_fft_analysis(time_data, amplitude_data):
    """增强版FFT分析"""
    print("\n=== 增强版FFT频谱分析 ===")
    
    # 计算采样频率
    dt = np.mean(np.diff(time_data)) if len(time_data) > 1 else 1.0
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    
    # FFT计算
    fft_result = fft(amplitude_data)
    frequencies = fftfreq(len(amplitude_data), dt)
    
    # 只考虑正频率
    positive_freq_idx = frequencies > 0
    positive_frequencies = frequencies[positive_freq_idx]
    positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
    
    # 找到主要频率成分
    if len(positive_frequencies) > 0:
        # 前5个主要频率
        top_indices = np.argsort(positive_fft_magnitude)[-5:][::-1]
        
        print(f"采样频率: {sampling_freq:.2f} Hz")
        print(f"Nyquist频率: {sampling_freq/2:.2f} Hz")
        print("前5个主要频率成分:")
        
        for i, idx in enumerate(top_indices):
            freq = positive_frequencies[idx]
            magnitude = positive_fft_magnitude[idx]
            print(f"  {i+1}. 频率: {freq:.3f} Hz, 幅度: {magnitude:.3f}")
    
    return positive_frequencies, positive_fft_magnitude

def multi_filter_processing(time_data, amplitude_data):
    """多滤波器处理"""
    print("\n=== 多滤波器处理 ===")
    
    dt = np.mean(np.diff(time_data)) if len(time_data) > 1 else 1.0
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    
    filtered_results = {}
    
    # 1. 巴特沃斯带通滤波
    try:
        nyquist = 0.5 * sampling_freq
        low = 0.05 / nyquist
        high = 0.3 / nyquist
        b, a = butter(4, [low, high], btype='band')
        butterworth_filtered = filtfilt(b, a, amplitude_data)
        filtered_results['butterworth'] = butterworth_filtered
        print("✓ 巴特沃斯带通滤波完成")
    except Exception as e:
        print(f"✗ 巴特沃斯滤波失败: {e}")
    
    # 2. 中值滤波
    try:
        median_filtered = medfilt(amplitude_data, kernel_size=5)
        filtered_results['median'] = median_filtered
        print("✓ 中值滤波完成")
    except Exception as e:
        print(f"✗ 中值滤波失败: {e}")
    
    # 3. 移动平均滤波
    try:
        window_size = 5
        moving_avg = np.convolve(amplitude_data, np.ones(window_size)/window_size, mode='same')
        filtered_results['moving_avg'] = moving_avg
        print("✓ 移动平均滤波完成")
    except Exception as e:
        print(f"✗ 移动平均滤波失败: {e}")
    
    return filtered_results

def enhanced_processing_pipeline():
    """增强版处理流程"""
    print("=" * 60)
    print("增强版信号处理系统")
    print("=" * 60)
    
    # 1. 数据加载
    time_data, amplitude_data = load_enhanced_data()
    if time_data is None:
        return
    
    # 2. 拉格朗日拟合
    fitted_time, fitted_amplitude, mse = enhanced_lagrange_fit(time_data, amplitude_data)
    
    # 3. 峰值检测
    peaks = advanced_peak_detection(fitted_amplitude)
    
    # 4. FFT分析 - 使用原始时间数据计算采样频率
    frequencies, fft_magnitude = enhanced_fft_analysis(time_data, amplitude_data)
    
    # 5. 滤波处理
    filtered_results = multi_filter_processing(fitted_time, fitted_amplitude)
    
    # 6. 结果汇总
    print("\n" + "=" * 60)
    print("处理结果汇总")
    print("=" * 60)
    
    results = {
        'original_points': len(time_data),
        'fitted_points': len(fitted_amplitude),
        'polynomial_degree': min(len(time_data) - 1, 15),
        'fitting_mse': mse,
        'peaks_detected': len(peaks),
        'main_frequencies': len(frequencies) if len(frequencies) > 0 else 0,
        'filters_applied': len(filtered_results)
    }
    
    for key, value in results.items():
        print(f"{key}: {value}")
    
    # 7. 可视化
    plot_results(time_data, amplitude_data, fitted_time, fitted_amplitude, 
                peaks, frequencies, fft_magnitude, filtered_results)

def plot_results(time_data, amplitude_data, fitted_time, fitted_amplitude,
                peaks, frequencies, fft_magnitude, filtered_results):
    """绘制处理结果"""
    plt.figure(figsize=(15, 10))
    
    # 子图1: 原始数据和拟合结果
    plt.subplot(2, 2, 1)
    plt.plot(time_data, amplitude_data, 'bo-', alpha=0.7, label='原始数据', markersize=3)
    plt.plot(fitted_time, fitted_amplitude, 'r-', linewidth=2, label='拟合曲线')
    if len(peaks) > 0:
        plt.plot(fitted_time[peaks], fitted_amplitude[peaks], 'go', 
                markersize=6, label='检测峰值')
    plt.xlabel('时间')
    plt.ylabel('振幅')
    plt.title('原始数据与拉格朗日拟合')
    plt.legend()
    plt.grid(True)
    
    # 子图2: FFT频谱
    plt.subplot(2, 2, 2)
    if len(frequencies) > 0:
        plt.plot(frequencies, fft_magnitude, 'b-')
        plt.xlabel('频率 (Hz)')
        plt.ylabel('幅度')
        plt.title('FFT频谱分析')
        plt.grid(True)
    
    # 子图3: 滤波结果对比
    plt.subplot(2, 2, 3)
    plt.plot(fitted_time, fitted_amplitude, 'k-', alpha=0.5, label='原始信号')
    colors = ['r', 'g', 'b']
    for i, (filter_name, filtered_data) in enumerate(filtered_results.items()):
        if len(filtered_data) == len(fitted_time):
            plt.plot(fitted_time, filtered_data, colors[i % 3] + '-', 
                    label=f'{filter_name}滤波', alpha=0.8)
    plt.xlabel('时间')
    plt.ylabel('振幅')
    plt.title('滤波处理结果对比')
    plt.legend()
    plt.grid(True)
    
    # 子图4: 数据分布
    plt.subplot(2, 2, 4)
    plt.hist(amplitude_data, bins=20, alpha=0.7, edgecolor='black')
    plt.xlabel('振幅值')
    plt.ylabel('频数')
    plt.title('振幅数据分布')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    enhanced_processing_pipeline()