# -*- coding: utf-8 -*-
"""
交互式动态选点功能
支持用户手动选择或自动选择数据点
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
        
        # 提取118-299行数据
        subset = data.iloc[117:299]  # 118-299行
        
        # 提取F列（时间数据）和D列（振幅数据）
        time_data = subset.iloc[:, 4].values  # F列
        amplitude_data = subset.iloc[:, 2].values  # D列
        
        # 清理数据
        valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
        time_data = time_data[valid_mask]
        amplitude_data = amplitude_data[valid_mask]
        
        print(f"数据加载成功!")
        print(f"有效数据点数: {len(time_data)}")
        print(f"时间数据范围: {time_data.min():.1f} - {time_data.max():.1f}")
        print(f"振幅数据范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f}")
        
        return time_data, amplitude_data
        
    except Exception as e:
        print(f"加载数据时出错: {e}")
        return None, None

def display_data_preview(time_data, amplitude_data, num_points=20):
    """显示数据预览"""
    print("\n=== 数据预览 ===")
    print("序号\t时间\t振幅")
    print("-" * 30)
    
    for i in range(min(num_points, len(time_data))):
        print(f"{i+1:2d}\t{time_data[i]:.1f}\t{amplitude_data[i]:.3f}")
    
    if len(time_data) > num_points:
        print(f"... (共{len(time_data)}个数据点)")

def auto_point_selection(time_data, amplitude_data, min_points=10):
    """自动选点功能"""
    print("\n=== 自动选点模式 ===")
    
    # 方法1: 基于振幅变化率选择
    amplitude_diff = np.abs(np.diff(amplitude_data))
    if len(amplitude_diff) == 0:
        print("数据变化太小，使用默认选择")
        start_idx = 0
        end_idx = min_points
    else:
        max_diff_start = np.argmax(amplitude_diff)
        start_idx = max(0, max_diff_start - min_points//2)
        end_idx = min(len(amplitude_data), start_idx + min_points)
    
    # 确保选择足够的点数
    if end_idx - start_idx < min_points:
        start_idx = max(0, len(amplitude_data) - min_points)
        end_idx = len(amplitude_data)
    
    selected_time = time_data[start_idx:end_idx]
    selected_amplitude = amplitude_data[start_idx:end_idx]
    
    print(f"自动选择范围: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_amplitude)}")
    
    return selected_time, selected_amplitude

def manual_point_selection(time_data, amplitude_data):
    """手动选点功能"""
    print("\n=== 手动选点模式 ===")
    
    while True:
        try:
            print("\n请选择选点方式:")
            print("1. 指定起始点和点数")
            print("2. 指定起始点和结束点")
            print("3. 返回主菜单")
            
            choice = input("请输入选择 (1-3): ").strip()
            
            if choice == '1':
                start_point = int(input("请输入起始点序号 (1开始): ")) - 1
                num_points = int(input("请选择点数 (至少10个): "))
                
                if start_point < 0 or start_point >= len(time_data):
                    print("起始点序号无效!")
                    continue
                    
                if num_points < 10:
                    print("点数太少，至少需要10个点!")
                    continue
                    
                end_point = min(start_point + num_points, len(time_data))
                
            elif choice == '2':
                start_point = int(input("请输入起始点序号 (1开始): ")) - 1
                end_point = int(input("请输入结束点序号: "))
                
                if start_point < 0 or start_point >= len(time_data):
                    print("起始点序号无效!")
                    continue
                    
                if end_point <= start_point or end_point > len(time_data):
                    print("结束点序号无效!")
                    continue
                    
                num_points = end_point - start_point
                
                if num_points < 10:
                    print("点数太少，至少需要10个点!")
                    continue
                    
            elif choice == '3':
                return None, None
            else:
                print("无效选择!")
                continue
            
            selected_time = time_data[start_point:end_point]
            selected_amplitude = amplitude_data[start_point:end_point]
            
            print(f"\n选择结果:")
            print(f"范围: 第{start_point+1}-{end_point}点")
            print(f"点数: {len(selected_amplitude)}")
            print(f"时间范围: {selected_time.min():.1f} - {selected_time.max():.1f}")
            print(f"振幅范围: {selected_amplitude.min():.3f} - {selected_amplitude.max():.3f}")
            
            confirm = input("确认选择? (y/n): ").strip().lower()
            if confirm == 'y':
                return selected_time, selected_amplitude
            
        except ValueError:
            print("请输入有效的数字!")
        except Exception as e:
            print(f"选择过程中出错: {e}")

def peak_based_selection(time_data, amplitude_data, min_points=10):
    """基于峰值的选点功能"""
    print("\n=== 基于峰值的选点模式 ===")
    
    try:
        # 查找峰值
        peaks, properties = find_peaks(amplitude_data, height=np.mean(amplitude_data), distance=10)
        
        if len(peaks) == 0:
            print("未找到明显峰值，使用自动选点")
            return auto_point_selection(time_data, amplitude_data, min_points)
        
        print(f"找到 {len(peaks)} 个峰值")
        
        # 选择振幅最大的峰值
        peak_values = amplitude_data[peaks]
        main_peak_idx = peaks[np.argmax(peak_values)]
        
        # 以峰值为中心选择数据点
        start_idx = max(0, main_peak_idx - min_points//2)
        end_idx = min(len(amplitude_data), start_idx + min_points)
        
        selected_time = time_data[start_idx:end_idx]
        selected_amplitude = amplitude_data[start_idx:end_idx]
        
        print(f"基于峰值选择范围: 第{start_idx+1}-{end_idx}点")
        print(f"峰值位置: 第{main_peak_idx+1}点")
        print(f"峰值振幅: {amplitude_data[main_peak_idx]:.3f}")
        
        return selected_time, selected_amplitude
        
    except Exception as e:
        print(f"峰值选点失败: {e}")
        return auto_point_selection(time_data, amplitude_data, min_points)

def process_selected_points(selected_time, selected_amplitude):
    """处理选定的数据点"""
    print("\n=== 开始处理选定的数据点 ===")
    
    # 1. 拉格朗日拟合
    print("\n1. 拉格朗日拟合")
    poly = lagrange(selected_time, selected_amplitude)
    fitted_time = np.linspace(selected_time.min(), selected_time.max(), 1000)
    fitted_amplitude = poly(fitted_time)
    
    print(f"  多项式阶数: {len(selected_time) - 1}")
    print(f"  拟合点数: {len(fitted_time)}")
    
    # 2. 峰值检测
    print("\n2. 峰值检测")
    peaks, _ = find_peaks(fitted_amplitude, height=np.mean(fitted_amplitude), distance=50)
    print(f"  检测到峰值数量: {len(peaks)}")
    
    # 3. FFT变换
    print("\n3. FFT变换")
    dt = np.mean(np.diff(fitted_time)) if len(fitted_time) > 1 else 1.0
    fft_result = fft(fitted_amplitude)
    frequencies = fftfreq(len(fitted_amplitude), dt)
    
    positive_freq_idx = frequencies > 0
    positive_frequencies = frequencies[positive_freq_idx]
    positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
    
    if len(positive_frequencies) > 0:
        main_freq_idx = np.argmax(positive_fft_magnitude)
        main_frequency = positive_frequencies[main_freq_idx]
        print(f"  主要频率: {main_frequency:.3f} Hz")
    
    # 4. 滤波处理
    print("\n4. 滤波处理")
    sampling_freq = 1.0 / dt if dt > 0 else 1.0
    
    filtered_signals = {}
    try:
        # 巴特沃斯滤波
        nyquist = 0.5 * sampling_freq
        low = 0.1 / nyquist
        high = 0.4 / nyquist
        b, a = butter(4, [low, high], btype='band')
        butterworth_filtered = filtfilt(b, a, fitted_amplitude)
        filtered_signals['butterworth'] = butterworth_filtered
    except:
        pass
    
    try:
        # 中值滤波
        median_filtered = medfilt(fitted_amplitude, kernel_size=5)
        filtered_signals['median'] = median_filtered
    except:
        pass
    
    print(f"  应用滤波器数量: {len(filtered_signals)}")
    
    # 5. 结果统计
    print("\n5. 处理结果统计")
    print(f"  选点数量: {len(selected_amplitude)}")
    print(f"  拟合曲线点数: {len(fitted_amplitude)}")
    print(f"  峰值数量: {len(peaks)}")
    
    if len(positive_frequencies) > 0:
        print(f"  主要频率: {main_frequency:.3f} Hz")
    
    return {
        'selected_points': len(selected_amplitude),
        'fitted_points': len(fitted_amplitude),
        'peaks': len(peaks),
        'main_frequency': main_frequency if len(positive_frequencies) > 0 else 0,
        'filters_applied': len(filtered_signals)
    }

def interactive_main():
    """交互式主函数"""
    print("=== 交互式动态选点信号处理系统 ===")
    print("基于scipy库处理f-7.xlsx文件数据")
    
    # 加载数据
    time_data, amplitude_data = load_real_data()
    if time_data is None:
        print("数据加载失败!")
        return
    
    while True:
        print("\n" + "=" * 50)
        print("主菜单:")
        print("1. 显示数据预览")
        print("2. 自动选点处理")
        print("3. 手动选点处理")
        print("4. 基于峰值选点处理")
        print("5. 退出")
        
        choice = input("请选择操作 (1-5): ").strip()
        
        if choice == '1':
            display_data_preview(time_data, amplitude_data)
            
        elif choice == '2':
            selected_time, selected_amplitude = auto_point_selection(time_data, amplitude_data)
            if selected_time is not None:
                results = process_selected_points(selected_time, selected_amplitude)
                print("\n处理完成!")
                
        elif choice == '3':
            selected_time, selected_amplitude = manual_point_selection(time_data, amplitude_data)
            if selected_time is not None:
                results = process_selected_points(selected_time, selected_amplitude)
                print("\n处理完成!")
                
        elif choice == '4':
            selected_time, selected_amplitude = peak_based_selection(time_data, amplitude_data)
            if selected_time is not None:
                results = process_selected_points(selected_time, selected_amplitude)
                print("\n处理完成!")
                
        elif choice == '5':
            print("感谢使用，再见!")
            break
            
        else:
            print("无效选择，请重新输入!")

if __name__ == "__main__":
    interactive_main()