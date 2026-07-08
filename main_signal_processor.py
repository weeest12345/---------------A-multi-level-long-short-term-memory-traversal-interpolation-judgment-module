# -*- coding: utf-8 -*-
"""
主信号处理程序
整合所有功能：数据加载、交互式选点、信号处理、可视化界面
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt, medfilt

def check_dependencies():
    """检查依赖库是否安装"""
    required_libraries = ['numpy', 'pandas', 'scipy', 'matplotlib', 'tkinter']
    
    print("=== 检查依赖库 ===")
    missing_libs = []
    
    for lib in required_libraries:
        try:
            if lib == 'tkinter':
                import tkinter
            else:
                __import__(lib)
            print(f"✓ {lib} - 已安装")
        except ImportError:
            missing_libs.append(lib)
            print(f"✗ {lib} - 未安装")
    
    if missing_libs:
        print(f"\n缺少以下库: {', '.join(missing_libs)}")
        print("请使用以下命令安装: pip install " + " ".join(missing_libs))
        return False
    
    print("所有依赖库检查通过!")
    return True

def load_data(file_path=None):
    """加载数据文件"""
    if file_path is None:
        file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
    
    print(f"=== 加载数据文件: {os.path.basename(file_path)} ===")
    
    try:
        # 读取Excel文件
        data = pd.read_excel(file_path)
        
        # 提取118-299行数据
        subset = data.iloc[117:299]
        
        # 提取F列（时间数据）和D列（振幅数据）
        time_data = subset.iloc[:, 4].values  # F列
        amplitude_data = subset.iloc[:, 2].values  # D列
        
        # 清理数据
        valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
        time_data = time_data[valid_mask]
        amplitude_data = amplitude_data[valid_mask]
        
        print(f"✓ 数据加载成功")
        print(f"   文件路径: {file_path}")
        print(f"   有效数据点数: {len(time_data)}")
        print(f"   时间数据范围: {time_data.min():.1f} - {time_data.max():.1f}")
        print(f"   振幅数据范围: {amplitude_data.min():.3f} - {amplitude_data.max():.3f}")
        
        return time_data, amplitude_data
        
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        return None, None

def process_signal(time_data, amplitude_data, selection_method='auto'):
    """信号处理主函数"""
    print(f"\n=== 信号处理 ({selection_method}选点) ===")
    
    # 选择数据点
    if selection_method == 'auto':
        # 自动选择中间20个点
        start_idx = max(0, len(time_data) // 2 - 10)
        end_idx = min(len(time_data), start_idx + 20)
        
    elif selection_method == 'peak':
        # 基于峰值选择
        peaks, _ = find_peaks(amplitude_data, height=np.mean(amplitude_data), distance=10)
        if len(peaks) > 0:
            main_peak_idx = peaks[np.argmax(amplitude_data[peaks])]
            start_idx = max(0, main_peak_idx - 10)
            end_idx = min(len(time_data), main_peak_idx + 10)
        else:
            start_idx = 0
            end_idx = min(20, len(time_data))
    
    else:
        # 默认选择前20个点
        start_idx = 0
        end_idx = min(20, len(time_data))
    
    selected_time = time_data[start_idx:end_idx]
    selected_amplitude = amplitude_data[start_idx:end_idx]
    
    print(f"选点范围: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_amplitude)}")
    
    # 1. 拉格朗日拟合
    print("\n1. 拉格朗日拟合")
    poly = lagrange(selected_time, selected_amplitude)
    fitted_time = np.linspace(selected_time.min(), selected_time.max(), 1000)
    fitted_amplitude = poly(fitted_time)
    print(f"  多项式阶数: {len(selected_time) - 1}")
    
    # 2. 峰值检测
    print("\n2. 峰值检测")
    peaks, properties = find_peaks(fitted_amplitude, height=np.mean(fitted_amplitude), distance=50)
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
    
    filtered_results = {}
    try:
        # 巴特沃斯滤波
        nyquist = 0.5 * sampling_freq
        low = 0.1 / nyquist
        high = 0.4 / nyquist
        b, a = butter(4, [low, high], btype='band')
        butterworth_filtered = filtfilt(b, a, fitted_amplitude)
        filtered_results['butterworth'] = butterworth_filtered
        print("  ✓ 巴特沃斯滤波完成")
    except Exception as e:
        print(f"  ✗ 巴特沃斯滤波失败: {e}")
    
    try:
        # 中值滤波
        median_filtered = medfilt(fitted_amplitude, kernel_size=5)
        filtered_results['median'] = median_filtered
        print("  ✓ 中值滤波完成")
    except Exception as e:
        print(f"  ✗ 中值滤波失败: {e}")
    
    # 5. 结果汇总
    print("\n=== 处理结果汇总 ===")
    results = {
        'selected_points': len(selected_amplitude),
        'fitted_points': len(fitted_amplitude),
        'polynomial_degree': len(selected_time) - 1,
        'peaks_detected': len(peaks),
        'main_frequency': main_frequency if len(positive_frequencies) > 0 else 0,
        'filters_applied': len(filtered_results)
    }
    
    for key, value in results.items():
        print(f"{key}: {value}")
    
    return results

def run_command_line_mode():
    """命令行模式运行"""
    print("=== 信号处理系统 - 命令行模式 ===")
    
    # 检查依赖
    if not check_dependencies():
        return
    
    # 加载数据
    time_data, amplitude_data = load_data()
    if time_data is None:
        return
    
    # 处理信号
    results_auto = process_signal(time_data, amplitude_data, 'auto')
    
    print("\n" + "="*50)
    print("命令行模式完成!")
    print("要使用图形界面，请运行: python visualization_interface.py")
    print("要使用交互式选点，请运行: python interactive_point_selection.py")

def run_visualization_mode():
    """启动可视化界面"""
    try:
        from visualization_interface import main as gui_main
        print("启动可视化界面...")
        gui_main()
    except ImportError as e:
        print(f"无法启动可视化界面: {e}")
        print("请确保所有依赖库已正确安装")

def run_interactive_mode():
    """启动交互式选点模式"""
    try:
        from interactive_point_selection import interactive_main
        print("启动交互式选点模式...")
        interactive_main()
    except ImportError as e:
        print(f"无法启动交互式模式: {e}")

def main():
    """主函数"""
    print("=== 信号处理系统 ===")
    print("基于scipy库的信号处理工具")
    print("作者: AI助手")
    print("版本: 1.0")
    print()
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    else:
        print("请选择运行模式:")
        print("1. 命令行模式 (默认)")
        print("2. 可视化界面")
        print("3. 交互式选点")
        print()
        
        choice = input("请输入选择 (1-3, 默认为1): ").strip()
        if choice == '2':
            mode = 'gui'
        elif choice == '3':
            mode = 'interactive'
        else:
            mode = 'cli'
    
    if mode in ['gui', 'visualization', '2']:
        run_visualization_mode()
    elif mode in ['interactive', '3']:
        run_interactive_mode()
    else:
        run_command_line_mode()

if __name__ == "__main__":
    main()