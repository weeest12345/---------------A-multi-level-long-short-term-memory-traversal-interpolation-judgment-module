# -*- coding: utf-8 -*-
"""
增强版交互式动态选点功能
支持多种选点策略和实时可视化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt, medfilt

class EnhancedPointSelector:
    def __init__(self):
        self.time_data = None
        self.amplitude_data = None
        self.selected_indices = None
        self.selected_time = None
        self.selected_amplitude = None
        self.results = {}
    
    def load_data(self):
        """加载数据"""
        print("=== 数据加载 ===")
        
        try:
            file_path = 'd:\\PELT\\51\\date\\f-7.xlsx'
            data = pd.read_excel(file_path)
            
            # 提取118-299行数据
            subset = data.iloc[117:299]
            
            # 数值化处理时间数据
            time_raw = subset.iloc[:, 4]  # F列
            time_data = pd.to_numeric(time_raw, errors='coerce').values
            
            # 数值化处理振幅数据
            amplitude_raw = subset.iloc[:, 2]  # D列
            amplitude_data = pd.to_numeric(amplitude_raw, errors='coerce').values
            
            # 清理数据
            valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
            self.time_data = time_data[valid_mask]
            self.amplitude_data = amplitude_data[valid_mask]
            
            print(f"✓ 数据加载成功")
            print(f"有效数据点数: {len(self.time_data)}")
            print(f"时间范围: {self.time_data.min():.1f} - {self.time_data.max():.1f}")
            print(f"振幅范围: {self.amplitude_data.min():.3f} - {self.amplitude_data.max():.3f}")
            
            return True
            
        except Exception as e:
            print(f"✗ 数据加载失败: {e}")
            return False
    
    def auto_selection(self, method='intelligent'):
        """自动选点策略"""
        print(f"\n=== 自动选点 ({method}) ===")
        
        if method == 'intelligent':
            # 智能选点：基于数据特征
            return self.intelligent_selection()
        elif method == 'uniform':
            # 均匀选点
            return self.uniform_selection()
        elif method == 'variance':
            # 基于方差选点
            return self.variance_based_selection()
        else:
            return self.intelligent_selection()
    
    def intelligent_selection(self):
        """智能选点策略"""
        n_points = len(self.time_data)
        
        # 策略1: 如果数据点较少，选择全部
        if n_points <= 30:
            indices = np.arange(n_points)
            print("策略: 数据点较少，选择全部数据")
        
        # 策略2: 基于峰值区域选择
        else:
            try:
                peaks, _ = find_peaks(self.amplitude_data, 
                                    height=np.mean(self.amplitude_data), 
                                    distance=10)
                
                if len(peaks) >= 2:
                    # 选择两个主要峰值之间的区域
                    main_peaks = peaks[np.argsort(self.amplitude_data[peaks])[-2:]]
                    start_idx = max(0, min(main_peaks) - 10)
                    end_idx = min(n_points, max(main_peaks) + 10)
                    indices = np.arange(start_idx, end_idx)
                    print(f"策略: 基于峰值区域选择 ({len(peaks)}个峰值)")
                else:
                    # 选择中间区域
                    start_idx = n_points // 3
                    end_idx = 2 * n_points // 3
                    indices = np.arange(start_idx, end_idx)
                    print("策略: 选择数据中间区域")
                    
            except:
                # 默认选择中间30个点
                start_idx = max(0, n_points // 2 - 15)
                end_idx = min(n_points, start_idx + 30)
                indices = np.arange(start_idx, end_idx)
                print("策略: 默认选择中间30个点")
        
        self.selected_indices = indices
        self.selected_time = self.time_data[indices]
        self.selected_amplitude = self.amplitude_data[indices]
        
        print(f"选点范围: 第{indices[0]+1}-{indices[-1]+1}点")
        print(f"选点数量: {len(indices)}")
        
        return indices
    
    def uniform_selection(self):
        """均匀选点策略"""
        n_points = len(self.time_data)
        target_points = min(30, n_points)
        
        # 均匀选择点
        indices = np.linspace(0, n_points-1, target_points, dtype=int)
        
        self.selected_indices = indices
        self.selected_time = self.time_data[indices]
        self.selected_amplitude = self.amplitude_data[indices]
        
        print(f"均匀选择 {target_points} 个点")
        
        return indices
    
    def variance_based_selection(self):
        """基于方差选点策略"""
        n_points = len(self.time_data)
        
        # 计算滑动窗口方差
        window_size = 5
        variances = []
        
        for i in range(n_points - window_size + 1):
            window_data = self.amplitude_data[i:i+window_size]
            variances.append(np.var(window_data))
        
        # 选择方差较大的区域
        target_points = min(30, n_points)
        high_var_indices = np.argsort(variances)[-target_points:]
        high_var_indices = np.sort(high_var_indices)
        
        # 扩展为连续区域
        start_idx = max(0, high_var_indices[0] - 5)
        end_idx = min(n_points, high_var_indices[-1] + 5)
        indices = np.arange(start_idx, end_idx)
        
        self.selected_indices = indices
        self.selected_time = self.time_data[indices]
        self.selected_amplitude = self.amplitude_data[indices]
        
        print(f"基于方差选择 {len(indices)} 个点")
        
        return indices
    
    def manual_selection(self, start_point, num_points):
        """手动选点"""
        print(f"\n=== 手动选点 ===")
        
        start_idx = start_point - 1  # 转换为0-based索引
        end_idx = start_idx + num_points
        
        if start_idx < 0 or end_idx > len(self.time_data):
            print("✗ 选点范围超出数据范围")
            return None
        
        if num_points < 10:
            print("✗ 点数太少，至少需要10个点")
            return None
        
        indices = np.arange(start_idx, end_idx)
        
        self.selected_indices = indices
        self.selected_time = self.time_data[indices]
        self.selected_amplitude = self.amplitude_data[indices]
        
        print(f"手动选择: 第{start_point}-{end_idx}点")
        print(f"选点数量: {num_points}")
        
        return indices
    
    def peak_based_selection(self, peak_prominence=0.5):
        """基于峰值选点"""
        print(f"\n=== 基于峰值选点 ===")
        
        try:
            peaks, properties = find_peaks(self.amplitude_data, 
                                         prominence=peak_prominence * np.std(self.amplitude_data),
                                         distance=10)
            
            if len(peaks) == 0:
                print("未检测到明显峰值，使用自动选点")
                return self.auto_selection()
            
            print(f"检测到 {len(peaks)} 个峰值")
            
            # 选择主要峰值周围的区域
            main_peak_idx = peaks[np.argmax(self.amplitude_data[peaks])]
            
            # 根据峰值数量调整选择范围
            if len(peaks) == 1:
                # 单个峰值，选择较大范围
                start_idx = max(0, main_peak_idx - 20)
                end_idx = min(len(self.time_data), main_peak_idx + 20)
            else:
                # 多个峰值，选择主要峰值周围
                start_idx = max(0, main_peak_idx - 15)
                end_idx = min(len(self.time_data), main_peak_idx + 15)
            
            indices = np.arange(start_idx, end_idx)
            
            self.selected_indices = indices
            self.selected_time = self.time_data[indices]
            self.selected_amplitude = self.amplitude_data[indices]
            
            print(f"基于峰值选择: 第{start_idx+1}-{end_idx}点")
            print(f"主要峰值位置: {main_peak_idx+1}, 幅度: {self.amplitude_data[main_peak_idx]:.3f}")
            
            return indices
            
        except Exception as e:
            print(f"峰值检测失败: {e}")
            return self.auto_selection()
    
    def process_selected_points(self):
        """处理选中的点"""
        if self.selected_time is None:
            print("✗ 请先选择数据点")
            return
        
        print("\n=== 信号处理 ===")
        
        # 1. 拉格朗日拟合
        print("1. 拉格朗日拟合")
        poly = lagrange(self.selected_time, self.selected_amplitude)
        fitted_time = np.linspace(self.selected_time.min(), self.selected_time.max(), 1000)
        fitted_amplitude = poly(fitted_time)
        
        # 2. 峰值检测
        print("2. 峰值检测")
        peaks, _ = find_peaks(fitted_amplitude, 
                            height=np.mean(fitted_amplitude), 
                            distance=50)
        
        # 3. FFT分析
        print("3. FFT分析")
        dt = np.mean(np.diff(fitted_time)) if len(fitted_time) > 1 else 1.0
        fft_result = fft(fitted_amplitude)
        frequencies = fftfreq(len(fitted_amplitude), dt)
        
        positive_freq_idx = frequencies > 0
        positive_frequencies = frequencies[positive_freq_idx]
        positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
        
        # 4. 滤波处理
        print("4. 滤波处理")
        filtered_results = {}
        
        try:
            # 中值滤波
            median_filtered = medfilt(fitted_amplitude, kernel_size=5)
            filtered_results['median'] = median_filtered
        except:
            pass
        
        # 存储结果
        self.results = {
            'fitted_time': fitted_time,
            'fitted_amplitude': fitted_amplitude,
            'peaks': peaks,
            'frequencies': positive_frequencies,
            'fft_magnitude': positive_fft_magnitude,
            'filtered': filtered_results
        }
        
        # 显示结果
        self.display_results()
    
    def display_results(self):
        """显示处理结果"""
        print("\n=== 处理结果 ===")
        print(f"选点数量: {len(self.selected_amplitude)}")
        print(f"拟合阶数: {len(self.selected_time) - 1}")
        print(f"检测峰值: {len(self.results['peaks'])}个")
        
        if len(self.results['frequencies']) > 0:
            main_freq_idx = np.argmax(self.results['fft_magnitude'])
            main_frequency = self.results['frequencies'][main_freq_idx]
            print(f"主要频率: {main_frequency:.3f} Hz")
    
    def plot_comparison(self):
        """绘制对比图"""
        if self.selected_time is None:
            print("✗ 请先选择数据点")
            return
        
        plt.figure(figsize=(12, 8))
        
        # 子图1: 原始数据与选点
        plt.subplot(2, 2, 1)
        plt.plot(self.time_data, self.amplitude_data, 'b-', alpha=0.3, label='全部数据')
        plt.plot(self.selected_time, self.selected_amplitude, 'ro-', 
                markersize=4, label='选中点')
        plt.xlabel('时间')
        plt.ylabel('振幅')
        plt.title('数据选点')
        plt.legend()
        plt.grid(True)
        
        # 子图2: 拟合结果
        if 'fitted_time' in self.results:
            plt.subplot(2, 2, 2)
            plt.plot(self.selected_time, self.selected_amplitude, 'bo', 
                    markersize=4, label='原始点')
            plt.plot(self.results['fitted_time'], self.results['fitted_amplitude'], 
                    'r-', label='拟合曲线')
            
            if len(self.results['peaks']) > 0:
                plt.plot(self.results['fitted_time'][self.results['peaks']], 
                        self.results['fitted_amplitude'][self.results['peaks']], 
                        'go', markersize=6, label='峰值')
            
            plt.xlabel('时间')
            plt.ylabel('振幅')
            plt.title('拉格朗日拟合')
            plt.legend()
            plt.grid(True)
        
        # 子图3: FFT频谱
        if 'frequencies' in self.results and len(self.results['frequencies']) > 0:
            plt.subplot(2, 2, 3)
            plt.plot(self.results['frequencies'], self.results['fft_magnitude'], 'b-')
            plt.xlabel('频率 (Hz)')
            plt.ylabel('幅度')
            plt.title('FFT频谱')
            plt.grid(True)
        
        # 子图4: 滤波结果
        if 'filtered' in self.results and self.results['filtered']:
            plt.subplot(2, 2, 4)
            plt.plot(self.results['fitted_time'], self.results['fitted_amplitude'], 
                    'k-', alpha=0.5, label='原始信号')
            
            colors = ['r', 'g', 'b']
            for i, (filter_name, filtered_data) in enumerate(self.results['filtered'].items()):
                plt.plot(self.results['fitted_time'], filtered_data, 
                        colors[i % 3] + '-', label=f'{filter_name}滤波')
            
            plt.xlabel('时间')
            plt.ylabel('振幅')
            plt.title('滤波处理')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.show()

def interactive_main():
    """交互式主函数"""
    selector = EnhancedPointSelector()
    
    # 加载数据
    if not selector.load_data():
        return
    
    while True:
        print("\n" + "=" * 50)
        print("增强版交互式选点系统")
        print("=" * 50)
        print("1. 数据预览")
        print("2. 自动选点 (智能策略)")
        print("3. 自动选点 (均匀策略)")
        print("4. 自动选点 (方差策略)")
        print("5. 手动选点")
        print("6. 基于峰值选点")
        print("7. 处理选中点")
        print("8. 显示结果图表")
        print("9. 退出")
        
        choice = input("请选择操作 (1-9): ").strip()
        
        if choice == '1':
            # 数据预览
            print(f"\n数据预览:")
            print(f"总点数: {len(selector.time_data)}")
            print(f"时间范围: {selector.time_data.min():.1f} - {selector.time_data.max():.1f}")
            print(f"振幅范围: {selector.amplitude_data.min():.3f} - {selector.amplitude_data.max():.3f}")
            
        elif choice == '2':
            selector.auto_selection('intelligent')
        
        elif choice == '3':
            selector.auto_selection('uniform')
        
        elif choice == '4':
            selector.auto_selection('variance')
        
        elif choice == '5':
            try:
                start_point = int(input("请输入起始点序号: "))
                num_points = int(input("请选择点数: "))
                selector.manual_selection(start_point, num_points)
            except ValueError:
                print("✗ 请输入有效的数字")
        
        elif choice == '6':
            try:
                prominence = float(input("请输入峰值突出度 (默认0.5): ") or "0.5")
                selector.peak_based_selection(prominence)
            except ValueError:
                print("✗ 请输入有效的数字")
        
        elif choice == '7':
            selector.process_selected_points()
        
        elif choice == '8':
            selector.plot_comparison()
        
        elif choice == '9':
            print("感谢使用增强版交互式选点系统!")
            break
        
        else:
            print("✗ 无效选择，请重新输入")

if __name__ == "__main__":
    interactive_main()