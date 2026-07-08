# -*- coding: utf-8 -*-
"""
峰值检测模块
基于scipy.signal.find_peaks实现峰值查找与尖点去除
"""

import numpy as np
from scipy.signal import find_peaks, savgol_filter, peak_widths, peak_prominences
import matplotlib.pyplot as plt

class PeakDetection:
    """峰值检测类"""
    
    def __init__(self, signal, sampling_rate=1.0):
        """初始化峰值检测器"""
        self.signal = np.array(signal)
        self.sampling_rate = sampling_rate
        self.peaks = None
        self.properties = None
        self.smoothed_signal = None
        
        print(f"峰值检测器初始化完成")
        print(f"信号长度: {len(self.signal)}")
        print(f"采样率: {sampling_rate} Hz")
    
    def find_peaks_basic(self, height=None, threshold=None, distance=None, 
                        prominence=None, width=None, wlen=None, rel_height=0.5):
        """基本峰值查找"""
        
        # 设置默认参数
        if height is None:
            height = np.percentile(self.signal, 70)  # 高于70%分位数的峰值
        
        if distance is None:
            distance = max(1, len(self.signal) // 20)  # 最小距离为信号长度的5%
        
        # 查找峰值
        self.peaks, self.properties = find_peaks(
            self.signal, 
            height=height,
            threshold=threshold,
            distance=distance,
            prominence=prominence,
            width=width,
            wlen=wlen
        )
        
        # 计算峰值属性
        if len(self.peaks) > 0:
            self.properties['prominences'] = peak_prominences(self.signal, self.peaks)[0]
            self.properties['widths'] = peak_widths(self.signal, self.peaks, rel_height=rel_height)[0]
        
        print(f"找到 {len(self.peaks)} 个峰值")
        
        return self.peaks, self.properties
    
    def smooth_signal(self, window_length=51, polyorder=3):
        """平滑信号以去除尖点"""
        
        # 确保窗口长度为奇数
        if window_length % 2 == 0:
            window_length += 1
        
        # 确保窗口长度不超过信号长度
        window_length = min(window_length, len(self.signal))
        
        # 应用Savitzky-Golay滤波器
        self.smoothed_signal = savgol_filter(self.signal, window_length, polyorder)
        
        print(f"信号平滑完成 (窗口长度: {window_length}, 多项式阶数: {polyorder})")
        
        return self.smoothed_signal
    
    def find_peaks_after_smoothing(self, height=None, distance=None, prominence=None):
        """平滑后查找峰值"""
        
        if self.smoothed_signal is None:
            print("请先调用smooth_signal方法进行平滑")
            return None, None
        
        # 查找平滑后的峰值
        smoothed_peaks, smoothed_properties = find_peaks(
            self.smoothed_signal,
            height=height,
            distance=distance,
            prominence=prominence
        )
        
        # 计算峰值属性
        if len(smoothed_peaks) > 0:
            smoothed_properties['prominences'] = peak_prominences(self.smoothed_signal, smoothed_peaks)[0]
            smoothed_properties['widths'] = peak_widths(self.smoothed_signal, smoothed_peaks)[0]
        
        print(f"平滑后找到 {len(smoothed_peaks)} 个峰值")
        
        return smoothed_peaks, smoothed_properties
    
    def remove_spikes(self, spike_threshold=3.0):
        """去除尖点（异常值）"""
        
        if self.peaks is None:
            print("请先调用find_peaks_basic方法查找峰值")
            return None
        
        # 计算峰值的显著性
        if 'prominences' not in self.properties:
            self.properties['prominences'] = peak_prominences(self.signal, self.peaks)[0]
        
        # 计算峰值的Z-score（标准化值）
        peak_values = self.signal[self.peaks]
        peak_z_scores = np.abs((peak_values - np.mean(self.signal)) / np.std(self.signal))
        
        # 筛选非尖点峰值
        non_spike_mask = peak_z_scores < spike_threshold
        filtered_peaks = self.peaks[non_spike_mask]
        
        # 更新属性
        filtered_properties = {}
        for key, value in self.properties.items():
            if isinstance(value, np.ndarray) and len(value) == len(self.peaks):
                filtered_properties[key] = value[non_spike_mask]
        
        print(f"去除尖点后剩余 {len(filtered_peaks)} 个峰值")
        
        return filtered_peaks, filtered_properties
    
    def analyze_peak_properties(self, peaks=None):
        """分析峰值属性"""
        
        if peaks is None:
            if self.peaks is None:
                print("请先查找峰值")
                return None
            peaks = self.peaks
        
        if len(peaks) == 0:
            print("未找到峰值")
            return None
        
        # 计算各种属性
        peak_values = self.signal[peaks]
        prominences = peak_prominences(self.signal, peaks)[0]
        widths = peak_widths(self.signal, peaks)[0]
        
        # 统计信息
        stats = {
            'count': len(peaks),
            'mean_amplitude': np.mean(peak_values),
            'std_amplitude': np.std(peak_values),
            'max_amplitude': np.max(peak_values),
            'min_amplitude': np.min(peak_values),
            'mean_prominence': np.mean(prominences),
            'mean_width': np.mean(widths),
            'peak_positions': peaks,
            'peak_values': peak_values,
            'prominences': prominences,
            'widths': widths
        }
        
        print("峰值属性分析:")
        print(f"峰值数量: {stats['count']}")
        print(f"平均振幅: {stats['mean_amplitude']:.4f}")
        print(f"最大振幅: {stats['max_amplitude']:.4f}")
        print(f"平均显著性: {stats['mean_prominence']:.4f}")
        print(f"平均宽度: {stats['mean_width']:.4f}")
        
        return stats
    
    def plot_peak_detection(self, time_axis=None, original_peaks=None, smoothed_peaks=None, 
                           show_smoothed=True, show_original=True):
        """绘制峰值检测结果"""
        
        if time_axis is None:
            time_axis = np.arange(len(self.signal))
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 原始信号与峰值
        axes[0].plot(time_axis, self.signal, 'b-', linewidth=1, alpha=0.7, label='原始信号')
        
        if show_original and original_peaks is not None and len(original_peaks) > 0:
            axes[0].plot(time_axis[original_peaks], self.signal[original_peaks], 
                        'ro', markersize=8, label='原始峰值')
        
        if show_smoothed and self.smoothed_signal is not None:
            axes[0].plot(time_axis, self.smoothed_signal, 'g-', linewidth=2, label='平滑信号')
            
            if smoothed_peaks is not None and len(smoothed_peaks) > 0:
                axes[0].plot(time_axis[smoothed_peaks], self.smoothed_signal[smoothed_peaks], 
                            'm^', markersize=8, label='平滑后峰值')
        
        axes[0].set_xlabel('时间 (s)')
        axes[0].set_ylabel('振幅')
        axes[0].set_title('峰值检测结果')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 峰值属性分析
        if original_peaks is not None and len(original_peaks) > 0:
            axes[1].bar(range(len(original_peaks)), self.signal[original_peaks], 
                       alpha=0.7, label='峰值振幅')
            
            if 'prominences' in self.properties:
                axes2 = axes[1].twinx()
                axes2.plot(range(len(original_peaks)), self.properties['prominences'], 
                          'r-o', markersize=4, label='峰值显著性')
                axes2.set_ylabel('显著性')
                axes2.legend(loc='upper right')
        
        axes[1].set_xlabel('峰值索引')
        axes[1].set_ylabel('振幅')
        axes[1].set_title('峰值属性分析')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compare_detection_methods(self, time_axis=None):
        """比较不同检测方法"""
        
        if time_axis is None:
            time_axis = np.arange(len(self.signal))
        
        # 方法1: 基本峰值检测
        peaks_basic, _ = self.find_peaks_basic()
        
        # 方法2: 平滑后检测
        self.smooth_signal()
        peaks_smoothed, _ = self.find_peaks_after_smoothing()
        
        # 方法3: 去除尖点后检测
        peaks_filtered, _ = self.remove_spikes()
        
        # 绘制比较图
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # 基本检测
        axes[0].plot(time_axis, self.signal, 'b-', alpha=0.7, label='原始信号')
        axes[0].plot(time_axis[peaks_basic], self.signal[peaks_basic], 
                    'ro', markersize=6, label='基本检测峰值')
        axes[0].set_title('基本峰值检测')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 平滑后检测
        axes[1].plot(time_axis, self.signal, 'b-', alpha=0.3, label='原始信号')
        axes[1].plot(time_axis, self.smoothed_signal, 'g-', linewidth=2, label='平滑信号')
        axes[1].plot(time_axis[peaks_smoothed], self.smoothed_signal[peaks_smoothed], 
                    'm^', markersize=6, label='平滑后峰值')
        axes[1].set_title('平滑后峰值检测')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 去除尖点后检测
        axes[2].plot(time_axis, self.signal, 'b-', alpha=0.7, label='原始信号')
        axes[2].plot(time_axis[peaks_basic], self.signal[peaks_basic], 
                    'ro', markersize=4, alpha=0.5, label='所有峰值')
        axes[2].plot(time_axis[peaks_filtered], self.signal[peaks_filtered], 
                    'gs', markersize=6, label='去除尖点后峰值')
        axes[2].set_title('去除尖点后峰值检测')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 统计比较
        print("\n=== 检测方法比较 ===")
        print(f"基本检测峰值数量: {len(peaks_basic)}")
        print(f"平滑后检测峰值数量: {len(peaks_smoothed)}")
        print(f"去除尖点后峰值数量: {len(peaks_filtered)}")

def demonstrate_peak_detection():
    """演示峰值检测功能"""
    
    print("=== 峰值检测演示 ===")
    
    # 创建测试信号
    t = np.linspace(0, 10, 1000)
    signal = np.sin(2*np.pi*0.5*t) + 0.5*np.sin(2*np.pi*2*t) + 0.3*np.random.randn(len(t))
    
    # 添加一些明显的峰值
    signal[200] += 2.0  # 尖点
    signal[400] += 1.5  # 正常峰值
    signal[600] += 1.8  # 正常峰值
    signal[800] += 2.5  # 尖点
    
    print(f"测试信号长度: {len(signal)}")
    
    # 创建峰值检测器
    detector = PeakDetection(signal, sampling_rate=100)
    
    # 基本峰值检测
    print("\n1. 基本峰值检测...")
    peaks_basic, properties_basic = detector.find_peaks_basic()
    
    # 平滑信号
    print("\n2. 信号平滑...")
    smoothed_signal = detector.smooth_signal()
    
    # 平滑后峰值检测
    print("\n3. 平滑后峰值检测...")
    peaks_smoothed, properties_smoothed = detector.find_peaks_after_smoothing()
    
    # 去除尖点
    print("\n4. 去除尖点...")
    peaks_filtered, properties_filtered = detector.remove_spikes()
    
    # 分析峰值属性
    print("\n5. 峰值属性分析...")
    stats_basic = detector.analyze_peak_properties(peaks_basic)
    
    # 比较检测方法
    print("\n6. 检测方法比较...")
    detector.compare_detection_methods(t)
    
    print("演示完成")

def interactive_peak_detection():
    """交互式峰值检测"""
    
    print("\n=== 交互式峰值检测 ===")
    
    # 创建测试信号
    t = np.linspace(0, 5, 500)
    signal = np.sin(2*np.pi*1*t) + 0.3*np.sin(2*np.pi*3*t) + 0.2*np.random.randn(len(t))
    
    detector = PeakDetection(signal, sampling_rate=100)
    
    while True:
        print("\n选项:")
        print("1. 基本峰值检测")
        print("2. 平滑后检测")
        print("3. 去除尖点")
        print("4. 比较所有方法")
        print("5. 退出")
        
        choice = input("请选择 (1-5): ").strip()
        
        if choice == '1':
            # 基本检测
            peaks, properties = detector.find_peaks_basic()
            detector.plot_peak_detection(t, original_peaks=peaks)
            detector.analyze_peak_properties(peaks)
        
        elif choice == '2':
            # 平滑后检测
            detector.smooth_signal()
            peaks_smoothed, _ = detector.find_peaks_after_smoothing()
            detector.plot_peak_detection(t, smoothed_peaks=peaks_smoothed)
        
        elif choice == '3':
            # 去除尖点
            if detector.peaks is None:
                detector.find_peaks_basic()
            peaks_filtered, _ = detector.remove_spikes()
            detector.plot_peak_detection(t, original_peaks=detector.peaks)
        
        elif choice == '4':
            # 比较所有方法
            detector.compare_detection_methods(t)
        
        elif choice == '5':
            print("退出峰值检测")
            break
        
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    # 运行演示
    demonstrate_peak_detection()
    
    # 可选：交互式检测
    # interactive_peak_detection()