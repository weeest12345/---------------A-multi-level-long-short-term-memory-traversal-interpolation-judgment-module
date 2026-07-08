# -*- coding: utf-8 -*-
"""
高级滤波处理模块 - 集成多种滤波方法
基于scipy.signal库实现
"""

import numpy as np
from scipy.signal import (
    butter, filtfilt, lfilter, lfiltic, sosfilt, sosfilt_zi, 
    sosfiltfilt, wiener, order_filter, medfilt, medfilt2d
)

class AdvancedFiltering:
    """高级滤波处理类"""
    
    def __init__(self, signal, sampling_rate=1.0):
        """初始化滤波器"""
        self.signal = np.array(signal)
        self.sampling_rate = sampling_rate
        self.filtered_signals = {}
    
    def butterworth_filter(self, lowcut=None, highcut=None, order=4, btype='band'):
        """巴特沃斯滤波器"""
        nyquist = 0.5 * self.sampling_rate
        
        if btype == 'low':
            # 低通滤波
            normal_cutoff = highcut / nyquist
            b, a = butter(order, normal_cutoff, btype='low', analog=False)
        elif btype == 'high':
            # 高通滤波
            normal_cutoff = lowcut / nyquist
            b, a = butter(order, normal_cutoff, btype='high', analog=False)
        else:
            # 带通滤波
            low = lowcut / nyquist
            high = highcut / nyquist
            b, a = butter(order, [low, high], btype='band')
        
        # 使用filtfilt消除相位失真
        filtered = filtfilt(b, a, self.signal)
        
        self.filtered_signals['butterworth'] = {
            'signal': filtered,
            'parameters': {'lowcut': lowcut, 'highcut': highcut, 'order': order, 'btype': btype}
        }
        return filtered
    
    def linear_filter(self, b, a, zi=None):
        """线性滤波器"""
        if zi is None:
            # 计算初始条件
            zi = lfiltic(b, a, [])
        
        filtered, zf = lfilter(b, a, self.signal, zi=zi)
        
        self.filtered_signals['linear'] = {
            'signal': filtered,
            'parameters': {'b': b, 'a': a, 'zi': zi}
        }
        return filtered
    
    def sos_filter(self, order=4, lowcut=None, highcut=None, btype='band'):
        """二阶节滤波器（数值更稳定）"""
        from scipy.signal import butter
        
        nyquist = 0.5 * self.sampling_rate
        
        if btype == 'low':
            normal_cutoff = highcut / nyquist
            sos = butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        elif btype == 'high':
            normal_cutoff = lowcut / nyquist
            sos = butter(order, normal_cutoff, btype='high', analog=False, output='sos')
        else:
            low = lowcut / nyquist
            high = highcut / nyquist
            sos = butter(order, [low, high], btype='band', analog=False, output='sos')
        
        # 计算零输入响应
        zi = sosfilt_zi(sos)
        
        # 应用滤波
        filtered, zf = sosfilt(sos, self.signal, zi=zi)
        
        self.filtered_signals['sos'] = {
            'signal': filtered,
            'parameters': {'order': order, 'lowcut': lowcut, 'highcut': highcut, 'btype': btype}
        }
        return filtered
    
    def sosfiltfilt_filter(self, order=4, lowcut=None, highcut=None, btype='band'):
        """二阶节双向滤波（无相位偏移）"""
        from scipy.signal import butter
        
        nyquist = 0.5 * self.sampling_rate
        
        if btype == 'low':
            normal_cutoff = highcut / nyquist
            sos = butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        elif btype == 'high':
            normal_cutoff = lowcut / nyquist
            sos = butter(order, normal_cutoff, btype='high', analog=False, output='sos')
        else:
            low = lowcut / nyquist
            high = highcut / nyquist
            sos = butter(order, [low, high], btype='band', analog=False, output='sos')
        
        # 双向滤波消除相位失真
        filtered = sosfiltfilt(sos, self.signal)
        
        self.filtered_signals['sosfiltfilt'] = {
            'signal': filtered,
            'parameters': {'order': order, 'lowcut': lowcut, 'highcut': highcut, 'btype': btype}
        }
        return filtered
    
    def wiener_filter(self, mysize=None, noise=None):
        """维纳滤波器（自适应去噪）"""
        filtered = wiener(self.signal, mysize=mysize, noise=noise)
        
        self.filtered_signals['wiener'] = {
            'signal': filtered,
            'parameters': {'mysize': mysize, 'noise': noise}
        }
        return filtered
    
    def order_statistic_filter(self, domain, rank):
        """顺序统计滤波器"""
        filtered = order_filter(self.signal, domain, rank)
        
        self.filtered_signals['order_statistic'] = {
            'signal': filtered,
            'parameters': {'domain': domain, 'rank': rank}
        }
        return filtered
    
    def median_filter_1d(self, kernel_size=3):
        """1D中值滤波器"""
        filtered = medfilt(self.signal, kernel_size=kernel_size)
        
        self.filtered_signals['median_1d'] = {
            'signal': filtered,
            'parameters': {'kernel_size': kernel_size}
        }
        return filtered
    
    def median_filter_2d(self, kernel_size=3):
        """2D中值滤波器（适用于图像去噪）"""
        # 将1D信号转换为2D进行处理
        signal_2d = self.signal.reshape(-1, 1)
        filtered_2d = medfilt2d(signal_2d, kernel_size=kernel_size)
        filtered = filtered_2d.flatten()
        
        self.filtered_signals['median_2d'] = {
            'signal': filtered,
            'parameters': {'kernel_size': kernel_size}
        }
        return filtered
    
    def apply_all_filters(self, filter_configs=None):
        """应用所有滤波器"""
        if filter_configs is None:
            filter_configs = {
                'butterworth': {'lowcut': 0.1, 'highcut': 0.4, 'order': 4},
                'median_1d': {'kernel_size': 5},
                'wiener': {'mysize': 5},
                'sosfiltfilt': {'lowcut': 0.1, 'highcut': 0.4, 'order': 4}
            }
        
        results = {}
        
        for filter_name, config in filter_configs.items():
            try:
                if filter_name == 'butterworth':
                    results[filter_name] = self.butterworth_filter(**config)
                elif filter_name == 'median_1d':
                    results[filter_name] = self.median_filter_1d(**config)
                elif filter_name == 'wiener':
                    results[filter_name] = self.wiener_filter(**config)
                elif filter_name == 'sosfiltfilt':
                    results[filter_name] = self.sosfiltfilt_filter(**config)
                # 可以继续添加其他滤波器
                
            except Exception as e:
                print(f"滤波器 {filter_name} 应用失败: {e}")
        
        return results
    
    def compare_filters(self, filter_names=None):
        """比较不同滤波器的效果"""
        import matplotlib.pyplot as plt
        
        if filter_names is None:
            filter_names = list(self.filtered_signals.keys())
        
        n_filters = len(filter_names)
        fig, axes = plt.subplots(n_filters + 1, 1, figsize=(12, 3*(n_filters + 1)))
        
        # 原始信号
        axes[0].plot(self.signal, 'k-', linewidth=2, label='原始信号')
        axes[0].set_title('原始信号')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 各滤波器效果
        for i, filter_name in enumerate(filter_names):
            ax = axes[i + 1]
            filtered_signal = self.filtered_signals[filter_name]['signal']
            
            ax.plot(self.signal, 'k-', alpha=0.3, label='原始信号')
            ax.plot(filtered_signal, 'r-', linewidth=2, label=f'{filter_name}滤波')
            ax.set_title(f'{filter_name}滤波器效果')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return self.filtered_signals

# 使用示例
def demonstrate_filtering():
    """演示滤波功能"""
    # 创建测试信号
    t = np.linspace(0, 1, 1000)
    signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
    signal += 0.2 * np.random.randn(len(t))  # 添加噪声
    
    print("=== 高级滤波处理演示 ===")
    
    # 创建滤波器实例
    filter_system = AdvancedFiltering(signal, sampling_rate=1000)
    
    # 应用各种滤波器
    print("1. 应用巴特沃斯滤波器...")
    filter_system.butterworth_filter(lowcut=10, highcut=15, order=4)
    
    print("2. 应用中值滤波器...")
    filter_system.median_filter_1d(kernel_size=5)
    
    print("3. 应用维纳滤波器...")
    filter_system.wiener_filter(mysize=5)
    
    print("4. 应用二阶节双向滤波...")
    filter_system.sosfiltfilt_filter(lowcut=10, highcut=15, order=4)
    
    # 比较滤波效果
    print("5. 比较滤波效果...")
    filter_system.compare_filters()
    
    print("滤波演示完成")

if __name__ == "__main__":
    demonstrate_filtering()