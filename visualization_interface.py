# -*- coding: utf-8 -*-
"""
完整的可视化界面
基于matplotlib和tkinter构建的信号处理可视化系统
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.interpolate import lagrange
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt, medfilt
import matplotlib
matplotlib.use('TkAgg')

class SignalProcessingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("信号处理可视化系统")
        self.root.geometry("1200x800")
        
        # 数据存储
        self.time_data = None
        self.amplitude_data = None
        self.selected_time = None
        self.selected_amplitude = None
        self.results = {}
        
        # 创建界面
        self.create_widgets()
        
        # 自动加载数据
        self.load_default_data()
    
    def create_widgets(self):
        """创建界面组件"""
        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", width=300)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)
        
        # 右侧图形显示区域
        plot_frame = ttk.LabelFrame(main_frame, text="信号处理结果")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 创建控制面板组件
        self.create_control_panel(control_frame)
        
        # 创建图形显示区域
        self.create_plot_area(plot_frame)
    
    def create_control_panel(self, parent):
        """创建控制面板"""
        # 数据加载部分
        data_frame = ttk.LabelFrame(parent, text="数据管理")
        data_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(data_frame, text="加载默认数据", 
                  command=self.load_default_data).pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(data_frame, text="加载自定义文件", 
                  command=self.load_custom_file).pack(fill=tk.X, padx=5, pady=2)
        
        # 数据信息显示
        self.data_info_text = tk.Text(data_frame, height=4, width=35)
        self.data_info_text.pack(fill=tk.X, padx=5, pady=5)
        self.data_info_text.config(state=tk.DISABLED)
        
        # 选点方式选择
        selection_frame = ttk.LabelFrame(parent, text="选点方式")
        selection_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.selection_var = tk.StringVar(value="auto")
        ttk.Radiobutton(selection_frame, text="自动选点", 
                       variable=self.selection_var, value="auto").pack(anchor=tk.W)
        ttk.Radiobutton(selection_frame, text="手动选点", 
                       variable=self.selection_var, value="manual").pack(anchor=tk.W)
        ttk.Radiobutton(selection_frame, text="基于峰值选点", 
                       variable=self.selection_var, value="peak").pack(anchor=tk.W)
        
        # 手动选点参数
        manual_frame = ttk.Frame(selection_frame)
        manual_frame.pack(fill=tk.X, padx=20, pady=2)
        
        ttk.Label(manual_frame, text="起始点:").grid(row=0, column=0, sticky=tk.W)
        self.start_var = tk.StringVar(value="1")
        ttk.Entry(manual_frame, textvariable=self.start_var, width=8).grid(row=0, column=1, padx=5)
        
        ttk.Label(manual_frame, text="结束点:").grid(row=0, column=2, sticky=tk.W)
        self.end_var = tk.StringVar(value="50")
        ttk.Entry(manual_frame, textvariable=self.end_var, width=8).grid(row=0, column=3, padx=5)
        
        # 处理选项
        process_frame = ttk.LabelFrame(parent, text="处理选项")
        process_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.fit_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(process_frame, text="拉格朗日拟合", 
                       variable=self.fit_var).pack(anchor=tk.W)
        
        self.peak_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(process_frame, text="峰值检测", 
                       variable=self.peak_var).pack(anchor=tk.W)
        
        self.fft_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(process_frame, text="FFT变换", 
                       variable=self.fft_var).pack(anchor=tk.W)
        
        self.filter_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(process_frame, text="滤波处理", 
                       variable=self.filter_var).pack(anchor=tk.W)
        
        # 滤波器选择
        filter_frame = ttk.Frame(process_frame)
        filter_frame.pack(fill=tk.X, padx=20, pady=2)
        
        self.filter_type = tk.StringVar(value="butterworth")
        ttk.Radiobutton(filter_frame, text="巴特沃斯滤波", 
                       variable=self.filter_type, value="butterworth").pack(anchor=tk.W)
        ttk.Radiobutton(filter_frame, text="中值滤波", 
                       variable=self.filter_type, value="median").pack(anchor=tk.W)
        
        # 执行按钮
        ttk.Button(parent, text="开始处理", 
                  command=self.process_data).pack(fill=tk.X, padx=5, pady=10)
        
        # 结果显示
        result_frame = ttk.LabelFrame(parent, text="处理结果")
        result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.result_text = tk.Text(result_frame, height=8, width=35)
        scrollbar = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, 
                                 command=self.result_text.yview)
        self.result_text.config(yscrollcommand=scrollbar.set)
        
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(state=tk.DISABLED)
    
    def create_plot_area(self, parent):
        """创建图形显示区域"""
        # 创建matplotlib图形
        self.fig = Figure(figsize=(10, 8), dpi=100)
        
        # 创建子图网格
        self.ax1 = self.fig.add_subplot(221)  # 原始数据
        self.ax2 = self.fig.add_subplot(222)  # 拟合结果
        self.ax3 = self.fig.add_subplot(223)  # FFT频谱
        self.ax4 = self.fig.add_subplot(224)  # 滤波结果
        
        # 设置子图标题
        self.ax1.set_title('原始数据')
        self.ax2.set_title('拉格朗日拟合')
        self.ax3.set_title('FFT频谱分析')
        self.ax4.set_title('滤波处理结果')
        
        # 创建画布
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 添加工具栏
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        toolbar = NavigationToolbar2Tk(self.canvas, parent)
        toolbar.update()
    
    def load_default_data(self):
        """加载默认数据文件"""
        try:
            file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
            data = pd.read_excel(file_path)
            
            # 提取118-299行数据
            subset = data.iloc[117:299]
            
            # 提取F列（时间数据）和D列（振幅数据）
            time_data = subset.iloc[:, 4].values  # F列
            amplitude_data = subset.iloc[:, 2].values  # D列
            
            # 清理数据
            valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
            self.time_data = time_data[valid_mask]
            self.amplitude_data = amplitude_data[valid_mask]
            
            self.update_data_info()
            messagebox.showinfo("成功", "默认数据加载成功!")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载默认数据失败: {e}")
    
    def load_custom_file(self):
        """加载自定义数据文件"""
        file_path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("Excel文件", "*.xlsx"), ("CSV文件", "*.csv"), ("所有文件", "*.*")]
        )
        
        if file_path:
            try:
                if file_path.endswith('.xlsx'):
                    data = pd.read_excel(file_path)
                else:
                    data = pd.read_csv(file_path)
                
                # 简单处理：假设第一列是时间，第二列是振幅
                self.time_data = data.iloc[:, 0].values
                self.amplitude_data = data.iloc[:, 1].values
                
                # 清理数据
                valid_mask = ~np.isnan(self.time_data) & ~np.isnan(self.amplitude_data)
                self.time_data = self.time_data[valid_mask]
                self.amplitude_data = self.amplitude_data[valid_mask]
                
                self.update_data_info()
                messagebox.showinfo("成功", "自定义数据加载成功!")
                
            except Exception as e:
                messagebox.showerror("错误", f"加载自定义数据失败: {e}")
    
    def update_data_info(self):
        """更新数据信息显示"""
        if self.time_data is not None:
            info_text = f"数据信息:\n"
            info_text += f"数据点数: {len(self.time_data)}\n"
            info_text += f"时间范围: {self.time_data.min():.1f} - {self.time_data.max():.1f}\n"
            info_text += f"振幅范围: {self.amplitude_data.min():.3f} - {self.amplitude_data.max():.3f}"
            
            self.data_info_text.config(state=tk.NORMAL)
            self.data_info_text.delete(1.0, tk.END)
            self.data_info_text.insert(1.0, info_text)
            self.data_info_text.config(state=tk.DISABLED)
    
    def select_points(self):
        """选择数据点"""
        if self.time_data is None:
            return None, None
        
        selection_type = self.selection_var.get()
        
        if selection_type == "auto":
            # 自动选点
            min_points = 20
            start_idx = max(0, len(self.time_data) // 3)
            end_idx = min(len(self.time_data), start_idx + min_points)
            
        elif selection_type == "manual":
            # 手动选点
            try:
                start_idx = int(self.start_var.get()) - 1
                end_idx = int(self.end_var.get())
                
                if start_idx < 0 or start_idx >= len(self.time_data):
                    messagebox.showerror("错误", "起始点序号无效!")
                    return None, None
                if end_idx <= start_idx or end_idx > len(self.time_data):
                    messagebox.showerror("错误", "结束点序号无效!")
                    return None, None
                if end_idx - start_idx < 10:
                    messagebox.showerror("错误", "点数太少，至少需要10个点!")
                    return None, None
                    
            except ValueError:
                messagebox.showerror("错误", "请输入有效的数字!")
                return None, None
                
        elif selection_type == "peak":
            # 基于峰值选点
            try:
                peaks, _ = find_peaks(self.amplitude_data, height=np.mean(self.amplitude_data), distance=10)
                if len(peaks) > 0:
                    main_peak_idx = peaks[np.argmax(self.amplitude_data[peaks])]
                    start_idx = max(0, main_peak_idx - 15)
                    end_idx = min(len(self.time_data), main_peak_idx + 15)
                else:
                    start_idx = 0
                    end_idx = min(30, len(self.time_data))
            except:
                start_idx = 0
                end_idx = min(30, len(self.time_data))
        
        return self.time_data[start_idx:end_idx], self.amplitude_data[start_idx:end_idx]
    
    def process_data(self):
        """处理数据并显示结果"""
        if self.time_data is None:
            messagebox.showerror("错误", "请先加载数据!")
            return
        
        try:
            # 选择数据点
            self.selected_time, self.selected_amplitude = self.select_points()
            if self.selected_time is None:
                return
            
            # 清空图形
            for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
                ax.clear()
            
            # 绘制原始数据
            self.ax1.plot(self.selected_time, self.selected_amplitude, 'bo-', markersize=3)
            self.ax1.set_title(f'原始数据 (共{len(self.selected_amplitude)}个点)')
            self.ax1.set_xlabel('时间')
            self.ax1.set_ylabel('振幅')
            self.ax1.grid(True)
            
            # 处理结果存储
            self.results = {}
            result_text = "处理结果:\n"
            result_text += f"选点数量: {len(self.selected_amplitude)}\n"
            
            # 拉格朗日拟合
            if self.fit_var.get():
                poly = lagrange(self.selected_time, self.selected_amplitude)
                fitted_time = np.linspace(self.selected_time.min(), self.selected_time.max(), 1000)
                fitted_amplitude = poly(fitted_time)
                
                self.ax2.plot(self.selected_time, self.selected_amplitude, 'bo', markersize=3, label='原始点')
                self.ax2.plot(fitted_time, fitted_amplitude, 'r-', label='拟合曲线')
                self.ax2.set_title(f'拉格朗日拟合 (阶数{len(self.selected_time)-1})')
                self.ax2.legend()
                self.ax2.grid(True)
                
                result_text += f"拟合阶数: {len(self.selected_time)-1}\n"
                self.results['fitted_data'] = (fitted_time, fitted_amplitude)
            
            # 峰值检测
            if self.peak_var.get() and self.fit_var.get():
                fitted_time, fitted_amplitude = self.results.get('fitted_data', (None, None))
                if fitted_amplitude is not None:
                    peaks, properties = find_peaks(fitted_amplitude, height=np.mean(fitted_amplitude), distance=50)
                    self.ax2.plot(fitted_time[peaks], fitted_amplitude[peaks], 'ro', markersize=5, label='峰值')
                    result_text += f"检测到峰值: {len(peaks)}个\n"
                    self.results['peaks'] = peaks
            
            # FFT变换
            if self.fft_var.get() and self.fit_var.get():
                fitted_time, fitted_amplitude = self.results.get('fitted_data', (None, None))
                if fitted_amplitude is not None:
                    dt = np.mean(np.diff(fitted_time)) if len(fitted_time) > 1 else 1.0
                    fft_result = fft(fitted_amplitude)
                    frequencies = fftfreq(len(fitted_amplitude), dt)
                    
                    positive_freq_idx = frequencies > 0
                    positive_frequencies = frequencies[positive_freq_idx]
                    positive_fft_magnitude = np.abs(fft_result[positive_freq_idx])
                    
                    self.ax3.plot(positive_frequencies, positive_fft_magnitude)
                    self.ax3.set_title('FFT频谱分析')
                    self.ax3.set_xlabel('频率 (Hz)')
                    self.ax3.set_ylabel('幅度')
                    self.ax3.grid(True)
                    
                    if len(positive_frequencies) > 0:
                        main_freq_idx = np.argmax(positive_fft_magnitude)
                        main_frequency = positive_frequencies[main_freq_idx]
                        result_text += f"主要频率: {main_frequency:.3f} Hz\n"
                        self.results['main_frequency'] = main_frequency
            
            # 滤波处理
            if self.filter_var.get() and self.fit_var.get():
                fitted_time, fitted_amplitude = self.results.get('fitted_data', (None, None))
                if fitted_amplitude is not None:
                    dt = np.mean(np.diff(fitted_time)) if len(fitted_time) > 1 else 1.0
                    sampling_freq = 1.0 / dt if dt > 0 else 1.0
                    
                    filter_type = self.filter_type.get()
                    
                    if filter_type == "butterworth" and sampling_freq > 0:
                        try:
                            nyquist = 0.5 * sampling_freq
                            low = 0.1 / nyquist
                            high = 0.4 / nyquist
                            b, a = butter(4, [low, high], btype='band')
                            filtered = filtfilt(b, a, fitted_amplitude)
                            
                            self.ax4.plot(fitted_time, fitted_amplitude, 'b-', alpha=0.5, label='原始信号')
                            self.ax4.plot(fitted_time, filtered, 'r-', label='巴特沃斯滤波')
                            result_text += "应用滤波器: 巴特沃斯\n"
                            
                        except Exception as e:
                            self.ax4.text(0.5, 0.5, f"滤波失败: {e}", 
                                        transform=self.ax4.transAxes, ha='center')
                    
                    elif filter_type == "median":
                        try:
                            filtered = medfilt(fitted_amplitude, kernel_size=5)
                            
                            self.ax4.plot(fitted_time, fitted_amplitude, 'b-', alpha=0.5, label='原始信号')
                            self.ax4.plot(fitted_time, filtered, 'g-', label='中值滤波')
                            result_text += "应用滤波器: 中值\n"
                            
                        except Exception as e:
                            self.ax4.text(0.5, 0.5, f"滤波失败: {e}", 
                                        transform=self.ax4.transAxes, ha='center')
                    
                    self.ax4.legend()
                    self.ax4.set_title('滤波处理结果')
                    self.ax4.grid(True)
            
            # 更新结果显示
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(1.0, result_text)
            self.result_text.config(state=tk.DISABLED)
            
            # 更新画布
            self.fig.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            messagebox.showerror("错误", f"数据处理失败: {e}")

def main():
    """主函数"""
    root = tk.Tk()
    app = SignalProcessingGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()