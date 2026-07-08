# -*- coding: utf-8 -*-
"""
拉格朗日拟合模块
基于scipy.interpolate.lagrange实现
"""

import numpy as np
from scipy.interpolate import lagrange
import matplotlib.pyplot as plt

class LagrangeInterpolation:
    """拉格朗日插值类"""
    
    def __init__(self, x_data, y_data):
        """初始化插值器"""
        self.x_data = np.array(x_data)
        self.y_data = np.array(y_data)
        
        # 验证数据
        if len(self.x_data) != len(self.y_data):
            raise ValueError("x_data和y_data长度必须相同")
        
        if len(self.x_data) < 2:
            raise ValueError("至少需要2个数据点进行插值")
        
        # 创建拉格朗日插值多项式
        self.polynomial = lagrange(self.x_data, self.y_data)
        
        print(f"拉格朗日插值器创建成功")
        print(f"数据点数: {len(self.x_data)}")
        print(f"多项式阶数: {len(self.x_data) - 1}")
    
    def interpolate(self, x_new):
        """在给定点进行插值"""
        return self.polynomial(x_new)
    
    def evaluate_at_point(self, x_point):
        """在单个点进行插值"""
        return self.polynomial(x_point)
    
    def get_polynomial_coefficients(self):
        """获取多项式系数"""
        return self.polynomial.coeffs
    
    def plot_interpolation(self, x_range=None, num_points=1000, show_original=True, show_fitted=True):
        """绘制插值结果"""
        if x_range is None:
            x_min, x_max = self.x_data.min(), self.x_data.max()
            x_range = np.linspace(x_min, x_max, num_points)
        else:
            x_range = np.array(x_range)
        
        y_fitted = self.interpolate(x_range)
        
        plt.figure(figsize=(10, 6))
        
        if show_original:
            plt.plot(self.x_data, self.y_data, 'ro-', markersize=8, linewidth=2, label='原始数据点')
        
        if show_fitted:
            plt.plot(x_range, y_fitted, 'b-', linewidth=2, label='拉格朗日拟合曲线')
        
        plt.xlabel('时间 (s)')
        plt.ylabel('振幅 (mm)')
        plt.title('拉格朗日插值拟合结果')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return x_range, y_fitted
    
    def calculate_error(self, x_test=None, y_test=None):
        """计算拟合误差"""
        if x_test is None or y_test is None:
            # 使用原始数据计算误差
            y_pred = self.interpolate(self.x_data)
            error = y_pred - self.y_data
        else:
            # 使用测试数据计算误差
            y_pred = self.interpolate(x_test)
            error = y_pred - y_test
        
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error**2))
        
        print(f"拟合误差统计:")
        print(f"平均绝对误差 (MAE): {mae:.6f}")
        print(f"均方根误差 (RMSE): {rmse:.6f}")
        
        return mae, rmse

def dynamic_point_selection(x_data, y_data, selection_method='auto', start_point=None, num_points=None):
    """动态选点功能"""
    
    if selection_method == 'auto':
        # 自动选择策略
        n_points = len(x_data)
        
        if n_points >= 20:
            # 策略1: 选择振幅变化最大的区间
            amplitude_diff = np.abs(np.diff(y_data))
            max_diff_start = np.argmax(amplitude_diff)
            start_idx = max(0, max_diff_start - 5)
            end_idx = min(n_points, start_idx + 10)
        
        elif n_points >= 15:
            # 策略2: 选择中间区间，避免边界效应
            start_idx = n_points // 2 - 7
            end_idx = start_idx + 10
            start_idx = max(0, start_idx)
            end_idx = min(n_points, end_idx)
        
        else:
            # 策略3: 数据较少，选择前10个点
            start_idx = 0
            end_idx = min(10, n_points)
    
    elif selection_method == 'manual' and start_point is not None and num_points is not None:
        # 手动选择
        start_idx = start_point - 1  # 转换为0-based索引
        end_idx = start_idx + num_points
        
        # 边界检查
        start_idx = max(0, start_idx)
        end_idx = min(len(x_data), end_idx)
    
    else:
        # 默认选择
        start_idx = 0
        end_idx = min(10, len(x_data))
    
    selected_x = x_data[start_idx:end_idx]
    selected_y = y_data[start_idx:end_idx]
    
    print(f"动态选点结果:")
    print(f"选点范围: 第{start_idx+1}-{end_idx}点")
    print(f"选点数量: {len(selected_x)}")
    print(f"时间范围: {selected_x.min():.3f} - {selected_x.max():.3f} s")
    print(f"振幅范围: {selected_y.min():.3f} - {selected_y.max():.3f} mm")
    
    return selected_x, selected_y, start_idx, end_idx

def demonstrate_lagrange_interpolation():
    """演示拉格朗日插值功能"""
    
    # 创建测试数据
    print("=== 拉格朗日插值演示 ===")
    
    # 示例数据：正弦波加噪声
    x_original = np.linspace(0, 2*np.pi, 20)
    y_original = np.sin(x_original) + 0.1 * np.random.randn(20)
    
    print(f"原始数据点数: {len(x_original)}")
    
    # 动态选点
    selected_x, selected_y, start_idx, end_idx = dynamic_point_selection(
        x_original, y_original, selection_method='auto'
    )
    
    # 创建拉格朗日插值器
    lagrange_interp = LagrangeInterpolation(selected_x, selected_y)
    
    # 获取多项式系数
    coefficients = lagrange_interp.get_polynomial_coefficients()
    print(f"多项式系数: {coefficients}")
    
    # 生成拟合曲线
    x_fitted = np.linspace(selected_x.min(), selected_x.max(), 1000)
    y_fitted = lagrange_interp.interpolate(x_fitted)
    
    # 计算误差
    mae, rmse = lagrange_interp.calculate_error()
    
    # 绘制结果
    plt.figure(figsize=(12, 8))
    
    # 原始数据
    plt.subplot(2, 1, 1)
    plt.plot(x_original, y_original, 'ko-', markersize=4, alpha=0.5, label='全部原始数据')
    plt.plot(selected_x, selected_y, 'ro-', markersize=6, linewidth=2, label='选点数据')
    plt.plot(x_fitted, y_fitted, 'b-', linewidth=2, label='拉格朗日拟合')
    plt.xlabel('时间 (s)')
    plt.ylabel('振幅 (mm)')
    plt.title('拉格朗日插值拟合')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 误差分析
    plt.subplot(2, 1, 2)
    y_pred_original = lagrange_interp.interpolate(x_original)
    error = y_pred_original - y_original
    
    plt.plot(x_original, error, 'g-', linewidth=2, label='拟合误差')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (s)')
    plt.ylabel('误差 (mm)')
    plt.title('拟合误差分析')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("演示完成")

def interactive_lagrange_demo():
    """交互式拉格朗日演示"""
    
    print("\n=== 交互式拉格朗日插值演示 ===")
    
    # 创建示例数据
    x_data = np.linspace(0, 10, 30)
    y_data = np.sin(x_data) + 0.2 * np.cos(2*x_data) + 0.1 * np.random.randn(30)
    
    while True:
        print("\n选项:")
        print("1. 自动选点并拟合")
        print("2. 手动输入选点参数")
        print("3. 显示数据统计")
        print("4. 退出")
        
        choice = input("请选择 (1-4): ").strip()
        
        if choice == '1':
            # 自动选点
            selected_x, selected_y, start_idx, end_idx = dynamic_point_selection(
                x_data, y_data, selection_method='auto'
            )
            
            # 创建插值器
            lagrange_interp = LagrangeInterpolation(selected_x, selected_y)
            
            # 绘制结果
            lagrange_interp.plot_interpolation()
            
            # 计算误差
            lagrange_interp.calculate_error()
        
        elif choice == '2':
            try:
                start_point = int(input("请输入起始点 (1-{}): ".format(len(x_data))))
                num_points = int(input("请输入点数 (至少2个): "))
                
                if num_points < 2:
                    print("点数必须至少2个")
                    continue
                
                if start_point < 1 or start_point > len(x_data):
                    print("起始点超出范围")
                    continue
                
                # 手动选点
                selected_x, selected_y, start_idx, end_idx = dynamic_point_selection(
                    x_data, y_data, selection_method='manual', 
                    start_point=start_point, num_points=num_points
                )
                
                # 创建插值器
                lagrange_interp = LagrangeInterpolation(selected_x, selected_y)
                
                # 绘制结果
                lagrange_interp.plot_interpolation()
                
                # 计算误差
                lagrange_interp.calculate_error()
                
            except ValueError:
                print("输入无效，请输入数字")
        
        elif choice == '3':
            print(f"数据统计:")
            print(f"数据点数: {len(x_data)}")
            print(f"时间范围: {x_data.min():.3f} - {x_data.max():.3f} s")
            print(f"振幅范围: {y_data.min():.3f} - {y_data.max():.3f} mm")
            print(f"振幅均值: {y_data.mean():.3f} mm")
            print(f"振幅标准差: {y_data.std():.3f} mm")
        
        elif choice == '4':
            print("退出演示")
            break
        
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    # 运行演示
    demonstrate_lagrange_interpolation()
    
    # 可选：交互式演示
    # interactive_lagrange_demo()