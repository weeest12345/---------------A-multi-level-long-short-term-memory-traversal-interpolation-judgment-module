# -*- coding: utf-8 -*-
"""
动态选点模块 - 提供灵活的连续点选择功能
支持交互式输入和程序化接口
"""

import numpy as np
import pandas as pd

class DynamicPointSelector:
    """动态选点器类"""
    
    def __init__(self, time_data, vibration_data):
        """初始化选点器"""
        self.time_data = time_data
        self.vibration_data = vibration_data
        self.selected_ranges = []
    
    def select_points_interactive(self):
        """交互式选点 - 终端人工输入"""
        print(f"\n=== 动态选点模块 ===")
        print(f"数据总点数: {len(self.time_data)}")
        print(f"时间范围: {self.time_data[0]:.2f}s - {self.time_data[-1]:.2f}s")
        
        while True:
            try:
                print("\n选点选项:")
                print("1. 选择单个连续范围")
                print("2. 选择多个连续范围")
                print("3. 查看已选范围")
                print("4. 完成选点")
                
                choice = input("请选择操作 (1-4): ").strip()
                
                if choice == '1':
                    self._select_single_range()
                elif choice == '2':
                    self._select_multiple_ranges()
                elif choice == '3':
                    self._show_selected_ranges()
                elif choice == '4':
                    if not self.selected_ranges:
                        print("请至少选择一个范围")
                        continue
                    break
                else:
                    print("无效选择，请重新输入")
                    
            except KeyboardInterrupt:
                print("\n选点取消")
                return False
            except Exception as e:
                print(f"选点错误: {e}")
        
        return True
    
    def _select_single_range(self):
        """选择单个连续范围"""
        start_point = int(input("请输入起始点序号: "))
        end_point = int(input("请输入结束点序号: "))
        
        if self._validate_range(start_point, end_point):
            self.selected_ranges.append({
                'start': start_point-1,
                'end': end_point-1,
                'type': 'single'
            })
            print(f"已选择范围: 第{start_point}-{end_point}点")
    
    def _select_multiple_ranges(self):
        """选择多个连续范围"""
        print("请输入多个范围，格式: 起始点-结束点 (如: 1-10,15-25)")
        ranges_input = input("请输入范围: ")
        
        ranges = ranges_input.split(',')
        for range_str in ranges:
            try:
                start_str, end_str = range_str.split('-')
                start_point = int(start_str.strip())
                end_point = int(end_str.strip())
                
                if self._validate_range(start_point, end_point):
                    self.selected_ranges.append({
                        'start': start_point-1,
                        'end': end_point-1,
                        'type': 'multiple'
                    })
                    print(f"已选择范围: 第{start_point}-{end_point}点")
                    
            except ValueError:
                print(f"无效范围格式: {range_str}")
    
    def _validate_range(self, start_point, end_point):
        """验证范围有效性"""
        if start_point < 1 or end_point > len(self.time_data):
            print(f"范围无效: 必须在1-{len(self.time_data)}之间")
            return False
        
        if start_point >= end_point:
            print("起始点必须小于结束点")
            return False
        
        num_points = end_point - start_point + 1
        if num_points < 5:
            print("至少需要选择5个连续点")
            return False
            
        return True
    
    def _show_selected_ranges(self):
        """显示已选范围"""
        if not self.selected_ranges:
            print("暂无已选范围")
            return
            
        print("\n已选范围:")
        for i, range_info in enumerate(self.selected_ranges):
            start_idx, end_idx = range_info['start'], range_info['end']
            print(f"{i+1}. 第{start_idx+1}-{end_idx+1}点: "
                  f"时间{self.time_data[start_idx]:.2f}s-{self.time_data[end_idx]:.2f}s, "
                  f"共{end_idx-start_idx+1}个点")
    
    def get_selected_data(self):
        """获取选中的数据"""
        if not self.selected_ranges:
            return None
            
        selected_data = {
            'time_points': np.array([]),
            'vibration_points': np.array([]),
            'ranges': self.selected_ranges
        }
        
        for range_info in self.selected_ranges:
            start_idx, end_idx = range_info['start'], range_info['end']
            
            time_segment = self.time_data[start_idx:end_idx+1]
            vibration_segment = self.vibration_data[start_idx:end_idx+1]
            
            selected_data['time_points'] = np.concatenate([
                selected_data['time_points'], time_segment
            ])
            selected_data['vibration_points'] = np.concatenate([
                selected_data['vibration_points'], vibration_segment
            ])
        
        return selected_data

# 程序化选点接口函数
def select_points_by_algorithm(time_data, vibration_data, algorithm_type='auto', **kwargs):
    """
    程序化选点接口 - 供后续算法调用
    
    参数:
        time_data: 时间数据
        vibration_data: 振动数据
        algorithm_type: 选点算法类型
            'auto' - 自动选择变化显著区域
            'fixed' - 固定范围选择
            'peak_based' - 基于峰值选择
    
    返回:
        选中的数据字典
    """
    
    selector = DynamicPointSelector(time_data, vibration_data)
    
    if algorithm_type == 'fixed':
        # 固定范围选择
        start_point = kwargs.get('start_point', 1)
        end_point = kwargs.get('end_point', 10)
        
        if selector._validate_range(start_point, end_point):
            selector.selected_ranges.append({
                'start': start_point-1,
                'end': end_point-1,
                'type': 'fixed'
            })
    
    elif algorithm_type == 'peak_based':
        # 基于峰值选择
        from scipy.signal import find_peaks
        
        peaks, _ = find_peaks(vibration_data, 
                             height=np.mean(vibration_data),
                             distance=kwargs.get('distance', 10))
        
        window_size = kwargs.get('window_size', 5)
        
        for peak_idx in peaks:
            start_idx = max(0, peak_idx - window_size)
            end_idx = min(len(time_data)-1, peak_idx + window_size)
            
            selector.selected_ranges.append({
                'start': start_idx,
                'end': end_idx,
                'type': 'peak_based'
            })
    
    else:  # auto模式
        # 自动选择变化显著区域
        from scipy.signal import savgol_filter
        
        # 计算信号的一阶差分
        diff = np.diff(vibration_data)
        diff_abs = np.abs(diff)
        
        # 找到变化显著的区域
        threshold = np.mean(diff_abs) + np.std(diff_abs)
        significant_changes = np.where(diff_abs > threshold)[0]
        
        window_size = kwargs.get('window_size', 10)
        
        for change_idx in significant_changes:
            start_idx = max(0, change_idx - window_size)
            end_idx = min(len(time_data)-1, change_idx + window_size)
            
            selector.selected_ranges.append({
                'start': start_idx,
                'end': end_idx,
                'type': 'auto'
            })
    
    return selector.get_selected_data()

# 测试函数
def test_dynamic_selection():
    """测试动态选点功能"""
    # 创建测试数据
    time_data = np.linspace(0, 10, 100)
    vibration_data = np.sin(time_data) + 0.5 * np.random.randn(100)
    
    print("=== 测试动态选点模块 ===")
    
    # 测试交互式选点
    selector = DynamicPointSelector(time_data, vibration_data)
    
    # 模拟用户输入（实际使用时取消注释）
    # if selector.select_points_interactive():
    #     selected_data = selector.get_selected_data()
    #     print(f"选点成功: {len(selected_data['time_points'])}个点")
    
    # 测试程序化选点
    print("\n=== 程序化选点测试 ===")
    
    # 固定范围选择
    fixed_data = select_points_by_algorithm(time_data, vibration_data, 
                                          'fixed', start_point=5, end_point=15)
    print(f"固定范围选点: {len(fixed_data['time_points'])}个点")
    
    # 自动选点
    auto_data = select_points_by_algorithm(time_data, vibration_data, 'auto')
    print(f"自动选点: {len(auto_data['time_points'])}个点")

if __name__ == "__main__":
    test_dynamic_selection()