# -*- coding: utf-8 -*-
"""
简单数据测试程序
"""

import pandas as pd
import numpy as np

def test_data_loading():
    """测试数据加载"""
    print("=== 简单数据测试 ===")
    
    try:
        # 读取Excel文件
        file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
        print(f"尝试读取文件: {file_path}")
        
        data = pd.read_excel(file_path)
        print(f"读取成功! 数据形状: {data.shape}")
        
        # 检查118-299行数据
        if len(data) >= 299:
            subset = data.iloc[117:299]  # 118-299行
            print(f"118-299行数据形状: {subset.shape}")
            
            # 检查F列（第5列，索引4）和D列（第3列，索引2）
            print("\n检查F列（时间数据）:")
            f_col = subset.iloc[:, 4]
            print(f"F列非空值数量: {f_col.count()}")
            print(f"F列前5个值: {f_col.head().tolist()}")
            
            print("\n检查D列（振幅数据）:")
            d_col = subset.iloc[:, 2]
            print(f"D列非空值数量: {d_col.count()}")
            print(f"D列前5个值: {d_col.head().tolist()}")
            
            # 提取有效数据
            time_data = f_col.dropna().values
            amplitude_data = d_col.dropna().values
            
            print(f"\n有效时间数据点数: {len(time_data)}")
            print(f"有效振幅数据点数: {len(amplitude_data)}")
            
            if len(time_data) > 0 and len(amplitude_data) > 0:
                print("数据提取成功!")
                return time_data, amplitude_data
            else:
                print("数据提取失败，数据为空")
                return None, None
                
        else:
            print(f"数据行数不足299行，实际行数: {len(data)}")
            return None, None
            
    except Exception as e:
        print(f"读取数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def main():
    """主函数"""
    time_data, amplitude_data = test_data_loading()
    
    if time_data is not None and amplitude_data is not None:
        print("\n=== 数据处理测试 ===")
        print(f"时间数据范围: {time_data.min()} - {time_data.max()}")
        print(f"振幅数据范围: {amplitude_data.min()} - {amplitude_data.max()}")
        
        # 简单的数据处理测试
        from scipy.interpolate import lagrange
        
        # 选择前10个点进行测试
        test_points = min(10, len(time_data), len(amplitude_data))
        test_time = time_data[:test_points]
        test_amplitude = amplitude_data[:test_points]
        
        print(f"\n测试数据处理（使用前{test_points}个点）:")
        
        try:
            # 拉格朗日拟合测试
            poly = lagrange(test_time, test_amplitude)
            print("拉格朗日拟合成功!")
            print(f"多项式阶数: {len(test_time) - 1}")
            
            # FFT测试
            from scipy.fft import fft
            fft_result = fft(test_amplitude)
            print("FFT变换成功!")
            
        except Exception as e:
            print(f"数据处理测试失败: {e}")
    
    print("\n测试完成!")

if __name__ == "__main__":
    main()