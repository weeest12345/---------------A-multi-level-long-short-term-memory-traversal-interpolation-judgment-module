# -*- coding: utf-8 -*-
"""
测试数据加载功能
"""

import numpy as np
import pandas as pd

def test_data_loading():
    """测试数据加载"""
    print("=== 测试数据加载 ===")
    
    try:
        file_path = 'd:\\PELT\\51\\date\\f-7.xlsx'
        print(f"尝试加载文件: {file_path}")
        
        data = pd.read_excel(file_path)
        print(f"✓ 文件加载成功")
        print(f"数据形状: {data.shape}")
        print(f"列名: {list(data.columns)}")
        
        # 提取118-299行数据
        subset = data.iloc[117:299]
        print(f"子集形状: {subset.shape}")
        
        # 测试F列和D列
        print("\n=== 测试F列（时间数据） ===")
        time_raw = subset.iloc[:, 4]
        print(f"F列数据类型: {time_raw.dtype}")
        print(f"F列前5个值: {time_raw.head()}")
        
        # 数值化处理
        time_data = pd.to_numeric(time_raw, errors='coerce')
        print(f"数值化后类型: {time_data.dtype}")
        print(f"数值化后前5个值: {time_data.head()}")
        print(f"有效数值数量: {time_data.notna().sum()}")
        
        print("\n=== 测试D列（振幅数据） ===")
        amplitude_raw = subset.iloc[:, 2]
        print(f"D列数据类型: {amplitude_raw.dtype}")
        print(f"D列前5个值: {amplitude_raw.head()}")
        
        # 数值化处理
        amplitude_data = pd.to_numeric(amplitude_raw, errors='coerce')
        print(f"数值化后类型: {amplitude_data.dtype}")
        print(f"数值化后前5个值: {amplitude_data.head()}")
        print(f"有效数值数量: {amplitude_data.notna().sum()}")
        
        # 数据清理
        valid_mask = ~np.isnan(time_data) & ~np.isnan(amplitude_data)
        time_clean = time_data[valid_mask].values
        amplitude_clean = amplitude_data[valid_mask].values
        
        print(f"\n=== 清理后数据 ===")
        print(f"有效数据点数: {len(time_clean)}")
        print(f"时间范围: {time_clean.min():.1f} - {time_clean.max():.1f}")
        print(f"振幅范围: {amplitude_clean.min():.3f} - {amplitude_clean.max():.3f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_data_loading()