# -*- coding: utf-8 -*-
"""
详细检查f-7.xlsx数据文件结构
"""

import pandas as pd
import numpy as np

def detailed_data_check():
    """详细检查数据文件结构"""
    print("=== 详细数据文件检查 ===")
    
    try:
        # 读取Excel文件
        file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
        data = pd.read_excel(file_path)
        
        print(f"文件路径: {file_path}")
        print(f"数据形状: {data.shape}")
        print(f"行数: {data.shape[0]}, 列数: {data.shape[1]}")
        
        print("\n=== 详细列信息 ===")
        for i, col in enumerate(data.columns):
            col_data = data.iloc[:, i]
            print(f"\n列{i}:")
            print(f"  列名: {repr(col)}")
            print(f"  数据类型: {col_data.dtype}")
            print(f"  非空值数量: {col_data.count()}")
            print(f"  空值数量: {col_data.isnull().sum()}")
            print(f"  唯一值数量: {col_data.nunique()}")
            
            # 显示前5个非空值
            non_null_values = col_data.dropna().head()
            if len(non_null_values) > 0:
                print(f"  前5个非空值:")
                for j, val in enumerate(non_null_values):
                    print(f"    行{j}: {repr(val)}")
        
        print("\n=== 检查118-299行数据 ===")
        if len(data) >= 299:
            subset = data.iloc[117:299]  # 118-299行
            print(f"118-299行数据形状: {subset.shape}")
            
            # 检查每列的数据类型和内容
            for i, col in enumerate(subset.columns):
                col_data = subset.iloc[:, i]
                print(f"\n列{i} (118-299行):")
                print(f"  非空值数量: {col_data.count()}")
                
                # 显示前3个非空值
                non_null_values = col_data.dropna().head(3)
                if len(non_null_values) > 0:
                    print(f"  前3个非空值:")
                    for j, val in enumerate(non_null_values):
                        print(f"    行{j+118}: {repr(val)}")
                
                # 如果是数值列，显示统计信息
                if pd.api.types.is_numeric_dtype(col_data):
                    print(f"  最小值: {col_data.min()}")
                    print(f"  最大值: {col_data.max()}")
                    print(f"  平均值: {col_data.mean()}")
        else:
            print(f"数据行数不足299行，实际行数: {len(data)}")
        
        print("\n=== 尝试识别时间列和振幅列 ===")
        # 根据常见的数据模式识别列
        for i, col in enumerate(data.columns):
            col_data = data.iloc[:, i]
            
            # 检查是否是时间数据
            if pd.api.types.is_datetime64_any_dtype(col_data):
                print(f"列{i}可能是时间列: {repr(col)}")
            
            # 检查是否是数值数据（可能是振幅）
            if pd.api.types.is_numeric_dtype(col_data):
                print(f"列{i}可能是数值列（振幅）: {repr(col)}")
                print(f"  数值范围: {col_data.min()} - {col_data.max()}")
        
    except Exception as e:
        print(f"检查数据时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    detailed_data_check()