# -*- coding: utf-8 -*-
"""
检查f-7.xlsx数据文件结构
"""

import pandas as pd
import numpy as np

def check_data_structure():
    """检查数据文件结构"""
    try:
        # 读取Excel文件
        file_path = 'd:\\PELT\\scipy\\date\\f-7.xlsx'
        data = pd.read_excel(file_path)
        
        print("=== 数据文件结构检查 ===")
        print(f"文件路径: {file_path}")
        print(f"数据形状: {data.shape}")
        print(f"行数: {data.shape[0]}, 列数: {data.shape[1]}")
        
        print("\n=== 列名信息 ===")
        for i, col in enumerate(data.columns):
            print(f"列{i}: {repr(col)} (类型: {type(col)})")
        
        print("\n=== 数据类型 ===")
        print(data.dtypes)
        
        print("\n=== 前10行数据 ===")
        print(data.head(10))
        
        print("\n=== 数据统计信息 ===")
        print(data.describe())
        
        print("\n=== 检查118-299行数据 ===")
        if len(data) >= 299:
            subset = data.iloc[117:299]  # 118-299行（0索引为117-298）
            print(f"118-299行数据形状: {subset.shape}")
            print("前5行:")
            print(subset.head())
            print("后5行:")
            print(subset.tail())
        else:
            print(f"数据行数不足299行，实际行数: {len(data)}")
            
        print("\n=== 检查空值 ===")
        print(f"空值数量: {data.isnull().sum().sum()}")
        print("各列空值统计:")
        print(data.isnull().sum())
        
    except Exception as e:
        print(f"读取文件时出错: {e}")

if __name__ == "__main__":
    check_data_structure()