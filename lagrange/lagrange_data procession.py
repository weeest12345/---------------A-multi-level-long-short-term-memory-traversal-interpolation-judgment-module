import pandas as pd
import numpy as np

# 从Excel文件读取数据
excel_path = 'd:/PELT/51/date/f-7.xlsx'
df = pd.read_excel(excel_path, header=None)

# 提取118-299行的数据（注意pandas索引从0开始）
start_row = 117  # 118行
end_row = 298    # 299行

# 提取第四列（振动幅值）、第六列（时间）
vibration_data = df.iloc[start_row:end_row+1, 3].values
time_data = df.iloc[start_row:end_row+1, 5].values

# ✅ 改为：2维信号（振动 + 时间）
signal = np.column_stack((time_data, vibration_data))

# ✅ 这两行完全不用改
n_samples = signal.shape[0]  # 信号长度
dim = signal.shape[1]        # 维度 = 2（正确）



#i j n在（i，j）当中
#当要滑动选取时，i和n同时进行移动则可，n和长度关系分离，后续可进行更多操作，但可能发生龙哥效应
#i与n的关系，存储点为n=h，之后设立在不可使用条件下调用
#当n-（length-1）/2，j为n+（length-1）/2时候，需要在后面加当想要任意取i时，设定h和k使得k=i+k，设立在不可使用条件下