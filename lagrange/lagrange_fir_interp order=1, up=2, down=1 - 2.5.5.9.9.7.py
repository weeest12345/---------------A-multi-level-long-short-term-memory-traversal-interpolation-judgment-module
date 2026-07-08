import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 1. 拉格朗日基函数计算（只放 Lk 基函数公式）
# -----------------------------------------------------------------------------
def _lagrange_basis(k, mu, nodes):
    L = 1.0
    for j in nodes:
        if j == k:
            continue
        L *= (mu - j) / (k - j)
    return L

# -----------------------------------------------------------------------------
# 2. 生成FIR插值核（只放计算 Lk(n+m/l)）
# -----------------------------------------------------------------------------
def lagrange_interp_fir_coeffs(up, order, n, nodes, multiplicative_factor):
    l = up
    m_list = list(range(0, l + 1))
    coeffs = []
    
    for m in m_list:
        mu = n + m / l * multiplicative_factor
        L_vals = [_lagrange_basis(k, mu, nodes) for k in nodes]
        coeffs.append((mu, L_vals))
    

    
    # --- 【新增】在这里打印查看 ---
    print(f"\n🔍 coeffs 生成完毕 (共 {len(coeffs)} 组):")
    for i, (mu_val, L_list) in enumerate(coeffs):
        # 格式化输出：保留4位小数，防止刷屏
        L_str = "[" + ", ".join(f"{x:.4f}" for x in L_list) + "]"
        print(f"第 {i} 组 -> mu: {mu_val:.4f}, L_vals: {L_str}")
    print("-" * 30)




    return coeffs

# -----------------------------------------------------------------------------
# 3. 拉格朗日测试校验函数（封装 44-51 行校验代码）
# -----------------------------------------------------------------------------
def _basis_lagrange_test(up, order, length):
    if up * order + 1 != length:
        print(f"错误：所给原数据数据量不匹配，请满足 up*order+1 = length")
        print(f"当前：up×order+1 = {up}×{order}+1 = {up*order+1}，length = {length}")
        return False
    print(f"校验成功：{up}×{order}+1 = {up*order+1} = {length}")
    l = up
    m_list = list(range(0, l + 1))
    print(f"自动生成 m_list = {m_list}\n")
    return True

# -----------------------------------------------------------------------------
# 4. 拉格朗日插值（53-54 插值核 + 55-63 卷积求和）
# -----------------------------------------------------------------------------
def _lagrange_upfirdn(up, order, n, nodes, xk, multiplicative_factor):
    coeffs = lagrange_interp_fir_coeffs(up, order, n, nodes, multiplicative_factor)
    new_points = []
    l = up
    
    for mu, L_vals in coeffs:
        # 计算插值结果 (保持 numpy 类型)
        x_mu = sum(Lk * xk_i for Lk, xk_i in zip(L_vals, xk))
        
        # 1. 替换 round((mu - n) * l)
        # 使用 np.rint 进行四舍五入到最近的整数（返回的是 float，需转 int 用于索引/比较）
        m = int(np.rint((mu - n) * l/multiplicative_factor))
        
        if m not in [0, l/multiplicative_factor]:
            # 2. 替换 round(mu, 4) 和 round(x_mu, 6)
            # 使用 np.around(数值, 小数位数)
            # 这会保持数据的 numpy 类型，不会报错
            new_points.append((np.around(mu, 4), np.around(x_mu, 6)))
            
    return new_points

# -----------------------------------------------------------------------------
# 5. 拉格朗日插值其他数学运算（39-43 自动计算 + 64-68 合并排序）
# -----------------------------------------------------------------------------
def _lagrange_other_math(nodes, xk, new_points):
    #nodes为浮点数了，len会报错，需要转换为整数
    length = len(nodes)
    original = list(zip(nodes, xk))
    all_points = original + new_points
    all_points_sorted = sorted(all_points, key=lambda p: p[0])
    return length, all_points_sorted

# -----------------------------------------------------------------------------
# 数据信号延拓函数（原106-139行）
# -----------------------------------------------------------------------------
#def _pad_signal(signal, n_samples, n, i, j):
    nodes = []
    xk = []
    #先取有的，做对称得到t算法复杂度很小，
    # 然后根据这个做mask排列，
    # 用range保证数据大小
    #range小数时效，mask不能用
    #for K in range(i, j + 1):（构造列表）
    
    mask = (signal[:, 0] > i-1) & (signal[:, 0] < j+1)
    valid_indices = np.where(mask)[0]
    for nv in range(len(valid_indices)):
        if 0 <= nv < n_samples:
            t = signal[nv, 0]
            val = signal[nv, 1]
        else:
            t = nv + 1
            mirror_nv = 2 * (n-1) - (t-1)
            #现t为输出量，需要减1
            mirror_nv = np.clip(mirror_nv, 0, n_samples - 1)
            val = signal[mirror_nv, 1]
        nodes.append(t)
        xk.append(val)
    return nodes, xk

def _pad_signal(signal, n_samples, n, i, j):
        # ---------------------------------------------------------
    # 1.1 提取时间列和振动列
    time_col = signal[:, 0]
    vibration_col = signal[:, 1] # 【新增】提取振动列
    
    # 1.2 筛选范围 (i, j+1)
    mask = (time_col > i) & (time_col <= (j + 1))
    selected_rows = signal[mask]
    
    # 1.3 建立映射：{整数序号: [时间值, 振动值]}
    # 这样每个序号不仅对应时间，还直接锁定了该时间的振动值
    t_mapping_1 = {idx: [row[0], row[1]] for idx, row in enumerate(selected_rows)}
    print("t_mapping_1 完整内容:", t_mapping_1)
    # ---------------------------------------------------------
    # 2. 镜像延拓与去重 -> 生成 (i, j + 1)2
    # ---------------------------------------------------------
    # 注意：延拓是基于“时间值”进行的
    extended_t_values = set([val[0] for val in t_mapping_1.values()]) # 提取所有原始时间
    
    for original_idx, val_list in t_mapping_1.items():
        t_val = val_list[0]
        # 计算镜像时间位置
        mirror_pos = 2 * n - t_val
        extended_t_values.add(mirror_pos)
    
    # 重新排序并分配新的整数序号 -> (i, j + 1)2
    sorted_t_values = sorted(list(extended_t_values))
    # 这里的 mapping_2 只需要存时间，因为振动值我们稍后通过序号去 mapping_1 找（或者设为None稍后填）
    # 但为了逻辑统一，我们构建最终的查找表
    
    t_mapping_2 = {new_idx: t_val for new_idx, t_val in enumerate(sorted_t_values)}
    

    # ---------------------------------------------------------
    # 3. 遍历计算与取值
    # ---------------------------------------------------------
    nodes = []
    xk = []

    
    # 遍历 (i, j + 1)2 的整数序号
    # t_mapping_2 的结构是 {整数序号: t值}
    for seq_idx in range(len(t_mapping_2)):
        # 获取当前序号对应的 t 值 (这是时间值)
        t_val = t_mapping_2[seq_idx]

        # 2. 判断 t 值是否在有效索引范围内 [0, n_samples)
        if 0 <= t_val-1 < n_samples:
            # --- 情况 A: 在范围内，直接输出 ---
            # 此时 t_val 本身就是合法的索引
            t_out = t_val
            #val = signal[int(t_val), 1] # 确保索引是整数
            val =find_vibration_by_time(t_mapping_1, t_out)

        else:
            t_out = t_val
            mirror_t_val = 2 * n - t_out
            #现t为输出量，需要减1
            #mirror_t_val = np.clip(mirror_t_val, 0, n_samples - 1)
            #val = signal[mirror_t_val, 1]
            val =find_vibration_by_time(t_mapping_1, mirror_t_val)
            
        nodes.append(t_out)
        xk.append(val)
        print("Nodes (时间):", nodes)
        print("XK   (振动):", xk)
    return nodes, xk

def find_vibration_by_time(mapping, target_time, tolerance=1e-9):
    """
    根据目标时间，在映射字典中查找对应的振动值。
    
    参数:
        mapping: t_mapping_1 字典
        target_time: 要查找的时间值 t
        tolerance: 浮点数比较的容差
    
    返回:
        找到的振动值，如果未找到则返回 None
    """
    # 提取所有时间值，组成一个新的列表

    for idx, time_vibration_pair in mapping.items():
        time_val = time_vibration_pair[0]
        vibration_val = time_vibration_pair[1]
        
        # 使用容差比较，避免浮点数精度问题
        if abs(time_val - target_time) < tolerance:
            return vibration_val
            
    return None
# -----------------------------------------------------------------------------
# 数据引用函数（原75-95行）
# -----------------------------------------------------------------------------
def _data_addition(excel_path, start_row, end_row):
    # 从Excel文件读取数据
    df = pd.read_excel(excel_path, header=None)

    # 提取第四列（振动幅值）、第六列（时间）
    vibration_data = df.iloc[start_row:end_row+1, 3].values
    time_data = df.iloc[start_row:end_row+1, 5].values


    # ===================== 【唯一修改点】64位双精度浮点 + 单位明确 =====================
    # 横轴 time_data：单位 s（秒）
    # 纵轴 vibration_data：单位 Hz（赫兹）
    # 强制转为 64 位双精度浮点
    signal = np.column_stack((
        np.asarray(time_data, dtype=np.float64),    # 时间：s，float64
        np.asarray(vibration_data, dtype=np.float64) # 振动：Hz，float64
    ))

    n_samples = signal.shape[0]
    dim = signal.shape[1]

    return signal, n_samples, dim

# -----------------------------------------------------------------------------
# 数据其他的数学运算（原96-105行）
# -----------------------------------------------------------------------------
def _data_other_math(up, order, n, multiplicative_factor):
    # 定义倍数系数 Multiplicative factor
    
    # 在计算中乘以倍数系数
    length1 = up * order  + 1
    
    half_len1 = (length1 - 1) // 2 * multiplicative_factor
    i = (n - half_len1) - 1
    j = (n + half_len1) - 1
    return length1, half_len1, i, j

# -----------------------------------------------------------------------------
# 主函数 main
# -----------------------------------------------------------------------------
def main():
    # ===================== 可修改参数 =====================
    up     = 2
    order  = 2
    n      = 1.0
    multiplicative_factor = 0.5  # 【新增】将倍数系数在这里定义
    excel_path = 'D:/PELT/51 for github user complete/多级长短期记忆遍历插值判断模块A multi-level long-short-term memory traversal interpolation judgment module/test date/f-79.xlsx'
    start_row = 117
    end_row = 298

    # ===================== 胶水代码 =====================
    # 1. 读取数据
    signal, n_samples, dim = _data_addition(excel_path, start_row, end_row)

    # 2. 计算窗口参数
    length_win, half_len, i, j = _data_other_math(up, order, n, multiplicative_factor)

    # 3. 边界延拓
    nodes, xk = _pad_signal(signal, n_samples, n, i, j)

    # 4. 校验与插值
    length, _ = _lagrange_other_math(nodes, xk, [])
    if not _basis_lagrange_test(up, order, length):
        return

    # 5. 插值计算
    new_points = _lagrange_upfirdn(up, order, n, nodes, xk, multiplicative_factor)
    _, all_points_sorted = _lagrange_other_math(nodes, xk, new_points)

    # ===================== 输出 =====================
    print("最终完整节点对组（时间，振动幅值）：")
    for p in all_points_sorted:
        print(f"({p[0]}, {p[1]})")

if __name__ == "__main__":
    main()




