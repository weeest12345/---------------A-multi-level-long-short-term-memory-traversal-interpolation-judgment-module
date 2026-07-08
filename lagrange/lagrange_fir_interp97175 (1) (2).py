import numpy as np
import pandas as pd
class SignalWithHistory:
    #sw = SignalWithHistory(original_data)
    def __init__(self, initial_data: np.ndarray):
        self.signal = initial_data.copy()      # 当前显示的完整信号（混合状态）
        self.original_nodes = initial_data.copy() # 永久保存的原始数据（只读备份）
        self.history = []  # 历史记录栈：记录每一次“插入操作”的元数据


    #new_points_array
    def insert_new_points_array(self, new_points_array: np.ndarray, step_name: str = "unknown_step"):
        if new_points_array.size == 0:
            return
        
        # 1. 记录本次操作（审计日志）
        self.history.append({
            "step": step_name,
            "points": new_points_array.copy()
        })
        
        # 2. 合并数据
        combined = np.vstack([self.signal, new_points]) # 垂直堆叠：把新旧数据拼在一起
        
        # 3. 排序（按时间轴）
        sorted_idx = np.argsort(combined[:, 0])         # 获取第0列（时间）的排序索引
        combined_sorted = combined[sorted_idx]          # 重排数组
        
        # 4. 去重（保留最新的）
        if len(combined_sorted) > 1:
            # np.diff 计算相邻元素的差值
            # != 0 找出时间戳发生变化的位置（即非重复项）
            mask = np.concatenate([np.diff(combined_sorted[:, 0]) != 0, [True]])
            self.signal = combined_sorted[mask]
        else:
            self.signal = combined_sorted




    def get_original_nodes(self):
        return self.original_nodes.copy()
    
    def get_all_inserted_nodes(self):
        # 从历史记录中把所有插入过的点重新提取出来
        all_points = np.vstack([entry["points"] for entry in self.history]) if self.history else np.empty((0, 2))
        return all_points
    
    def get_full_signal(self):
        return self.signal.copy()
    
    def get_insert_history(self):
        return self.history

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
#97157加 
def _pad_signal(current_signal_data, last_time, n, i, j):
        # ---------------------------------------------------------
    # 1.1 提取时间列和振动列
    #97157加 
    time_col = current_signal_data[:, 0]
    vibration_col = current_signal_data[:, 1] # 【新增】提取振动列
    
    # 1.2 筛选范围 (i, j+1)
    mask = (time_col > i) & (time_col <= (j + 1))
    selected_rows = current_signal_data[mask]
    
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
        #97157加 
        #[0, n_samples)=[0, last_time-1)=[1, last_time)
        if 0 <= t_val-1 < last_time-1:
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
    #97157加
    original_data = np.column_stack((
        np.asarray(time_data, dtype=np.float64),    # 时间：s，float64
        np.asarray(vibration_data, dtype=np.float64) # 振动：Hz，float64
    ))

    n_samples_original = original_data.shape[0]
    dim = original_data.shape[1]

    return original_data, n_samples_original, dim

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
# 判断1：长度判断操作1
# -----------------------------------------------------------------------------
#def relu_judgement1(n, ta, tq):
    if ta == 0:
        return True
    threshold = ta + tq / 2
    return (n + 1) > threshold
#def relu_judgement1(n, ta, tq):
    """
    逻辑说明：
    1. 若 ta 无值（为0或None），初始化为 0，且直接执行赋值 ta = n，返回 False（因为不需要判断，直接赋值）。
    2. 计算阈值 threshold = ta + tq / 2。
    3. 若 n + 1 > threshold：
       - 判断为否（False）。
       - 执行赋值：ta = n。
    4. 若 n + 1 <= threshold：
       - 判断为真（True）。
       - ta 保持不变。
    """
        # --- 强制设定 tq ---
    tq = 3.0 
    # 1. 初始化与无值处理
    # 如果 ta 是 None 或者 0，视为无值
    if ta is None or ta == 0:
        ta = 0
        # 题目要求："当ta为0时候不需要判断直接将n赋值给ta"
        ta = n 
        # 此时完成了赋值，且没有进行“大于阈值”的判断，逻辑上属于“否”的分支（即触发了赋值）
        return  True 

    # 2. 计算阈值
    threshold = ta + tq / 2

    # 3. 判断 n+1 是否大于阈值
    if (n + 1) > threshold:
        # 判断为否 -> 将 n 赋值给 ta
        ta = n
        return False
    else:
        # 判断为真 (n+1 小于或等于阈值)
        return True
def relu_judgement1(n, ta, tq):
    """
    带状态保持的 ReLU 判断函数
    
    逻辑：
    1. 若 ta 为 0，初始化 ta = n，返回 False (否)。
    2. 计算阈值 threshold = ta + tq / 2。
    3. 若 n + 1 > threshold：判断为否 (False)，更新 ta = n。
    4. 若 n + 1 <= threshold：判断为真 (True)，ta 不变。
    
    参数:
        n: 当前索引 (int)
        ta: 状态变量 (list)，例如 [0.0]，用于保持状态
        tq: 固定参数 (float)，虽然传入但函数内会强制设为 3.0
    """
    
    # 97175修改：--- 强制设定 tq ---
    #tq = 3.0 
    
    # 97175修改：--- 1. ta初始化与无值处理 ---
    # 检查 ta[0] 是否为 0.0
    if ta[0] == 0.0:
        # "当ta为0时候不需要判断直接将n赋值给ta"
        #进入差值遍历2去赋值        
        ta[0] = float(n) 
        return False # 返回“否”

    # --- 2. 计算阈值 ---
    # ta[0] 和 tq 都是 float (双精度)
    threshold = ta[0] + tq / 2.0

    # --- 3. 判断逻辑 ---
    # 判断 n+1 是否大于阈值
    if (n + 1) >= threshold:
        # 判断为否 -> 将 n 赋值给 ta
        #97175修改    
        #ta[0] = float(n)
        return False
    else:
        # 判断为真 (n+1 小于或等于阈值)
        return True
    #由于小数数值与层定义，定义n+1-(n2+tq/2)为断层补偿1fault compensation1（断层补偿证明=ta-n）
    #赋值ta后tanew=ta-（n+1-k2）




#97175改，系数调用
#memory用于traversal1_interposition1，赋值ta；保存n、跳过后续
def relu_judgementmemory1(current_n, ta, tq, k2,mininum_interval):
    if current_n-k2 >= tq/2-mininum_interval:
        return True
        #控制时间
    else:
        return False

#97175改，系数调用
def relu_judgementmemory2(current_n, ta, tq ,n2,determine_difference):            
    if current_n-(n2+tq/2) >= determine_difference:
        return True
        #确定是否赋值n2
    else:
        return False



#97175改，系数调用
#recall用于traversal2_interposition2
def relu_judgementrecall1(current_n, ta, tq, n2,determine_difference):
    if current_n-(n2+tq/2) >= determine_difference:
        return True
        #确定是否赋值n2
    else:
        return False

#97175改，系数调用
def relu_judgementrecall2(current_n, ta, tq, k2,determine_difference):
    if current_n-k2 <= determine_difference:
        return True
        #控制时间
    else:
        return False







# -----------------------------------------------------------------------------
# 【已按要求修改】relu_judgement2：检查区间+延拓+判断长度=2*tq+1
# -----------------------------------------------------------------------------
#97157加
#97157改  
def relu_judgement2(w, current_signal_data, tq, n):
    #n_samples = len(signal)
    #97157加
    #n_samples = len(signal_obj.get_original_nodes())
    
    left = w - tq / 2
    right = w + tq / 2
    # 自动计算延拓索引
    #97157加
    i_new = left - 1
    j_new = right - 1
    # 执行边界延拓

    #97157加 
    nodes, _ = _pad_signal(current_signal_data, last_time, n, i_new, j_new)
    # 核心判断：长度必须等于 2*tq + 1
    if len(nodes) == 2 * tq + 1:
        return True
    else:
        return False

# -----------------------------------------------------------------------------
# 判断25：w > n + tq/2 或超过信号最大时间
# -----------------------------------------------------------------------------
#97157加 
def relu_judgement25(w, n, current_signal_data, tq):
    max_t = current_signal_data[:, 0].max()
    return w > (n + tq/2) or w > max_t

# -----------------------------------------------------------------------------
# 【已修改】插值2：嵌套循环，参数k，全局k1修正
# -----------------------------------------------------------------------------
#97157加
def traversal2_interposition2(signal_obj,current_n, tq,ta, current_k,determine_difference,mininum_interval):
    # 参数 k1 → k
    #更改拉格朗日信号插值程序解释函数，依然适用
    up = 2
    order = 3
    multiplicative_factor = 0.5  # 【新增】将倍数系数在这里定义

    #97175修改
    #mininum_interval_traversal2_interposition2=multiplicative_factor/up    
    #定义n_current-k2为断层补偿2fault compensation2
    #判断如果n_current-k2小于mininum_interval_traversal2_interposition2则无效
    #判断如果n_current-k2大于mininum_interval_traversal2_interposition2，则判断是否为整数（由于知道0.5为最小间隔,
    # def traversal2_interposition2(signal_obj, n, tq, k):
    #     while k <= end_w:）：
    # 是整数则：则n_current-(n_current-k2)
    # 不是整数则：则n_current-(n_current-k2-（mininum_interval_traversal2_interposition2）)
    #设立k2保存k值
    #设立n2保存n值,n1要=n2，n要=n2

    #97157加
    #n_samples = len(signal)
    #n_samples = len(signal_obj.get_original_nodes())
    #97157加
    #n_samples = len(signal_obj.get_original_nodes())
    # 获取最后一个点（返回一个包含 [时间, 振动值] 的数组）
    #97157加
    last_point = signal_obj.get_original_nodes()[-1]
    #print("最后一个点的数据：", last_point)
    # 如果你想单独获取最后一个点的时间和振动值：
    last_time = last_point[0]
    #last_vibration = last_point[1]
    
    # ===================== 核心修改 =====================
    # 1. 初始化 k1 为 双精度浮点 中间寄存变量（仅暂存）
    # 修改点：这里初始化为 None，或者直接使用传入的值

    #97175改，设立寄存值：current_n
    #current_n=n


    #97175改，赋值初始化：第一个点赋值
    try:
        k1
        n1
        math_n
        current_k

    except NameError:
        k1 = 0.0
        n1 = 0.0
        math_n=current_n     # 修改点：初始化 math_n
        current_k = math_n

    # 2. 智能设置起始点：k1 有值用 k1，无值用【当前传入的 n】（来自 traversal1）
    if k1 != 0.0:         # 修改点：判断是否不等于 0.0
        start_w = k1
        math_n = n1
        k1 = 0.0
        #n1不置零
    #else:                 # 修改点：新增 else 分支
        #math_n = current_n     # 修改点：初始化 math_n
        #start_w = math_n       # 修改点：更有逻辑一点，使用传入的 n所赋值的math_n

    # 循环变量从 start_w 启动
    #current_k = start_w

    #97175改，标准条件
    start_w = math_n
    # ===================== 原有逻辑不变 =====================
    end_w = math_n + tq / 2 # n_center → n
    #97157发现没用
    #mask = (signal[:, 0] >= start_w) & (signal[:, 0] <= end_w)
    #w_list = signal[mask, 0]

    #97157加
    #current_signal_data = signal_obj.get_full_signal()
    loop_count2 = 0  # 1. 初始化计数器

    while current_k <= end_w:
        #97175改，设立寄存值：设立n2，k2接口
        k2=current_k
        n2=math_n









        #97157加
        current_signal_data = signal_obj.get_full_signal()
        #n_samples = len(current_signal_data)

        # 判断25
        #97157加
        if relu_judgement25(current_k, start_w, current_signal_data, tq): # n_center → n
            break

        # 判断2（逆命题）
        #97157加
        if not relu_judgement2(current_k, current_signal_data, tq, n): # n_center → n
            k1 = current_k
            n1 = math_n 
            #返回再次插值一次
            break
        # 原有插值流程
        length_win, half_len, i_win, j_win = _data_other_math(up, order, current_k, multiplicative_factor) # 修改点：这里传入 k
        #97157加 
        #97175加,return nodes, xk=current_k,xcurrent_k,可读性不强
        nodes, xk = _pad_signal(current_signal_data, last_time, current_k, i_win, j_win)
        #97175加,return nodes, xk=current_k,xcurrent_k,可读性不强
        length, _ = _lagrange_other_math(nodes, xk, [])
        #97157双重检测
        if not _basis_lagrange_test(up, order, length):
            current_k += 0.5
            continue
       #97175加,return nodes, xk=current_k,xcurrent_k,可读性不强
        new_points = _lagrange_upfirdn(up, order, current_k, nodes, xk, multiplicative_factor)
        
        #97157加
        # ===================== 核心修改：调用 insert 并带上计数 =====================
        if new_points:  # 确保有生成新点才处理
            # 1. 将列表转换为 NumPy 数组
            new_points_array = np.array(new_points)        
        #if new_points.size > 0: # 确保有新点才插入
            # 2. 设定 step_name，记录是第几次循环产生的
            step_name = f"while2_loop_iter_{loop_count2}_current_k_{current_k:.2f}"
            signal_obj.insert_new_points_array(new_points_array, step_name=step_name)
            loop_count2 += 1  # 3. 计数器自增
 
        #for t_val, v_val in new_points:
        #    idx = np.searchsorted(signal[:, 0], t_val)
        #    signal = np.insert(signal, idx, [t_val, v_val], axis=0)
        
        # 1. 合并
        #combined_signal = np.vstack((signal, new_points_array))

        # 2. 排序
        #sorted_indices = np.argsort(combined_signal[:, 0])
        #sorted_signal = combined_signal[sorted_indices]

        # 3. 去重（修正版：保留最后一行，即新数据）
        # 注意这里：我们在尾部补 True，意味着保留每一组的最后一个
        #mask = np.concatenate((np.diff(sorted_signal[:, 0]) != 0, [True]))
        # 4. 提取
        #signal = sorted_signal[mask]
                # ================= 修改开始 =================
        #if new_points:  # 确保有生成新点才处理
            # 1. 将列表转换为 NumPy 数组
            #new_points_array = np.array(new_points)
            
            # 2. 合并原信号和新点
            #combined_signal = np.vstack((signal, new_points_array))
            
            # 3. 排序
            #sorted_indices = np.argsort(combined_signal[:, 0])
            #sorted_signal = combined_signal[sorted_indices]
            
            # 4. 去重 (保留最后一个，即新插入的点)
            # 注意：如果数组只有一个元素，diff会为空，需要特殊处理
            #if len(sorted_signal) > 1:
            #    mask = np.concatenate((np.diff(sorted_signal[:, 0]) != 0, [True]))
            #    signal = sorted_signal[mask]
            #else:
            #    signal = sorted_signal
        # ================= 修改结束 =================
        current_k += 0.5
            #97175改，已经进入循环后，当下current_k，math_n已用
        
        if relu_judgementrecall1(current_n, ta, tq, n2,determine_difference):
            if relu_judgementrecall2(current_n, ta, tq, k2,determine_difference):
                math_n = current_n-(determine_difference if (determine_difference%1)!=mininum_interval else determine_difference-mininum_interval)
                #97175改，def relu_judgementrecall2(current_n, ta, tq, k2,determine_difference):
                    #if current_n-k2 <= determine_difference:
                    #math_n = current_n-(determine_difference if (determine_difference%1)!=mininum_interval else determine_difference-mininum_interval)
                current_k = math_n
    # ===================== 最终返回 k 给上层 traversal1 嵌套传递 =====================
    return signal_obj, k1, n1

# -----------------------------------------------------------------------------
# 【已修改】插值1：遍历所有n，传递参数k
# -----------------------------------------------------------------------------
#97157改
#def traversal1_interposition1(signal_obj, tq, ta):
    up = 2
    order = 1
    #97157改
    #n_samples_total = signal.shape[0]
    k = 0 # 初始化k

    #97157加
    last_point = signal_obj.get_original_nodes()[-1]
    #print("最后一个点的数据：", last_point)
    # 如果你想单独获取最后一个点的时间和振动值：
    last_time = last_point[0]


    #last_vibration = last_point[1]
    for n_idx in range(n_samples_total):
        multiplicative_factor = 1.0  # 【新增】将倍数系数在这里定义
        n = signal[n_idx, 0]
        print(f"\n===== 插值1 | 当前 n = {n} =====")
        current_signal = signal.copy()
        #97157改——重新定义n_sample，更新导致数据少取毫无意义 
        #last_time = current_signal.shape[0]
        length_win, half_len, i_win, j_win = _data_other_math(up, order, n, multiplicative_factor)
        # 修改点：确保传入 _pad_signal 的索引是整数

        #97157加 
        nodes, xk = _pad_signal(current_signal, last_time, n, i_win, j_win)
        length, _ = _lagrange_other_math(nodes, xk, [])
        if not _basis_lagrange_test(up, order, length):
            continue
        new_points = _lagrange_upfirdn(up, order, n, nodes, xk, multiplicative_factor)
        




        #for t_val, v_val in new_points:
        #    insert_pos = np.searchsorted(signal[:, 0], t_val)
        #    signal = np.insert(signal, insert_pos, [t_val, v_val], axis=0)
        
                # ================= 修改开始 =================
        if new_points:  # 确保有生成新点才处理
            # 1. 将列表转换为 NumPy 数组
            new_points_array = np.array(new_points)
            
            # 2. 合并原信号和新点
            combined_signal = np.vstack((signal, new_points_array))
            
            # 3. 排序
            sorted_indices = np.argsort(combined_signal[:, 0])
            sorted_signal = combined_signal[sorted_indices]
            
            # 4. 去重 (保留最后一个，即新插入的点)
            # 注意：如果数组只有一个元素，diff会为空，需要特殊处理
            if len(sorted_signal) > 1:
                mask = np.concatenate((np.diff(sorted_signal[:, 0]) != 0, [True]))
                signal = sorted_signal[mask]
            else:
                signal = sorted_signal
        # ================= 修改结束 =================





        # 判断1
        if not relu_judgement1(n, ta, tq):
            continue
        else:
            ta = n
        # ===================== 第146行：已修改 传入k =====================
        signal, k = traversal2_interposition2(signal, n, tq, k)
    return signal

def traversal1_interposition1(signal_obj, tq, ta,determine_difference,mininum_interval):
    up = 2
    order = 1
    #97157改
    #n_samples_total = signal.shape[0]
    #current_k = 0 # 初始化k

    #97157加
    last_point = signal_obj.get_original_nodes()[-1]
    #print("最后一个点的数据：", last_point)
    # 如果你想单独获取最后一个点的时间和振动值：
    last_time = last_point[0]
    #last_vibration = last_point[1]

    #97159
    # 1. 获取当前 full_signal
    full_signal = signal_obj.get_full_signal()

    #97159
    # 2. 定位第一个原始节点（时间戳为整数的点）
    first_orig_idx = None
    for i, point in enumerate(full_signal):
        if point[0] == int(point[0]):  # 判断是否为整数
            first_orig_idx = i
            break
    
    if first_orig_idx is None:
        print("错误：未找到原始节点")
        return signal_obj, 0

    #测试代码
    # print(f"第一个原始节点索引: {first_orig_idx}, 时间戳: {full_signal[first_orig_idx][0]}")

    loop_count1 = 0  # 1. 初始化计数器

    #97159
    idx = first_orig_idx
    while idx < len(full_signal):   
    #for n_idx in range(n_samples_total):
        multiplicative_factor = 1.0  # 【新增】将倍数系数在这里定义
        
        #97175改，
        point = full_signal[idx]
        current_n=point[0]



        #97175修改
        #mininum_interval_traversal1_interposition1=multiplicative_factor/up
        # 判断1
        #97175修改，n是否在signal中定义        
        if not relu_judgement1(current_n, ta, tq):
        #    ta = n
        # ===================== 第146行：已修改 传入k =====================
            signal_obj, k2, n2 = traversal2_interposition2(signal_obj, current_n, tq,ta, determine_difference,mininum_interval)
            #signal_obj, k, k2, n2 = traversal2_interposition2(signal_obj, current_n, tq, current_k, determine_difference,mininum_interval)
            #97175改，ta赋值

        #else:
        #if not relu_judgement1(current_n, ta, tq):
            #97175改，跳过 traversal1_interposition1，保留n接口
        if relu_judgementmemory1(current_n, ta, tq, k2,mininum_interval):
            #idx += 1实效
            #restart_value = current_n
            #has_restart = True
            continue
        
        if relu_judgementmemory2(current_n, ta, tq ,n2,determine_difference):
            ta=current_n-(determine_difference if (determine_difference%1)!=mininum_interval else determine_difference-mininum_interval)
            











        #无需将以下代码调整到if relu_judgementmemory1(current_n, ta, tq, k2,mininum_interval):下    
        # 判断当前点是否为原始节点（整数时间戳）
        if point[0] == int(point[0]):         
            #n = signal[n_idx, 0]
            #print(f"\n===== 插值1 | 当前 n = {n} =====")
             #current_signal = signal.copy()

            #97157改——重新定义n_sample，更新导致数据少取毫无意义 
             #last_time = current_signal.shape[0]
            length_win, half_len, i_win, j_win = _data_other_math(up, order, current_n, multiplicative_factor)
             # 修改点：确保传入 _pad_signal 的索引是整数
            
            #97157改
            nodes, xk = _pad_signal(current_signal, last_time, current_n, i_win, j_win)
            length, _ = _lagrange_other_math(nodes, xk, [])
            if not _basis_lagrange_test(up, order, length):
                continue
            new_points = _lagrange_upfirdn(up, order, current_n, nodes, xk, multiplicative_factor)
            
            idx += 1  # 步长 +1，继续往后找    
            
            if new_points:  # 确保有生成新点才处理
                # 1. 将列表转换为 NumPy 数组
                new_points_array = np.array(new_points)        
            #if new_points.size > 0: # 确保有新点才插入
                # 2. 设定 step_name，记录是第几次循环产生的
                step_name = f"while1_loop_iter_{loop_count1}_current_n_{current_n:.2f}"
                signal_obj.insert_new_points_array(new_points_array, step_name=step_name)
                loop_count1 += 1  # 3. 计数器自增    
            #for t_val, v_val in new_points:
            #    insert_pos = np.searchsorted(signal[:, 0], t_val)
            #    signal = np.insert(signal, insert_pos, [t_val, v_val], axis=0)
            
                    # ================= 修改开始 =================
            #if new_points:  # 确保有生成新点才处理
                # 1. 将列表转换为 NumPy 数组
                #new_points_array = np.array(new_points)
                
                # 2. 合并原信号和新点
                #combined_signal = np.vstack((signal, new_points_array))
                
                # 3. 排序
                #sorted_indices = np.argsort(combined_signal[:, 0])
                #sorted_signal = combined_signal[sorted_indices]
                
                # 4. 去重 (保留最后一个，即新插入的点)
                # 注意：如果数组只有一个元素，diff会为空，需要特殊处理
                #if len(sorted_signal) > 1:
                #    mask = np.concatenate((np.diff(sorted_signal[:, 0]) != 0, [True]))
                #    signal = sorted_signal[mask]
                #else:
                #    signal = sorted_signal
            # ================= 修改结束 =================

    return signal_obj


# -----------------------------------------------------------------------------
# 主函数 main
# -----------------------------------------------------------------------------
def main():
    tq = 3
    ta = 0
    excel_path = 'D:/PELT/51 for github user complete/多级长短期记忆遍历插值判断模块A multi-level long-short-term memory traversal interpolation judgment module/test date/f-79.xlsx'
    start_row = 117
    end_row = 298
    #97175改，determine_difference数论算法推论（up*order+1=3，5,7,9），用于一切mininum_interval=0.5情况，后续可继续进行推论
    #up = 2
    #order = 1
    #当up*order+1=3（where），tq/2=3/2=0.5；数论算法推论为确定差（what），确定差距离计算为0.5，与up*order+1=7相同
    #determine_difference=0.5    
    
    #up = 2
    #order = 2
    #当up*order+1=5，tq/2=3/2=1.0；数论算法推论为确定差，确定差距离计算为0
    #determine_difference=0.5    
    
    #up = 2
    #order = 3
    #当up*order+1=7，tq/2=3/2=1.5；数论算法推论为确定差，确定差距离计算为0.5
    determine_difference=0.5

    #up = 2
    #order = 4
    #当up*order+1=8，tq/2=4/2=1.5；数论算法推论为确定差，确定差距离计算为1
    #determine_difference=1

    #97175改，mininum_interval恒为0.5（由于traversal_interposition（where）设立分级n（what），且倍数系数随n定义（what））
    #设立最小间隔为0.5
    mininum_interval=0.5

    #97157加
    original_data, n_samples_original, dim = _data_addition(excel_path, start_row, end_row)
    #97157加,signal类初始化
    my_signal_manager = SignalWithHistory(original_data)
    #97175加，修改主程序逻辑
    signal_final = traversal1_interposition1(signal_obj, tq, ta,determine_difference,mininum_interval)
    
    print("\n===== 最终插值完成信号 =====")
    for t, val in signal_final:
        print(f"({t:.4f}, {val:.6f})")

if __name__ == "__main__":
    main()