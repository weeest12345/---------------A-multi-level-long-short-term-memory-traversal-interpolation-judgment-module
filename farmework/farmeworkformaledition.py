#farmework只是一个基本构架，其运用需要初始化类SignalWithHistory
#1. 用参数来命名类输出参数，里面的self「（也就是用定义实体类）」
#import numpy as np
#original_data = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])# 假设这是你的原始信号数据
#my_signal_manager = SignalWithHistory(original_data)
# 「作用为输出参数，这个定义的为输出的参数（# 实例化类，给它起个名字，比如叫 my_signal_manager (这就是 signal_obj)）」

#2.final_obj, final_k = traversal2_interposition2(signal_obj=my_signal_manager, n=0, tq=5, k=0, multiplicative_factor=0.5)
#traversal2_interposition2有用到定义实体类，如signal_obj=my_signal_manager；

#3.用到了实体类语句，利用实体类语句输出
    # 如n_samples = len(signal_obj.get_original_nodes())
    #print(f"原始节点数量: {n_samples}")
    
    # 2. 获取当前最新的完整信号（包含所有插值后的点）
    #current_full_signal = signal_obj.get_full_signal()
    #print(f"当前信号总长度: {len(current_full_signal)}")

#4.实际signal_obj逻辑改如何在traversal2_interposition2中反映
#farmeworks里面内容需要清楚！！！！！
    #1.类定义了什么，无中生有是错误的
    #2.traversal2_interposition2逻辑编排




#注意：要对所有含有self的函数，都要进行替换和初始化
    #主序列循环逻辑搞清楚，利用self来实现逻辑首尾
#formaledition改——5.15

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