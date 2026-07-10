多级长短期记忆遍历插值判断模块，包含常规边界判断条件，长短期判断、具有判断记忆的子判断条件

用法
计算理论内容：
作用：
计算理论数学推导：

A multi-level long-short-term memory traversal interpolation judgment module, including conventional boundary judgment conditions, long-short-term judgment, and sub-judgment conditions with judgment memory. 
Usage
Content of Computational Theory:
Function:
Mathematical derivation of computational theory:

核心文件：
lagrange_fir_interp97175 (1) (2).py
lagrange/lagrange_fir_interp order=1, up=2, down=1 - 2.5.5.9.9.7.py

外侧为最初实现，lagrange内部文件夹为细化实现，核心文件为上述lagrange_fir_interp97175 (1) (2).py
lagrange/lagrange_fir_interp order=1, up=2, down=1 - 2.5.5.9.9.7.py

代码实现理论推导：请关注：多级长短期记忆遍历插值判断模块理论推导.pdf文件

其他实现：
# 信号处理系统

基于scipy库的信号处理工具，支持数据加载、交互式选点、信号处理和可视化分析。

## 功能特性

### 核心功能
- ✅ 数据文件自动加载（支持Excel格式）
- ✅ 交互式动态选点（自动、手动、基于峰值）
- ✅ 拉格朗日多项式拟合
- ✅ 峰值检测与定位
- ✅ FFT频谱分析
- ✅ 多种滤波处理（巴特沃斯、中值滤波）

### 用户界面
- ✅ 命令行交互模式
- ✅ 图形化可视化界面
- ✅ 实时处理结果显示
- ✅ 多子图对比分析

## 文件说明

### 主要程序文件
- `main_signal_processor.py` - 主程序，整合所有功能
- `visualization_interface.py` - 可视化图形界面
- `interactive_point_selection.py` - 交互式选点程序
- `real_data_processing.py` - 实际数据处理程序
- `simple_data_test.py` - 简化测试程序

### 辅助文件
- `check_data_structure.py` - 数据文件结构检查
- `detailed_data_check.py` - 详细数据检查

## 快速开始

### 1. 安装依赖
```bash
pip install numpy pandas scipy matplotlib
```

### 2. 运行程序

#### 命令行模式（默认）
```bash
python main_signal_processor.py
```

#### 可视化界面
```bash
python main_signal_processor.py gui
# 或直接运行
python visualization_interface.py
```

#### 交互式选点模式
```bash
python main_signal_processor.py interactive
# 或直接运行
python interactive_point_selection.py
```

## 数据文件说明

系统默认使用 `d:\PELT\scipy\date\f-7.xlsx` 文件，包含：
- 时间数据：F列（第5列）
- 振幅数据：D列（第3列）
- 处理范围：118-299行数据

## 使用指南

### 可视化界面操作
1. **加载数据**：点击"加载默认数据"或"加载自定义文件"
2. **选择选点方式**：自动、手动或基于峰值
3. **设置处理选项**：勾选需要的处理功能
4. **开始处理**：点击"开始处理"按钮
5. **查看结果**：在右侧图形区域查看处理结果

### 交互式选点模式
1. **数据预览**：选择选项1查看数据概览
2. **自动选点**：选项2，系统自动选择最佳数据段
3. **手动选点**：选项3，指定起始点和点数
4. **峰值选点**：选项4，基于信号峰值选择数据

### 命令行模式
直接运行程序将自动执行完整处理流程，包括：
- 数据加载与验证
- 自动选点处理
- 信号处理分析
- 结果汇总显示

## 技术架构

### 核心库
- **NumPy**: 数值计算和数组操作
- **Pandas**: 数据文件读取和处理
- **SciPy**: 信号处理和科学计算
- **Matplotlib**: 数据可视化和图形界面
- **Tkinter**: 图形用户界面框架

### 信号处理算法
1. **拉格朗日拟合**: 多项式插值拟合
2. **峰值检测**: 基于局部最大值的峰值识别
3. **FFT变换**: 快速傅里叶变换频谱分析
4. **滤波器**: 巴特沃斯带通滤波、中值滤波

## 处理流程

1. **数据加载** → 读取Excel文件，提取时间/振幅数据
2. **数据清理** → 去除NaN值，验证数据有效性
3. **选点处理** → 自动/手动选择处理数据段
4. **信号拟合** → 拉格朗日多项式拟合
5. **特征提取** → 峰值检测、频率分析
6. **滤波处理** → 噪声去除，信号增强
7. **结果展示** → 图形化显示处理结果

## 输出结果

### 处理统计信息
- 选点数量和范围
- 拟合多项式阶数
- 检测到的峰值数量
- 主要频率成分
- 应用的滤波器类型

### 图形输出
- 原始数据曲线
- 拟合结果对比
- FFT频谱图
- 滤波前后对比

## 扩展功能

### 自定义数据文件
支持加载自定义Excel或CSV文件，要求：
- 第一列为时间数据
- 第二列为振幅数据
- 支持NaN值自动处理

### 参数调整
可通过修改程序参数调整：
- 选点数量范围
- 拟合多项式阶数
- 峰值检测灵敏度
- 滤波器参数设置

## 故障排除

### 常见问题
1. **依赖库缺失**: 运行 `pip install` 安装所需库
2. **数据文件路径错误**: 检查文件路径和权限
3. **内存不足**: 减少处理数据点数量
4. **图形界面无法启动**: 检查Tkinter安装

### 调试模式
设置环境变量 `DEBUG=1` 可启用详细日志输出。

## 版本历史

- v1.0 (当前版本): 完整信号处理系统
- 初始版本: 基础信号处理功能

## 技术支持

如有问题或建议，请检查：
1. 依赖库版本兼容性
2. 数据文件格式正确性
3. 系统环境配置

---

**开发团队**: AI助手  
**最后更新**: 2024年  
**许可证**: MIT License