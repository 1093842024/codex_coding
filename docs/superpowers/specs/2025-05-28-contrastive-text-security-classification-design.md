# 对比文本表征安全分类实验设计文档

**设计日期**: 2025-05-28  
**项目名称**: Contrastive Text Security Classification  
**实验目标**: 验证对比文本表征模型在通用文本分类任务中的可行性和效果

---

## 一、项目背景

### 1.1 技术路线概述

利用对比文本表征模型实现通用文本分类：
1. 构建文本分类标签体系和语料库
2. 基于对比模型提取语料样本特征向量
3. 输入文本通过特征匹配和阈值判定进行分类

### 1.2 应用场景

**文本安全分类任务**：识别互联网内容的违规类别
- 涉政、色情、辱骂、宗教、广告、黑灰产引流、灌水、正常
- 多标签分类：一条文本可同时属于多个类别
- 层次化分类：大类下可细分子类（如涉政-独立、涉政-分裂）
- 正常与其他违规类别互斥

---

## 二、核心设计决策

### 2.1 技术方案选择

**采用方案：检索式对比分类（方案A）**

| 维度 | 设计 |
|------|------|
| 核心思路 | 对比表征模型 + 最近邻检索，无训练 |
| 语料库构建 | K-means聚类+困惑度过滤 |
| 阈值策略 | 样本级自适应阈值 |
| 类别判定 | 有一个样本命中即归为该类别 |

**优势**：
- 零训练，实验周期短（一天内完成）
- 语料库可动态扩展
- 模型解释性强

---

### 2.2 数据集选择

**主数据集：Sensitiveness-Classification**

- 来源：公开中文敏感文本分类数据集
- 规模：约20-30万条样本
- 类别：涉政、色情、辱骂、广告、正常等
- 格式：文本 + 多标签标注

**备选数据集**：
- CValues（中科院）
- Opinion-Spam-Detection
- 微博评论数据集

---

### 2.3 模型选型（5个对比模型）

| 模型 | 参数量 | 维度 | 特点 |
|------|--------|------|------|
| BGE-small-zh | 33M | 512 | 最快速度 |
| BGE-base-zh | 102M | 768 | 均衡性能 |
| M3E-base | 118M | 768 | 中文检索优化 |
| GTE-base-zh | 102M | 768 | 多阶段训练 |
| Jina-v2-base-zh | 161M | 768 | 长文本支持 |

**约束条件**：
- 仅开源模型
- 参数量 ≤ 1B
- 支持中文

---

## 三、项目架构

### 3.1 目录结构

```
contrastive-text-classifier/
├── pyproject.toml              # uv项目配置
├── config/
│   ├── settings.yaml          # 全局配置
│   └── labels.yaml            # 标签体系
├── data/
│   ├── raw/                   # 原始数据集
│   ├── processed/             # 处理后数据
│   ├── corpus/                # 语料库
│   └── embeddings/            # 特征向量
├── src/
│   ├── data/                  # 数据处理
│   ├── models/                # 模型封装
│   ├── retrieval/             # 向量检索
│   ├── threshold/             # 阈值优化
│   ├── classifier/            # 分类预测
│   ├── evaluation/            # 评估指标
│   └── utils/                 # 工具函数
├── scripts/                   # 执行脚本
├── experiments/               # 实验结果
└── notebooks/                 # 探索notebook
```

### 3.2 核心模块

**数据处理流程**：
```
下载数据集 → 数据清洗 → 划分数据集 → 构建语料库 → 提取特征
```

**模型封装**：统一接口封装5个对比模型

**向量检索**：FAISS索引构建与搜索

**阈值优化**：样本级阈值自动优化（验证集）

**分类预测**：相似度计算+阈值判定

---

## 四、核心算法流程

### 4.1 数据划分策略（防止泄露）

```
原始数据集
    │
    ▼
第一层：切出测试集（20%）— 独立保存，仅用于最终评估
    │
    ▼
第二层：训练集（60%）+ 验证集（20%）
    - 训练集：构建语料库种子样本
    - 验证集：阈值优化
```

**关键原则**：
- 测试集最先切分，永不参与任何训练环节
- 使用固定随机种子保证可复现
- 数据泄露检查机制

---

### 4.2 语料库构建算法

```python
for each label in 训练集:
    1. 提取所有样本特征
    2. K-means聚类（K=目标种子样本数）
    3. 选择每个簇的中心样本
    4. 困惑度过滤噪音样本
    5. 存储到语料库（文本+特征+初始阈值）
```

---

### 4.3 样本级阈值优化

```python
for each 语料样本:
    1. 计算与验证集所有样本的相似度
    2. 二分搜索最优阈值
    3. 优化目标：最大化F1-score
    4. 更新样本阈值
```

---

### 4.4 分类预测流程

```python
def predict(输入文本):
    提取特征向量
    for each 类别:
        向量检索（top-k相似样本）
        检查是否有样本命中（相似度 >= 阈值）
        if 命中:
            记录类别和置信度
    
    # 正常类别与其他类别互斥
    if "正常" in 预测类别 and len(预测类别) > 1:
        移除"正常"
    
    return 预测类别集合
```

---

## 五、评估方案

### 5.1 评估指标

#### 类别级指标

| 指标 | 计算 | 说明 |
|------|------|------|
| Precision | TP / (TP + FP) | 预测准确性 |
| Recall | TP / (TP + FN) | 召回能力 |
| F1 | 2*P*R / (P+R) | 综合指标 |
| Support | 测试集该类样本数 | 样本分布 |

#### 整体指标

- **Precision (Macro)**: 各类别Precision算术平均
- **Recall (Macro)**: 各类别Recall算术平均
- **F1 (Macro)**: 各类别F1算术平均
- **F1 (Micro)**: 全局TP/FP/FN计算
- **Exact Match Ratio**: 所有标签都预测正确的比例
- **Hamming Loss**: 错误预测的标签比例

---

### 5.2 结果对比表

```
| Model              | Precision | Recall | F1    | Inference(ms) | Memory(MB) |
|--------------------|-----------|--------|-------|---------------|------------|
| BGE-small-zh       | -         | -      | -     | -             | -          |
| BGE-base-zh        | -         | -      | -     | -             | -          |
| M3E-base           | -         | -      | -     | -             | -          |
| GTE-base-zh        | -         | -      | -     | -             | -          |
| Jina-v2-base-zh    | -         | -      | -     | -             | -          |
|--------------------|-----------|--------|-------|---------------|------------|
| FastText (基线)    | -         | -      | -     | -             | -          |
```

---

### 5.3 基线对比：FastText

**训练流程**：
- 使用全量训练集训练FastText模型
- 验证集调优超参（lr, epoch, wordNgrams, dim）
- 多标签模式：One-Vs-All loss

**对比维度**：

| 对比项 | FastText (基线) | 本方案 |
|--------|-----------------|--------|
| 训练数据需求 | 全量训练集 | 少量种子样本 |
| 训练时间 | 分钟级 | 无需训练 |
| 新增类别成本 | 需重训练 | 仅添加种子样本 |
| 分类效果 | 基线 | 对比验证 |

---

### 5.4 可视化输出

- 类别级F1对比柱状图
- 阈值敏感性曲线
- 混淆矩阵热力图
- 模型性能雷达图

---

## 六、实验配置

### 6.1 硬件环境

- 设备：MacBook Pro M4 48G
- 计算方式：CPU推理，可选MPS加速
- 预期推理速度：15-25ms/样本

### 6.2 软件环境

- Python 3.10+
- uv 包管理器
- 核心依赖：sentence-transformers, faiss-cpu, numpy, pandas, scikit-learn, pyyaml, loguru, tqdm

### 6.3 实验参数

```yaml
data:
  test_ratio: 0.2
  val_ratio: 0.25  # 在剩余数据中
  random_seed: 42

corpus:
  n_clusters_per_class: 200
  perplexity_filter: true

threshold:
  search_range: [0.5, 0.95]
  search_step: 0.01

evaluation:
  metrics: ['precision', 'recall', 'f1']
  average: ['macro', 'micro']
```

---

## 七、成功标准

### 7.1 技术可行性

| 指标 | 目标值 |
|------|--------|
| Macro-F1 | ≥ 0.70 (基本可用) |
| Macro-F1 | ≥ 0.80 (良好效果) |
| 推理速度 | ≤ 50ms/样本 |
| 内存占用 | ≤ 2GB |

### 7.2 技术路线验证

- **主要验证**：对比表征+检索方法在少样本场景下有效
- **次要验证**：相比传统监督学习（FastText）的优劣分析

---

## 八、项目里程碑

### 阶段一：数据准备（预计2小时）

- [ ] 下载公开数据集
- [ ] 数据清洗与预处理
- [ ] 划分训练/验证/测试集
- [ ] 数据泄露检查

### 阶段二：语料库构建（预计3小时）

- [ ] 提取训练集特征
- [ ] K-means聚类筛选种子样本
- [ ] 困惑度过滤噪音
- [ ] 构建向量索引

### 阶段三：阈值优化（预计2小时）

- [ ] 验证集特征提取
- [ ] 样本级阈值优化
- [ ] 阈值分布分析

### 阶段四：模型评估（预计3小时）

- [ ] 5个模型分别评估
- [ ] FastText基线训练与评估
- [ ] 结果对比与分析

### 阶段五：结果总结（预计1小时）

- [ ] 生成对比报告
- [ ] 可视化结果
- [ ] 最佳实践总结

**总预计时间**：11小时（一天内完成）

---

## 九、风险与应对

### 9.1 数据质量风险

**风险**：公开数据集标注噪音较大
**应对**：
- 困惑度过滤
- 类别内聚类筛选代表性样本
- 必要时人工抽样审核

### 9.2 效果不及预期

**风险**：Macro-F1 < 0.70
**应对**：
- 分析错误案例，改进阈值策略
- 尝试不同语料库规模
- 考虑升级到方案B（Fine-tuning）

### 9.3 计算资源限制

**风险**：M4推理速度慢或内存不足
**应对**：
- 使用BGE-small-zh模型
- 减少语料库规模
- 批量推理优化

---

## 十、后续扩展方向

### 10.1 模型优化

- 对比学习Fine-tuning（方案B）
- 多模型集成
- 知识蒸馏

### 10.2 应用扩展

- 层次化标签体系构建
- 主动学习迭代优化
- 长文本处理优化

### 10.3 生产部署

- 向量索引优化（IVF+PQ）
- 批量推理服务化
- 在线增量更新语料库

---

## 附录

### A. 关键代码接口

```python
# 模型封装
class BaseEmbedder:
    def encode(texts: List[str]) -> np.ndarray
    def encode_batch(texts: List[str], batch_size: int) -> np.ndarray

# 向量检索
class VectorIndex:
    def build(embeddings: np.ndarray)
    def search(query: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]

# 阈值优化
class ThresholdOptimizer:
    def optimize(corpus, val_data) -> Dict[int, float]

# 分类预测
class ContrastiveClassifier:
    def predict(text: str) -> Dict[str, float]
    def predict_batch(texts: List[str]) -> List[Dict[str, float]]
```

### B. 配置文件示例

**settings.yaml**:
```yaml
models:
  - name: bge-small-zh
    path: BAAI/bge-small-zh
    dimension: 512
  - name: bge-base-zh
    path: BAAI/bge-base-zh
    dimension: 768

data:
  dataset: sensitiveness-classification
  test_ratio: 0.2
  random_seed: 42

corpus:
  n_clusters: 200
  min_perplexity: 0.0
  max_perplexity: 100.0

threshold:
  min_threshold: 0.5
  max_threshold: 0.95
  optimization_steps: 0.01
```

---

**设计文档完成，待用户审核**
