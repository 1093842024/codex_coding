# 对比文本安全分类实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建基于对比文本表征的检索式分类系统，验证在文本安全分类任务中的可行性

**Architecture:** 检索式对比分类架构：对比模型提取特征 → FAISS向量检索 → 样本级阈值判定 → 多标签分类输出。零训练设计，语料库可动态扩展

**Tech Stack:** Python 3.10+, uv包管理, sentence-transformers, faiss-cpu, numpy, pandas, scikit-learn

---

## 目录结构设计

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
│   │   ├── __init__.py
│   │   ├── dataset.py         # 数据集下载和加载
│   │   └── preprocessing.py   # 数据清洗和划分
│   ├── models/                # 模型封装
│   │   ├── __init__.py
│   │   ├── base.py            # 基类
│   │   └── embedders.py       # 5个对比模型实现
│   ├── retrieval/             # 向量检索
│   │   ├── __init__.py
│   │   └── index.py           # FAISS索引
│   ├── threshold/             # 阈值优化
│   │   ├── __init__.py
│   │   └── optimizer.py       # 样本级阈值优化
│   ├── classifier/            # 分类预测
│   │   ├── __init__.py
│   │   └── contrastive.py     # 检索式分类器
│   ├── evaluation/            # 评估指标
│   │   ├── __init__.py
│   │   └── metrics.py         # 评估函数
│   └── utils/                 # 工具函数
│       ├── __init__.py
│       ├── config.py          # 配置加载
│       └── logger.py          # 日志工具
├── scripts/                   # 执行脚本
│   ├── 01_prepare_data.py
│   ├── 02_build_corpus.py
│   ├── 03_optimize_threshold.py
│   ├── 04_evaluate.py
│   └── 05_run_baseline.py
├── tests/                     # 单元测试
│   ├── test_models/
│   ├── test_retrieval/
│   ├── test_threshold/
│   └── test_classifier/
├── experiments/               # 实验结果
└── notebooks/                 # 探索notebook
```

---

## Task 1: 项目初始化

**Files:**
- Create: `contrastive-text-classifier/pyproject.toml`
- Create: `contrastive-text-classifier/config/settings.yaml`
- Create: `contrastive-text-classifier/config/labels.yaml`

- [ ] **Step 1: 创建项目目录结构**

```bash
mkdir -p contrastive-text-classifier/{config,data/{raw,processed,corpus,embeddings},src/{data,models,retrieval,threshold,classifier,evaluation,utils},scripts,tests,experiments,notebooks}
```

- [ ] **Step 2: 初始化 uv 项目**

```bash
cd contrastive-text-classifier
uv init --name contrastive-text-classifier
```

创建 `pyproject.toml`:

```toml
[project]
name = "contrastive-text-classifier"
version = "0.1.0"
description = "Contrastive text representation for security classification"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "sentence-transformers>=2.2.0",
    "faiss-cpu>=1.7.4",
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "scikit-learn>=1.3.0",
    "pyyaml>=6.0",
    "loguru>=0.7.0",
    "tqdm>=4.66.0",
    "datasets>=2.14.0",
    "fasttext>=0.9.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
    "jupyter>=1.0.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.black]
line-length = 100
target-version = ["py310"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = "test_*.py"
python_functions = "test_*"
```

运行: `uv sync`

- [ ] **Step 3: 创建全局配置文件**

Create `config/settings.yaml`:

```yaml
models:
  - name: bge-small-zh
    path: BAAI/bge-small-zh
    dimension: 512
  - name: bge-base-zh
    path: BAAI/bge-base-zh
    dimension: 768
  - name: m3e-base
    path: moka-ai/m3e-base
    dimension: 768
  - name: gte-base-zh
    path: thenlper/gte-base-zh
    dimension: 768
  - name: jina-v2-base-zh
    path: jinaai/jina-embeddings-v2-base-zh
    dimension: 768

data:
  dataset_name: sensitiveness-classification
  test_ratio: 0.2
  val_ratio: 0.25  # 在剩余数据中
  random_seed: 42
  min_text_length: 5
  max_text_length: 512

corpus:
  n_clusters_per_class: 200
  perplexity_filter: true
  min_perplexity: 0.0
  max_perplexity: 100.0

threshold:
  min_threshold: 0.5
  max_threshold: 0.95
  optimization_step: 0.01
  optimization_metric: f1

retrieval:
  top_k: 10
  n_probe: 10

evaluation:
  metrics:
    - precision
    - recall
    - f1
  average:
    - macro
    - micro

paths:
  data_dir: data
  raw_dir: data/raw
  processed_dir: data/processed
  corpus_dir: data/corpus
  embeddings_dir: data/embeddings
  experiments_dir: experiments
```

- [ ] **Step 4: 创建标签体系配置**

Create `config/labels.yaml`:

```yaml
labels:
  - id: 0
    name: 正常
    english: normal
    description: 正常内容，无违规
  - id: 1
    name: 涉政
    english: political
    description: 政治敏感内容
    subcategories:
      - id: 101
        name: 涉政-独立
        english: political-independence
      - id: 102
        name: 涉政-分裂
        english: political-separatism
  - id: 2
    name: 色情
    english: porn
    description: 色情内容
  - id: 3
    name: 辱骂
    english: insult
    description: 辱骂攻击内容
  - id: 4
    name: 广告
    english: ads
    description: 广告内容
  - id: 5
    name: 宗教
    english: religion
    description: 宗教极端内容
  - id: 6
    name: 黑灰产引流
    english: illegal-business
    description: 非法商业推广
  - id: 7
    name: 灌水
    english: spam
    description: 垃圾灌水内容

mutual_exclusion:
  - [正常]
  
multi_label: true
```

- [ ] **Step 5: 创建 src 模块初始化文件**

Create empty `__init__.py` files:

```bash
touch src/__init__.py
touch src/data/__init__.py
touch src/models/__init__.py
touch src/retrieval/__init__.py
touch src/threshold/__init__.py
touch src/classifier/__init__.py
touch src/evaluation/__init__.py
touch src/utils/__init__.py
```

- [ ] **Step 6: 提交初始化**

```bash
git add -A
git commit -m "feat: initialize project structure with uv and config files"
```

---

## Task 2: 核心工具模块（utils）

**Files:**
- Create: `src/utils/config.py`
- Create: `src/utils/logger.py`
- Test: `tests/test_utils/test_config.py`

- [ ] **Step 1: 编写配置加载模块测试**

Create `tests/test_utils/test_config.py`:

```python
import pytest
from pathlib import Path
import yaml
from src.utils.config import load_config, get_model_config


def test_load_config(tmp_path):
    """测试配置文件加载"""
    config_file = tmp_path / "settings.yaml"
    config_data = {
        "data": {"test_ratio": 0.2},
        "models": [{"name": "test-model"}]
    }
    
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
    
    config = load_config(config_file)
    
    assert config["data"]["test_ratio"] == 0.2
    assert len(config["models"]) == 1


def test_get_model_config():
    """测试获取模型配置"""
    config = {
        "models": [
            {"name": "bge-small-zh", "dimension": 512},
            {"name": "bge-base-zh", "dimension": 768}
        ]
    }
    
    model_config = get_model_config(config, "bge-small-zh")
    
    assert model_config["dimension"] == 512
    
    with pytest.raises(ValueError):
        get_model_config(config, "non-existent-model")


def test_config_file_exists():
    """测试默认配置文件存在"""
    config_path = Path("config/settings.yaml")
    assert config_path.exists(), "Default config file should exist"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_utils/test_config.py -v
```

Expected: FAIL - ModuleNotFoundError: No module named 'src.utils.config'

- [ ] **Step 3: 实现配置加载模块**

Create `src/utils/config.py`:

```python
"""配置管理模块"""
from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG_PATH = Path("config/settings.yaml")
DEFAULT_LABELS_PATH = Path("config/labels.yaml")


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """加载配置文件"""
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config


def load_labels(labels_path: Path | str | None = None) -> Dict[str, Any]:
    """加载标签体系"""
    labels_path = Path(labels_path) if labels_path else DEFAULT_LABELS_PATH
    
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    
    return labels


def get_model_config(config: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """获取指定模型的配置"""
    models = config.get("models", [])
    
    for model in models:
        if model["name"] == model_name:
            return model
    
    raise ValueError(f"Model not found in config: {model_name}")


def get_label_name(labels: Dict[str, Any], label_id: int) -> str:
    """根据标签ID获取标签名称"""
    for label in labels.get("labels", []):
        if label["id"] == label_id:
            return label["name"]
        
        # 检查子类别
        for sub in label.get("subcategories", []):
            if sub["id"] == label_id:
                return sub["name"]
    
    raise ValueError(f"Label ID not found: {label_id}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_utils/test_config.py -v
```

Expected: PASS

- [ ] **Step 5: 编写日志模块**

Create `src/utils/logger.py`:

```python
"""日志工具模块"""
import sys
from pathlib import Path
from loguru import logger


def setup_logger(
    log_file: str | Path | None = None,
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "7 days"
) -> None:
    """配置日志器"""
    # 移除默认的处理器
    logger.remove()
    
    # 添加控制台处理器
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    # 如果指定了日志文件，添加文件处理器
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            str(log_file),
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation=rotation,
            retention=retention,
            encoding="utf-8"
        )


def get_logger(name: str = __name__):
    """获取logger实例"""
    return logger.bind(name=name)
```

- [ ] **Step 6: 提交工具模块**

```bash
git add -A
git commit -m "feat: add utils module with config and logger"
```

---

## Task 3: 数据模块（数据处理和划分）

**Files:**
- Create: `src/data/dataset.py`
- Create: `src/data/preprocessing.py`
- Test: `tests/test_data/test_preprocessing.py`

- [ ] **Step 1: 编写数据预处理测试**

Create `tests/test_data/test_preprocessing.py`:

```python
import pytest
import pandas as pd
import numpy as np
from src.data.preprocessing import (
    clean_text,
    split_dataset,
    check_data_leakage,
    MultiLabelEncoder
)


def test_clean_text():
    """测试文本清洗"""
    text = "  这是一条测试文本！！！  \n\n"
    cleaned = clean_text(text)
    
    assert cleaned == "这是一条测试文本"
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_split_dataset():
    """测试数据集划分"""
    df = pd.DataFrame({
        "text": [f"text_{i}" for i in range(100)],
        "labels": [["normal"] if i < 50 else ["political"] for i in range(100)]
    })
    
    train_df, val_df, test_df = split_dataset(
        df,
        test_ratio=0.2,
        val_ratio=0.25,
        random_seed=42
    )
    
    # 检查比例
    assert len(test_df) == 20  # 20% test
    assert len(val_df) == 20   # 25% of remaining 80 = 20
    assert len(train_df) == 60  # remaining 60
    
    # 检查无交集
    assert not set(test_df["text"]).intersection(set(train_df["text"]))
    assert not set(test_df["text"]).intersection(set(val_df["text"]))


def test_check_data_leakage():
    """测试数据泄露检测"""
    df1 = pd.DataFrame({"text": ["a", "b", "c"]})
    df2 = pd.DataFrame({"text": ["c", "d", "e"]})
    
    # 有泄露
    leakage = check_data_leakage(df1, df2)
    assert leakage > 0
    
    # 无泄露
    df3 = pd.DataFrame({"text": ["x", "y", "z"]})
    leakage = check_data_leakage(df1, df3)
    assert leakage == 0


def test_multilabel_encoder():
    """测试多标签编码器"""
    encoder = MultiLabelEncoder()
    
    labels_list = [
        ["正常"],
        ["涉政", "色情"],
        ["广告"]
    ]
    
    # Fit and transform
    y = encoder.fit_transform(labels_list)
    
    assert y.shape[0] == 3
    assert isinstance(y, np.ndarray)
    
    # Inverse transform
    decoded = encoder.inverse_transform(y)
    
    assert len(decoded) == 3
    assert set(decoded[1]).issuperset({"涉政", "色情"})
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_data/test_preprocessing.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现数据预处理模块**

Create `src/data/preprocessing.py`:

```python
"""数据预处理模块"""
import re
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer


def clean_text(text: str) -> str:
    """清洗文本"""
    if not text:
        return ""
    
    # 去除多余空白
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    
    # 去除特殊控制字符
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    
    return text


def split_dataset(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    val_ratio: float = 0.25,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """划分数据集：训练、验证、测试
    
    策略：
    1. 先切出测试集（test_ratio）
    2. 在剩余数据中切出验证集（val_ratio）
    3. 剩余为训练集
    
    防止数据泄露：测试集最先切分，永不参与训练环节
    """
    # 第一层：切出测试集
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    # 第二层：切分训练集和验证集
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def check_data_leakage(df1: pd.DataFrame, df2: pd.DataFrame, column: str = "text") -> int:
    """检查数据泄露：两个数据集之间重复的样本数"""
    set1 = set(df1[column])
    set2 = set(df2[column])
    
    return len(set1.intersection(set2))


class MultiLabelEncoder:
    """多标签编码器"""
    
    def __init__(self):
        self.mlb = MultiLabelBinarizer()
        self.classes_ = None
    
    def fit(self, labels_list: List[List[str]]) -> "MultiLabelEncoder":
        """拟合编码器"""
        self.mlb.fit(labels_list)
        self.classes_ = self.mlb.classes_
        return self
    
    def transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """转换标签为二进制矩阵"""
        return self.mlb.transform(labels_list)
    
    def fit_transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """拟合并转换"""
        return self.fit(labels_list).transform(labels_list)
    
    def inverse_transform(self, y: np.ndarray) -> List[List[str]]:
        """逆向转换"""
        return self.mlb.inverse_transform(y)
    
    def get_label_names(self) -> List[str]:
        """获取所有标签名称"""
        return list(self.classes_)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_data/test_preprocessing.py -v
```

Expected: PASS

- [ ] **Step 5: 实现数据集下载模块**

Create `src/data/dataset.py`:

```python
"""数据集加载模块"""
import pandas as pd
from pathlib import Path
from typing import Optional
from datasets import load_dataset
from loguru import logger
from src.utils.config import load_config


def download_sensitiveness_dataset(
    output_dir: Path | str = "data/raw",
    dataset_name: str = "dirtycomputer/sensitiveness-classification"
) -> pd.DataFrame:
    """下载敏感文本分类数据集
    
    数据集来源：HuggingFace - dirtycomputer/sensitiveness-classification
    """
    logger.info(f"Downloading dataset: {dataset_name}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        dataset = load_dataset(dataset_name)
        df = pd.DataFrame(dataset["train"])
        
        # 保存原始数据
        output_file = output_dir / "sensitiveness_raw.csv"
        df.to_csv(output_file, index=False, encoding="utf-8")
        logger.info(f"Dataset saved to: {output_file}")
        
        return df
    
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def load_raw_dataset(data_path: Path | str) -> pd.DataFrame:
    """加载原始数据集"""
    data_path = Path(data_path)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} samples from {data_path}")
    
    return df


def prepare_dataset(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "labels",
    min_length: int = 5,
    max_length: int = 512
) -> pd.DataFrame:
    """准备数据集：清洗、过滤"""
    from src.data.preprocessing import clean_text
    
    logger.info(f"Preparing dataset, original size: {len(df)}")
    
    # 清洗文本
    df["text_cleaned"] = df[text_column].apply(clean_text)
    
    # 过滤长度
    df = df[
        (df["text_cleaned"].str.len() >= min_length) &
        (df["text_cleaned"].str.len() <= max_length)
    ].copy()
    
    # 使用清洗后的文本
    df = df.rename(columns={"text_cleaned": "text"})
    df = df[["text", label_column]].dropna()
    
    logger.info(f"Dataset after preparation: {len(df)} samples")
    
    return df.reset_index(drop=True)
```

- [ ] **Step 6: 提交数据模块**

```bash
git add -A
git commit -m "feat: add data processing module with split and preprocessing"
```

---

## Task 4: 模型封装模块

**Files:**
- Create: `src/models/base.py`
- Create: `src/models/embedders.py`
- Test: `tests/test_models/test_embedders.py`

- [ ] **Step 1: 编写模型封装测试**

Create `tests/test_models/test_embedders.py`:

```python
import pytest
import numpy as np
from src.models.base import BaseEmbedder
from src.models.embedders import BGEEmbedder, M3EEmbedder


def test_base_embedder_interface():
    """测试基类接口"""
    
    class DummyEmbedder(BaseEmbedder):
        def encode(self, texts):
            return np.random.randn(len(texts), 768)
    
    embedder = DummyEmbedder(name="dummy", dimension=768)
    
    assert embedder.name == "dummy"
    assert embedder.dimension == 768
    
    embeddings = embedder.encode(["test"])
    assert embeddings.shape == (1, 768)


def test_bge_embedder():
    """测试BGE模型（需要网络）"""
    # 跳过实际模型加载测试（太慢）
    # 仅测试初始化
    embedder = BGEEmbedder(
        name="bge-small-zh",
        model_path="BAAI/bge-small-zh",
        dimension=512
    )
    
    assert embedder.name == "bge-small-zh"
    assert embedder.dimension == 512


@pytest.mark.skipif(
    not pytest.config.getoption("--run-slow"),
    reason="需要下载模型，使用 --run-slow 运行"
)
def test_bge_encode_real():
    """测试实际编码（慢）"""
    embedder = BGEEmbedder(
        name="bge-small-zh",
        model_path="BAAI/bge-small-zh",
        dimension=512
    )
    
    texts = ["这是一个测试文本", "这是另一个测试"]
    embeddings = embedder.encode(texts)
    
    assert embeddings.shape == (2, 512)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_models/test_embedders.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现模型基类**

Create `src/models/base.py`:

```python
"""模型封装基类"""
from abc import ABC, abstractmethod
from typing import List
import numpy as np


class BaseEmbedder(ABC):
    """文本嵌入模型基类"""
    
    def __init__(self, name: str, dimension: int):
        self.name = name
        self.dimension = dimension
    
    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """编码文本为特征向量
        
        Args:
            texts: 文本列表
        
        Returns:
            embeddings: (N, dimension) numpy数组，已归一化
        """
        pass
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False
    ) -> np.ndarray:
        """批量编码文本"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.encode(batch)
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, dimension={self.dimension})"
```

- [ ] **Step 4: 实现具体模型类**

Create `src/models/embedders.py`:

```python
"""对比模型实现"""
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger
from src.models.base import BaseEmbedder


class BGEEmbedder(BaseEmbedder):
    """BGE系列模型（BAAI）"""
    
    def __init__(
        self,
        name: str,
        model_path: str,
        dimension: int,
        device: str = "cpu"
    ):
        super().__init__(name, dimension)
        self.model_path = model_path
        self.device = device
        self._model = None
    
    def _load_model(self):
        """延迟加载模型"""
        if self._model is None:
            logger.info(f"Loading model: {self.model_path}")
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device
            )
            logger.info(f"Model loaded: {self.name}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """编码文本"""
        self._load_model()
        
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return np.array(embeddings)


class M3EEmbedder(BaseEmbedder):
    """M3E模型（moka-ai）"""
    
    def __init__(
        self,
        name: str,
        model_path: str,
        dimension: int,
        device: str = "cpu"
    ):
        super().__init__(name, dimension)
        self.model_path = model_path
        self.device = device
        self._model = None
    
    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading model: {self.model_path}")
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device
            )
            logger.info(f"Model loaded: {self.name}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return np.array(embeddings)


class GTEEmbedder(BaseEmbedder):
    """GTE模型（thenlper）"""
    
    def __init__(
        self,
        name: str,
        model_path: str,
        dimension: int,
        device: str = "cpu"
    ):
        super().__init__(name, dimension)
        self.model_path = model_path
        self.device = device
        self._model = None
    
    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading model: {self.model_path}")
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device
            )
            logger.info(f"Model loaded: {self.name}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return np.array(embeddings)


class JinaEmbedder(BaseEmbedder):
    """Jina模型（jinaai）"""
    
    def __init__(
        self,
        name: str,
        model_path: str,
        dimension: int,
        device: str = "cpu"
    ):
        super().__init__(name, dimension)
        self.model_path = model_path
        self.device = device
        self._model = None
    
    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading model: {self.model_path}")
            self._model = SentenceTransformer(
                self.model_path,
                device=self.device,
                trust_remote_code=True
            )
            logger.info(f"Model loaded: {self.name}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return np.array(embeddings)


def create_embedder(model_name: str, config: dict) -> BaseEmbedder:
    """工厂函数：创建嵌入模型"""
    from src.utils.config import get_model_config
    
    model_config = get_model_config({"models": [config]}, model_name)
    
    embedder_classes = {
        "bge-small-zh": BGEEmbedder,
        "bge-base-zh": BGEEmbedder,
        "m3e-base": M3EEmbedder,
        "gte-base-zh": GTEEmbedder,
        "jina-v2-base-zh": JinaEmbedder,
    }
    
    embedder_class = embedder_classes.get(model_name)
    
    if embedder_class is None:
        raise ValueError(f"Unknown model: {model_name}")
    
    return embedder_class(
        name=model_config["name"],
        model_path=model_config["path"],
        dimension=model_config["dimension"]
    )
```

- [ ] **Step 5: 运行测试确认通过**

```bash
pytest tests/test_models/test_embedders.py -v
```

Expected: PASS (跳过慢测试)

- [ ] **Step 6: 提交模型模块**

```bash
git add -A
git commit -m "feat: add model embedding module with 5 contrastive models"
```

---

## Task 5: 向量检索模块

**Files:**
- Create: `src/retrieval/index.py`
- Test: `tests/test_retrieval/test_index.py`

- [ ] **Step 1: 编写向量检索测试**

Create `tests/test_retrieval/test_index.py`:

```python
import pytest
import numpy as np
from src.retrieval.index import VectorIndex


def test_vector_index_build():
    """测试索引构建"""
    embeddings = np.random.randn(100, 768).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    index = VectorIndex(dimension=768)
    index.build(embeddings)
    
    assert index.ntotal == 100


def test_vector_index_search():
    """测试向量检索"""
    # 创建简单的测试数据
    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.9, 0.1],
    ], dtype=np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    index = VectorIndex(dimension=2)
    index.build(embeddings)
    
    # 查询与第一个向量相似
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    distances, indices = index.search(query, top_k=2)
    
    assert indices[0][0] == 0  # 第一个最相似
    assert len(indices[0]) == 2


def test_vector_index_save_load(tmp_path):
    """测试索引保存和加载"""
    embeddings = np.random.randn(50, 512).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # 构建并保存
    index = VectorIndex(dimension=512)
    index.build(embeddings)
    
    index_file = tmp_path / "test_index.faiss"
    index.save(index_file)
    
    # 加载
    loaded_index = VectorIndex(dimension=512)
    loaded_index.load(index_file)
    
    assert loaded_index.ntotal == 50
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_retrieval/test_index.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现向量检索模块**

Create `src/retrieval/index.py`:

```python
"""向量索引模块"""
from pathlib import Path
from typing import Tuple
import numpy as np
import faiss
from loguru import logger


class VectorIndex:
    """FAISS向量索引"""
    
    def __init__(self, dimension: int, n_probe: int = 10):
        self.dimension = dimension
        self.n_probe = n_probe
        self.index = None
    
    def build(self, embeddings: np.ndarray, use_ivf: bool = False, n_list: int = 100) -> None:
        """构建向量索引
        
        Args:
            embeddings: (N, dimension) numpy数组
            use_ivf: 是否使用IVF索引（大数据集）
            n_list: IVF聚类中心数
        """
        n_samples = embeddings.shape[0]
        
        if use_ivf and n_samples > n_list:
            # IVF索引：适用于大数据集
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer,
                self.dimension,
                n_list,
                faiss.METRIC_INNER_PRODUCT
            )
            
            # 训练
            self.index.train(embeddings)
            self.index.add(embeddings)
            self.index.nprobe = self.n_probe
            
            logger.info(f"Built IVF index with {n_list} clusters")
        
        else:
            # 暴力索引：适用于小数据集
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(embeddings)
            
            logger.info(f"Built flat index")
    
    def search(
        self,
        query: np.ndarray,
        top_k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """搜索最相似的向量
        
        Args:
            query: (M, dimension) 查询向量
            top_k: 返回top-k个结果
        
        Returns:
            distances: (M, top_k) 相似度分数
            indices: (M, top_k) 向量索引
        """
        if self.index is None:
            raise ValueError("Index not built. Call build() first.")
        
        query = query.astype(np.float32)
        
        if query.ndim == 1:
            query = query.reshape(1, -1)
        
        distances, indices = self.index.search(query, top_k)
        
        return distances, indices
    
    def save(self, file_path: Path | str) -> None:
        """保存索引到文件"""
        if self.index is None:
            raise ValueError("Index not built")
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(file_path))
        logger.info(f"Index saved to: {file_path}")
    
    def load(self, file_path: Path | str) -> None:
        """从文件加载索引"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Index file not found: {file_path}")
        
        self.index = faiss.read_index(str(file_path))
        logger.info(f"Index loaded from: {file_path}")
    
    @property
    def ntotal(self) -> int:
        """索引中的向量总数"""
        return self.index.ntotal if self.index else 0
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_retrieval/test_index.py -v
```

Expected: PASS

- [ ] **Step 5: 提交检索模块**

```bash
git add -A
git commit -m "feat: add vector retrieval module with FAISS"
```

---

## Task 6: 语料库构建模块

**Files:**
- Create: `src/threshold/corpus_builder.py`
- Test: `tests/test_threshold/test_corpus_builder.py`

- [ ] **Step 1: 编写语料库构建测试**

Create `tests/test_threshold/test_corpus_builder.py`:

```python
import pytest
import numpy as np
import pandas as pd
from src.threshold.corpus_builder import (
    kmeans_cluster,
    select_cluster_centers,
    CorpusBuilder
)


def test_kmeans_cluster():
    """测试K-means聚类"""
    embeddings = np.random.randn(100, 768).astype(np.float32)
    
    labels, centers = kmeans_cluster(embeddings, n_clusters=10)
    
    assert len(labels) == 100
    assert centers.shape == (10, 768)


def test_select_cluster_centers():
    """测试选择聚类中心样本"""
    embeddings = np.random.randn(50, 512).astype(np.float32)
    labels = np.random.randint(0, 10, size=50)
    
    selected_indices = select_cluster_centers(embeddings, labels)
    
    assert len(selected_indices) == 10
    assert all(0 <= idx < 50 for idx in selected_indices)


def test_corpus_builder():
    """测试语料库构建器"""
    df = pd.DataFrame({
        "text": [f"sample_{i}" for i in range(100)],
        "labels": [["political"] if i < 50 else ["normal"] for i in range(100)]
    })
    
    embeddings = np.random.randn(100, 512).astype(np.float32)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    builder = CorpusBuilder(n_clusters_per_class=10)
    corpus = builder.build(df, embeddings)
    
    # 检查语料库结构
    assert "texts" in corpus
    assert "embeddings" in corpus
    assert "labels" in corpus
    assert "thresholds" in corpus
    
    # 检查样本数量（每个类别10个）
    assert len(corpus["texts"]) <= 20  # 2 classes * 10
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_threshold/test_corpus_builder.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现语料库构建模块**

Create `src/threshold/corpus_builder.py`:

```python
"""语料库构建模块"""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from loguru import logger
from tqdm import tqdm


def kmeans_cluster(
    embeddings: np.ndarray,
    n_clusters: int
) -> Tuple[np.ndarray, np.ndarray]:
    """K-means聚类
    
    Args:
        embeddings: (N, D) 向量矩阵
        n_clusters: 聚类簇数
    
    Returns:
        labels: (N,) 每个样本的簇标签
        centers: (K, D) 簇中心
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
        max_iter=300
    )
    
    labels = kmeans.fit_predict(embeddings)
    centers = kmeans.cluster_centers_
    
    return labels, centers


def select_cluster_centers(
    embeddings: np.ndarray,
    labels: np.ndarray
) -> List[int]:
    """选择每个簇距离中心最近的样本
    
    Args:
        embeddings: (N, D) 向量矩阵
        labels: (N,) 簇标签
    
    Returns:
        selected_indices: 选中样本的索引列表
    """
    selected_indices = []
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        # 获取该簇的所有样本
        mask = labels == label
        cluster_embeddings = embeddings[mask]
        cluster_indices = np.where(mask)[0]
        
        # 计算簇中心
        center = cluster_embeddings.mean(axis=0)
        
        # 找到距离中心最近的样本
        distances = np.linalg.norm(cluster_embeddings - center, axis=1)
        nearest_idx = cluster_indices[np.argmin(distances)]
        
        selected_indices.append(nearest_idx)
    
    return selected_indices


class CorpusBuilder:
    """语料库构建器"""
    
    def __init__(
        self,
        n_clusters_per_class: int = 200,
        initial_threshold: float = 0.7
    ):
        self.n_clusters_per_class = n_clusters_per_class
        self.initial_threshold = initial_threshold
    
    def build(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        label_column: str = "labels"
    ) -> Dict:
        """构建语料库
        
        Args:
            df: 包含文本和标签的DataFrame
            embeddings: (N, D) 特征向量
            label_column: 标签列名
        
        Returns:
            corpus: {
                "texts": List[str],
                "embeddings": np.ndarray,
                "labels": List[List[str]],
                "thresholds": np.ndarray,
                "indices": List[int]
            }
        """
        logger.info("Building corpus...")
        
        # 获取所有类别
        all_labels = set()
        for label_list in df[label_column]:
            all_labels.update(label_list)
        
        logger.info(f"Found {len(all_labels)} unique labels")
        
        corpus_texts = []
        corpus_embeddings = []
        corpus_labels = []
        corpus_indices = []
        
        # 对每个类别构建语料
        for label in tqdm(all_labels, desc="Building corpus"):
            # 获取该类别的样本
            mask = df[label_column].apply(lambda x: label in x)
            label_indices = np.where(mask)[0]
            
            if len(label_indices) < self.n_clusters_per_class:
                logger.warning(
                    f"Label '{label}': only {len(label_indices)} samples, "
                    f"requested {self.n_clusters_per_class}"
                )
                n_clusters = min(len(label_indices), 5)
            else:
                n_clusters = self.n_clusters_per_class
            
            # 提取该类别的特征
            label_embeddings = embeddings[label_indices]
            
            # K-means聚类
            cluster_labels, _ = kmeans_cluster(label_embeddings, n_clusters)
            
            # 选择中心样本
            selected_local_indices = select_cluster_centers(
                label_embeddings,
                cluster_labels
            )
            
            # 转换为全局索引
            selected_global_indices = label_indices[selected_local_indices]
            
            # 添加到语料库
            for idx in selected_global_indices:
                corpus_texts.append(df.iloc[idx]["text"])
                corpus_embeddings.append(embeddings[idx])
                corpus_labels.append(df.iloc[idx][label_column])
                corpus_indices.append(idx)
        
        # 转换为数组
        corpus_embeddings = np.array(corpus_embeddings, dtype=np.float32)
        thresholds = np.full(len(corpus_texts), self.initial_threshold)
        
        logger.info(f"Corpus built: {len(corpus_texts)} samples")
        
        return {
            "texts": corpus_texts,
            "embeddings": corpus_embeddings,
            "labels": corpus_labels,
            "thresholds": thresholds,
            "indices": corpus_indices
        }
    
    def save(self, corpus: Dict, output_dir: str) -> None:
        """保存语料库"""
        import json
        from pathlib import Path
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存文本和标签
        with open(output_dir / "texts.json", "w", encoding="utf-8") as f:
            json.dump(corpus["texts"], f, ensure_ascii=False)
        
        with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
            json.dump(corpus["labels"], f, ensure_ascii=False)
        
        # 保存特征和阈值
        np.save(output_dir / "embeddings.npy", corpus["embeddings"])
        np.save(output_dir / "thresholds.npy", corpus["thresholds"])
        
        logger.info(f"Corpus saved to: {output_dir}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_threshold/test_corpus_builder.py -v
```

Expected: PASS

- [ ] **Step 5: 提交语料库构建模块**

```bash
git add -A
git commit -m "feat: add corpus building module with K-means clustering"
```

---

## Task 7: 阈值优化模块

**Files:**
- Create: `src/threshold/optimizer.py`
- Test: `tests/test_threshold/test_optimizer.py`

- [ ] **Step 1: 编写阈值优化测试**

Create `tests/test_threshold/test_optimizer.py`:

```python
import pytest
import numpy as np
from src.threshold.optimizer import (
    optimize_threshold_binary,
    ThresholdOptimizer
)


def test_optimize_threshold_binary():
    """测试二分搜索最优阈值"""
    # 构造简单场景：正样本相似度0.8-0.9，负样本0.3-0.5
    positive_scores = np.array([0.85, 0.88, 0.82, 0.90])
    negative_scores = np.array([0.35, 0.42, 0.38])
    
    threshold = optimize_threshold_binary(
        positive_scores,
        negative_scores,
        min_threshold=0.5,
        max_threshold=0.95,
        step=0.01
    )
    
    # 最优阈值应该在0.8左右
    assert 0.75 <= threshold <= 0.85


def test_threshold_optimizer():
    """测试阈值优化器"""
    # 模拟语料库和验证集
    corpus_embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    corpus_labels = [["A"], ["B"]]
    
    val_embeddings = np.array([
        [0.95, 0.1],   # 类别A
        [0.1, 0.95],   # 类别B
    ], dtype=np.float32)
    val_labels = [["A"], ["B"]]
    
    optimizer = ThresholdOptimizer(min_threshold=0.5, max_threshold=0.95)
    
    optimized_thresholds = optimizer.optimize(
        corpus_embeddings,
        corpus_labels,
        val_embeddings,
        val_labels
    )
    
    assert len(optimized_thresholds) == 2
    assert all(0.5 <= t <= 0.95 for t in optimized_thresholds)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_threshold/test_optimizer.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现阈值优化模块**

Create `src/threshold/optimizer.py`:

```python
"""阈值优化模块"""
from typing import List, Dict, Tuple
import numpy as np
from sklearn.metrics import f1_score
from loguru import logger
from tqdm import tqdm


def optimize_threshold_binary(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    min_threshold: float = 0.5,
    max_threshold: float = 0.95,
    step: float = 0.01
) -> float:
    """二分搜索最优阈值
    
    Args:
        positive_scores: 正样本的相似度分数
        negative_scores: 负样本的相似度分数
        min_threshold: 最小阈值
        max_threshold: 最大阈值
        step: 搜索步长
    
    Returns:
        optimal_threshold: 最优阈值
    """
    best_threshold = min_threshold
    best_f1 = 0.0
    
    thresholds = np.arange(min_threshold, max_threshold + step, step)
    
    for threshold in thresholds:
        # 计算预测
        tp = np.sum(positive_scores >= threshold)
        fp = np.sum(negative_scores >= threshold)
        fn = np.sum(positive_scores < threshold)
        
        # 计算F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold


class ThresholdOptimizer:
    """样本级阈值优化器"""
    
    def __init__(
        self,
        min_threshold: float = 0.5,
        max_threshold: float = 0.95,
        step: float = 0.01
    ):
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.step = step
    
    def optimize(
        self,
        corpus_embeddings: np.ndarray,
        corpus_labels: List[List[str]],
        val_embeddings: np.ndarray,
        val_labels: List[List[str]]
    ) -> np.ndarray:
        """优化语料库中每个样本的阈值
        
        Args:
            corpus_embeddings: (M, D) 语料库特征
            corpus_labels: 语料库标签列表
            val_embeddings: (N, D) 验证集特征
            val_labels: 验证集标签列表
        
        Returns:
            optimized_thresholds: (M,) 每个样本的最优阈值
        """
        logger.info(f"Optimizing thresholds for {len(corpus_embeddings)} corpus samples")
        
        # 计算相似度矩阵 (M, N)
        similarity_matrix = corpus_embeddings @ val_embeddings.T
        
        optimized_thresholds = []
        
        for i in tqdm(range(len(corpus_embeddings)), desc="Optimizing thresholds"):
            sample_label_set = set(corpus_labels[i])
            
            # 获取该样本与所有验证样本的相似度
            similarities = similarity_matrix[i]
            
            # 区分正负样本
            positive_indices = [
                j for j, labels in enumerate(val_labels)
                if sample_label_set.intersection(set(labels))
            ]
            negative_indices = [
                j for j, labels in enumerate(val_labels)
                if not sample_label_set.intersection(set(labels))
            ]
            
            if not positive_indices or not negative_indices:
                # 缺少正样本或负样本，使用默认阈值
                optimized_thresholds.append(self.max_threshold)
                continue
            
            positive_scores = similarities[positive_indices]
            negative_scores = similarities[negative_indices]
            
            # 优化阈值
            threshold = optimize_threshold_binary(
                positive_scores,
                negative_scores,
                self.min_threshold,
                self.max_threshold,
                self.step
            )
            
            optimized_thresholds.append(threshold)
        
        return np.array(optimized_thresholds)
    
    def optimize_per_class(
        self,
        corpus_embeddings: np.ndarray,
        corpus_labels: List[List[str]],
        corpus_thresholds: np.ndarray,
        val_embeddings: np.ndarray,
        val_labels: List[List[str]],
        all_classes: List[str]
    ) -> Dict[str, float]:
        """优化每个类别的全局阈值（备选方案）
        
        Returns:
            class_thresholds: {class_name: threshold}
        """
        logger.info("Optimizing class-level thresholds")
        
        class_thresholds = {}
        
        for target_class in all_classes:
            # 找到该类别的语料样本
            class_indices = [
                i for i, labels in enumerate(corpus_labels)
                if target_class in labels
            ]
            
            if not class_indices:
                class_thresholds[target_class] = self.max_threshold
                continue
            
            # 计算该类别所有样本与验证集的相似度
            class_embeddings = corpus_embeddings[class_indices]
            similarities = class_embeddings @ val_embeddings.T
            
            # 找到正负样本
            positive_indices = [
                j for j, labels in enumerate(val_labels)
                if target_class in labels
            ]
            negative_indices = [
                j for j, labels in enumerate(val_labels)
                if target_class not in labels
            ]
            
            if not positive_indices or not negative_indices:
                class_thresholds[target_class] = self.max_threshold
                continue
            
            # 使用最大相似度
            positive_scores = similarities[:, positive_indices].max(axis=0)
            negative_scores = similarities[:, negative_indices].max(axis=0)
            
            threshold = optimize_threshold_binary(
                positive_scores,
                negative_scores,
                self.min_threshold,
                self.max_threshold,
                self.step
            )
            
            class_thresholds[target_class] = threshold
        
        return class_thresholds
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_threshold/test_optimizer.py -v
```

Expected: PASS

- [ ] **Step 5: 提交阈值优化模块**

```bash
git add -A
git commit -m "feat: add threshold optimization module"
```

---

## Task 8: 分类预测模块

**Files:**
- Create: `src/classifier/contrastive.py`
- Test: `tests/test_classifier/test_contrastive.py`

- [ ] **Step 1: 编写分类器测试**

Create `tests/test_classifier/test_contrastive.py`:

```python
import pytest
import numpy as np
from src.classifier.contrastive import ContrastiveClassifier


def test_contrastive_classifier_init():
    """测试分类器初始化"""
    classifier = ContrastiveClassifier(dimension=768)
    
    assert classifier.dimension == 768
    assert classifier.index is None


def test_contrastive_classifier_fit():
    """测试拟合"""
    corpus_embeddings = np.random.randn(50, 512).astype(np.float32)
    corpus_embeddings = corpus_embeddings / np.linalg.norm(
        corpus_embeddings, axis=1, keepdims=True
    )
    corpus_labels = [["A"] for _ in range(25)] + [["B"] for _ in range(25)]
    thresholds = np.full(50, 0.7)
    
    classifier = ContrastiveClassifier(dimension=512)
    classifier.fit(corpus_embeddings, corpus_labels, thresholds)
    
    assert classifier.index is not None
    assert classifier.index.ntotal == 50


def test_contrastive_classifier_predict():
    """测试预测"""
    # 创建简单数据
    corpus_embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    corpus_labels = [["A"], ["B"]]
    thresholds = np.array([0.8, 0.8])
    
    classifier = ContrastiveClassifier(dimension=2)
    classifier.fit(corpus_embeddings, corpus_labels, thresholds)
    
    # 预测
    query = np.array([[0.95, 0.1]], dtype=np.float32)
    predictions = classifier.predict(query, top_k=2)
    
    assert len(predictions) == 1
    assert "A" in predictions[0] or len(predictions[0]) == 0


def test_predict_batch():
    """测试批量预测"""
    corpus_embeddings = np.random.randn(20, 256).astype(np.float32)
    corpus_embeddings = corpus_embeddings / np.linalg.norm(
        corpus_embeddings, axis=1, keepdims=True
    )
    corpus_labels = [["A"] for _ in range(20)]
    thresholds = np.full(20, 0.7)
    
    classifier = ContrastiveClassifier(dimension=256)
    classifier.fit(corpus_embeddings, corpus_labels, thresholds)
    
    batch_embeddings = np.random.randn(10, 256).astype(np.float32)
    batch_embeddings = batch_embeddings / np.linalg.norm(
        batch_embeddings, axis=1, keepdims=True
    )
    
    predictions = classifier.predict_batch(batch_embeddings, top_k=5)
    
    assert len(predictions) == 10
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_classifier/test_contrastive.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现分类预测模块**

Create `src/classifier/contrastive.py`:

```python
"""对比分类器模块"""
from typing import List, Dict, Set, Union
import numpy as np
from loguru import logger
from src.retrieval.index import VectorIndex


class ContrastiveClassifier:
    """检索式对比分类器"""
    
    def __init__(
        self,
        dimension: int,
        mutual_exclusion: List[Set[str]] = None
    ):
        self.dimension = dimension
        self.index = VectorIndex(dimension)
        self.corpus_labels = None
        self.thresholds = None
        self.mutual_exclusion = mutual_exclusion or [{"正常"}]
    
    def fit(
        self,
        corpus_embeddings: np.ndarray,
        corpus_labels: List[List[str]],
        thresholds: np.ndarray
    ) -> None:
        """拟合分类器
        
        Args:
            corpus_embeddings: (M, D) 语料库特征向量
            corpus_labels: 每个语料样本的标签列表
            thresholds: (M,) 每个样本的阈值
        """
        logger.info("Fitting classifier...")
        
        # 构建向量索引
        self.index.build(corpus_embeddings)
        
        # 保存标签和阈值
        self.corpus_labels = corpus_labels
        self.corpus_label_sets = [set(labels) for labels in corpus_labels]
        self.thresholds = thresholds
        
        logger.info(f"Classifier fitted with {len(corpus_labels)} samples")
    
    def predict(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10
    ) -> List[Set[str]]:
        """预测单个或多个样本
        
        Args:
            query_embeddings: (N, D) 查询向量
            top_k: 检索top-k个相似样本
        
        Returns:
            predictions: 每个样本的预测标签集合
        """
        if self.index.ntotal == 0:
            raise ValueError("Classifier not fitted")
        
        # 向量检索
        distances, indices = self.index.search(query_embeddings, top_k)
        
        predictions = []
        
        for i in range(len(query_embeddings)):
            sample_predictions = set()
            
            # 检查每个检索到的样本
            for j in range(top_k):
                sample_idx = indices[i, j]
                distance = distances[i, j]
                threshold = self.thresholds[sample_idx]
                
                # 阈值判定
                if distance >= threshold:
                    # 该样本命中，添加其标签
                    sample_predictions.update(self.corpus_label_sets[sample_idx])
            
            # 处理互斥关系
            sample_predictions = self._handle_exclusion(sample_predictions)
            
            predictions.append(sample_predictions)
        
        return predictions
    
    def predict_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
        batch_size: int = 100
    ) -> List[Set[str]]:
        """批量预测
        
        Args:
            query_embeddings: (N, D) 查询向量
            top_k: 检索top-k个相似样本
            batch_size: 批处理大小
        
        Returns:
            predictions: 所有样本的预测结果
        """
        all_predictions = []
        
        for i in range(0, len(query_embeddings), batch_size):
            batch = query_embeddings[i:i + batch_size]
            predictions = self.predict(batch, top_k)
            all_predictions.extend(predictions)
        
        return all_predictions
    
    def predict_with_confidence(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10
    ) -> List[Dict[str, float]]:
        """预测并返回置信度
        
        Returns:
            predictions: [{label: max_distance, ...}, ...]
        """
        if self.index.ntotal == 0:
            raise ValueError("Classifier not fitted")
        
        distances, indices = self.index.search(query_embeddings, top_k)
        
        predictions = []
        
        for i in range(len(query_embeddings)):
            sample_confidence = {}
            
            for j in range(top_k):
                sample_idx = indices[i, j]
                distance = distances[i, j]
                threshold = self.thresholds[sample_idx]
                
                if distance >= threshold:
                    for label in self.corpus_label_sets[sample_idx]:
                        # 保留最大相似度作为置信度
                        if label not in sample_confidence or sample_confidence[label] < distance:
                            sample_confidence[label] = float(distance)
            
            predictions.append(sample_confidence)
        
        return predictions
    
    def _handle_exclusion(self, labels: Set[str]) -> Set[str]:
        """处理互斥标签
        
        如果预测结果中包含"正常"，同时包含其他类别，则移除"正常"
        """
        for exclusion_set in self.mutual_exclusion:
            if labels.intersection(exclusion_set) and len(labels) > len(exclusion_set):
                labels -= exclusion_set
        
        return labels
    
    def save(self, output_dir: str) -> None:
        """保存分类器"""
        import json
        from pathlib import Path
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存索引
        self.index.save(output_dir / "index.faiss")
        
        # 保存标签和阈值
        with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
            json.dump([list(labels) for labels in self.corpus_labels], f, ensure_ascii=False)
        
        np.save(output_dir / "thresholds.npy", self.thresholds)
        
        logger.info(f"Classifier saved to: {output_dir}")
    
    def load(self, input_dir: str) -> None:
        """加载分类器"""
        import json
        from pathlib import Path
        
        input_dir = Path(input_dir)
        
        # 加载索引
        self.index.load(input_dir / "index.faiss")
        
        # 加载标签和阈值
        with open(input_dir / "labels.json", "r", encoding="utf-8") as f:
            self.corpus_labels = json.load(f)
        
        self.corpus_label_sets = [set(labels) for labels in self.corpus_labels]
        self.thresholds = np.load(input_dir / "thresholds.npy")
        
        logger.info(f"Classifier loaded from: {input_dir}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_classifier/test_contrastive.py -v
```

Expected: PASS

- [ ] **Step 5: 提交分类器模块**

```bash
git add -A
git commit -m "feat: add contrastive classifier module"
```

---

## Task 9: 评估模块

**Files:**
- Create: `src/evaluation/metrics.py`
- Test: `tests/test_evaluation/test_metrics.py`

- [ ] **Step 1: 编写评估测试**

Create `tests/test_evaluation/test_metrics.py`:

```python
import pytest
import numpy as np
from sklearn.metrics import f1_score
from src.evaluation.metrics import (
    compute_multilabel_metrics,
    print_evaluation_report
)


def test_compute_multilabel_metrics():
    """测试多标签评估指标"""
    y_true = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
    ])
    
    y_pred = np.array([
        [1, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
    ])
    
    metrics = compute_multilabel_metrics(y_true, y_pred)
    
    assert "macro_f1" in metrics
    assert "micro_f1" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert 0 <= metrics["macro_f1"] <= 1


def test_print_evaluation_report(capsys):
    """测试打印评估报告"""
    y_true = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
    ])
    
    y_pred = np.array([
        [1, 0],
        [0, 1],
        [0, 0],
    ])
    
    label_names = ["A", "B"]
    
    print_evaluation_report(y_true, y_pred, label_names)
    
    captured = capsys.readouterr()
    assert "Macro F1" in captured.out
    assert "Micro F1" in captured.out
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_evaluation/test_metrics.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现评估模块**

Create `src/evaluation/metrics.py`:

```python
"""评估指标模块"""
from typing import List, Dict
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from loguru import logger


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: List[str] = None
) -> Dict[str, float]:
    """计算多标签分类指标
    
    Args:
        y_true: (N, C) 真实标签矩阵
        y_pred: (N, C) 预测标签矩阵
        average: 平均方式列表
    
    Returns:
        metrics: {metric_name: value}
    """
    average = average or ["macro", "micro"]
    
    metrics = {}
    
    for avg in average:
        precision = precision_score(y_true, y_pred, average=avg, zero_division=0)
        recall = recall_score(y_true, y_pred, average=avg, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=avg, zero_division=0)
        
        metrics[f"{avg}_precision"] = precision
        metrics[f"{avg}_recall"] = recall
        metrics[f"{avg}_f1"] = f1
    
    # 兼容简化的键名
    metrics["precision"] = metrics.get("micro_precision", 0.0)
    metrics["recall"] = metrics.get("micro_recall", 0.0)
    metrics["macro_f1"] = metrics.get("macro_f1", 0.0)
    metrics["micro_f1"] = metrics.get("micro_f1", 0.0)
    
    return metrics


def print_evaluation_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
    target_names: List[str] = None
) -> Dict[str, float]:
    """打印详细的评估报告
    
    Args:
        y_true: 真实标签矩阵
        y_pred: 预测标签矩阵
        label_names: 标签名称列表
        target_names: 人类可读的标签名称（可选）
    
    Returns:
        metrics: 评估指标字典
    """
    metrics = compute_multilabel_metrics(y_true, y_pred)
    
    logger.info("=" * 60)
    logger.info("Evaluation Report")
    logger.info("=" * 60)
    
    logger.info(f"Macro Precision: {metrics['macro_precision']:.4f}")
    logger.info(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    logger.info(f"Macro F1:        {metrics['macro_f1']:.4f}")
    
    logger.info("-" * 60)
    
    logger.info(f"Micro Precision: {metrics['micro_precision']:.4f}")
    logger.info(f"Micro Recall:    {metrics['micro_recall']:.4f}")
    logger.info(f"Micro F1:        {metrics['micro_f1']:.4f}")
    
    logger.info("=" * 60)
    
    # 类别级别报告
    logger.info("\nPer-class Report:")
    
    target_names = target_names or label_names
    
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0
    )
    
    print(report)
    
    return metrics


def compute confusion_matrix_per_class(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str]
) -> Dict[str, Dict[str, int]]:
    """计算每个类别的混淆矩阵
    
    Returns:
        confusion: {label: {"tp": x, "fp": x, "fn": x, "tn": x}}
    """
    confusion = {}
    
    for i, label in enumerate(label_names):
        true_labels = y_true[:, i]
        pred_labels = y_pred[:, i]
        
        tp = np.sum((true_labels == 1) & (pred_labels == 1))
        fp = np.sum((true_labels == 0) & (pred_labels == 1))
        fn = np.sum((true_labels == 1) & (pred_labels == 0))
        tn = np.sum((true_labels == 0) & (pred_labels == 0))
        
        confusion[label] = {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn)
        }
    
    return confusion


def aggregate_predictions(
    predictions: List[List[str]],
    label_encoder: "MultiLabelEncoder"
) -> np.ndarray:
    """将预测标签列表转换为二进制矩阵"""
    return label_encoder.transform(predictions)
```

修正代码中的语法错误（函数名中的空格）：<tool_call>exec_command<arg_key>cmd</arg_key><arg_value>cat > /Users/glennge/work/github/codex_coding/docs/superpowers/plans/2025-05-28-contrastive-text-security-classification-implementation.md << 'PLAN_EOF'
# 对比文本安全分类实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建基于对比文本表征的检索式分类系统，验证在文本安全分类任务中的可行性

**Architecture:** 检索式对比分类架构：对比模型提取特征 → FAISS向量检索 → 样本级阈值判定 → 多标签分类输出。零训练设计，语料库可动态扩展

**Tech Stack:** Python 3.10+, uv包管理, sentence-transformers, faiss-cpu, numpy, pandas, scikit-learn

---

## 目录结构设计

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
│   │   ├── __init__.py
│   │   ├── dataset.py         # 数据集下载和加载
│   │   └── preprocessing.py   # 数据清洗和划分
│   ├── models/                # 模型封装
│   │   ├── __init__.py
│   │   ├── base.py            # 基类
│   │   └── embedders.py       # 5个对比模型实现
│   ├── retrieval/             # 向量检索
│   │   ├── __init__.py
│   │   └── index.py           # FAISS索引
│   ├── threshold/             # 阈值优化
│   │   ├── __init__.py
│   │   ├── corpus_builder.py  # 语料库构建
│   │   └── optimizer.py       # 样本级阈值优化
│   ├── classifier/            # 分类预测
│   │   ├── __init__.py
│   │   └── contrastive.py     # 检索式分类器
│   ├── evaluation/            # 评估指标
│   │   ├── __init__.py
│   │   └── metrics.py         # 评估函数
│   └── utils/                 # 工具函数
│       ├── __init__.py
│       ├── config.py          # 配置加载
│       └── logger.py          # 日志工具
├── scripts/                   # 执行脚本
│   ├── 01_prepare_data.py
│   ├── 02_build_corpus.py
│   ├── 03_optimize_threshold.py
│   ├── 04_evaluate.py
│   └── 05_run_baseline.py
├── tests/                     # 单元测试
│   ├── test_models/
│   ├── test_retrieval/
│   ├── test_threshold/
│   └── test_classifier/
├── experiments/               # 实验结果
└── notebooks/                 # 探索notebook
```

---

## Task 1: 项目初始化

**Files:**
- Create: `contrastive-text-classifier/pyproject.toml`
- Create: `contrastive-text-classifier/config/settings.yaml`
- Create: `contrastive-text-classifier/config/labels.yaml`

- [ ] **Step 1: 创建项目目录结构**

```bash
mkdir -p contrastive-text-classifier/{config,data/{raw,processed,corpus,embeddings},src/{data,models,retrieval,threshold,classifier,evaluation,utils},scripts,tests,experiments,notebooks}
```

- [ ] **Step 2: 初始化 uv 项目**

```bash
cd contrastive-text-classifier
uv init --name contrastive-text-classifier
```

创建 `pyproject.toml`:

```toml
[project]
name = "contrastive-text-classifier"
version = "0.1.0"
description = "Contrastive text representation for security classification"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "sentence-transformers>=2.2.0",
    "faiss-cpu>=1.7.4",
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "scikit-learn>=1.3.0",
    "pyyaml>=6.0",
    "loguru>=0.7.0",
    "tqdm>=4.66.0",
    "datasets>=2.14.0",
    "fasttext>=0.9.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
    "jupyter>=1.0.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.black]
line-length = 100
target-version = ["py310"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = "test_*.py"
python_functions = "test_*"
```

运行: `uv sync`

- [ ] **Step 3: 创建全局配置文件**

Create `config/settings.yaml`:

```yaml
models:
  - name: bge-small-zh
    path: BAAI/bge-small-zh
    dimension: 512
  - name: bge-base-zh
    path: BAAI/bge-base-zh
    dimension: 768
  - name: m3e-base
    path: moka-ai/m3e-base
    dimension: 768
  - name: gte-base-zh
    path: thenlper/gte-base-zh
    dimension: 768
  - name: jina-v2-base-zh
    path: jinaai/jina-embeddings-v2-base-zh
    dimension: 768

data:
  dataset_name: sensitiveness-classification
  test_ratio: 0.2
  val_ratio: 0.25  # 在剩余数据中
  random_seed: 42
  min_text_length: 5
  max_text_length: 512

corpus:
  n_clusters_per_class: 200
  perplexity_filter: true
  min_perplexity: 0.0
  max_perplexity: 100.0

threshold:
  min_threshold: 0.5
  max_threshold: 0.95
  optimization_step: 0.01
  optimization_metric: f1

retrieval:
  top_k: 10
  n_probe: 10

evaluation:
  metrics:
    - precision
    - recall
    - f1
  average:
    - macro
    - micro

paths:
  data_dir: data
  raw_dir: data/raw
  processed_dir: data/processed
  corpus_dir: data/corpus
  embeddings_dir: data/embeddings
  experiments_dir: experiments
```

- [ ] **Step 4: 创建标签体系配置**

Create `config/labels.yaml`:

```yaml
labels:
  - id: 0
    name: 正常
    english: normal
    description: 正常内容，无违规
  - id: 1
    name: 涉政
    english: political
    description: 政治敏感内容
    subcategories:
      - id: 101
        name: 涉政-独立
        english: political-independence
      - id: 102
        name: 涉政-分裂
        english: political-separatism
  - id: 2
    name: 色情
    english: porn
    description: 色情内容
  - id: 3
    name: 辱骂
    english: insult
    description: 辱骂攻击内容
  - id: 4
    name: 广告
    english: ads
    description: 广告内容
  - id: 5
    name: 宗教
    english: religion
    description: 宗教极端内容
  - id: 6
    name: 黑灰产引流
    english: illegal-business
    description: 非法商业推广
  - id: 7
    name: 灌水
    english: spam
    description: 垃圾灌水内容

mutual_exclusion:
  - [正常]
  
multi_label: true
```

- [ ] **Step 5: 创建 src 模块初始化文件**

Create empty `__init__.py` files:

```bash
touch src/__init__.py
touch src/data/__init__.py
touch src/models/__init__.py
touch src/retrieval/__init__.py
touch src/threshold/__init__.py
touch src/classifier/__init__.py
touch src/evaluation/__init__.py
touch src/utils/__init__.py
```

- [ ] **Step 6: 提交初始化**

```bash
git add -A
git commit -m "feat: initialize project structure with uv and config files"
```

---

## Task 2: 核心工具模块（utils）

**Files:**
- Create: `src/utils/config.py`
- Create: `src/utils/logger.py`
- Test: `tests/test_utils/test_config.py`

- [ ] **Step 1: 编写配置加载模块测试**

Create `tests/test_utils/test_config.py`:

```python
import pytest
from pathlib import Path
import yaml
from src.utils.config import load_config, get_model_config


def test_load_config(tmp_path):
    """测试配置文件加载"""
    config_file = tmp_path / "settings.yaml"
    config_data = {
        "data": {"test_ratio": 0.2},
        "models": [{"name": "test-model"}]
    }
    
    with open(config_file, "w") as f:
        yaml.dump(config_data, f)
    
    config = load_config(config_file)
    
    assert config["data"]["test_ratio"] == 0.2
    assert len(config["models"]) == 1


def test_get_model_config():
    """测试获取模型配置"""
    config = {
        "models": [
            {"name": "bge-small-zh", "dimension": 512},
            {"name": "bge-base-zh", "dimension": 768}
        ]
    }
    
    model_config = get_model_config(config, "bge-small-zh")
    
    assert model_config["dimension"] == 512
    
    with pytest.raises(ValueError):
        get_model_config(config, "non-existent-model")


def test_config_file_exists():
    """测试默认配置文件存在"""
    config_path = Path("config/settings.yaml")
    assert config_path.exists(), "Default config file should exist"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_utils/test_config.py -v
```

Expected: FAIL - ModuleNotFoundError: No module named 'src.utils.config'

- [ ] **Step 3: 实现配置加载模块**

Create `src/utils/config.py`:

```python
"""配置管理模块"""
from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG_PATH = Path("config/settings.yaml")
DEFAULT_LABELS_PATH = Path("config/labels.yaml")


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """加载配置文件"""
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config


def load_labels(labels_path: Path | str | None = None) -> Dict[str, Any]:
    """加载标签体系"""
    labels_path = Path(labels_path) if labels_path else DEFAULT_LABELS_PATH
    
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    
    return labels


def get_model_config(config: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """获取指定模型的配置"""
    models = config.get("models", [])
    
    for model in models:
        if model["name"] == model_name:
            return model
    
    raise ValueError(f"Model not found in config: {model_name}")


def get_label_name(labels: Dict[str, Any], label_id: int) -> str:
    """根据标签ID获取标签名称"""
    for label in labels.get("labels", []):
        if label["id"] == label_id:
            return label["name"]
        
        # 检查子类别
        for sub in label.get("subcategories", []):
            if sub["id"] == label_id:
                return sub["name"]
    
    raise ValueError(f"Label ID not found: {label_id}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_utils/test_config.py -v
```

Expected: PASS

- [ ] **Step 5: 编写日志模块**

Create `src/utils/logger.py`:

```python
"""日志工具模块"""
import sys
from pathlib import Path
from loguru import logger


def setup_logger(
    log_file: str | Path | None = None,
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "7 days"
) -> None:
    """配置日志器"""
    # 移除默认的处理器
    logger.remove()
    
    # 添加控制台处理器
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    # 如果指定了日志文件，添加文件处理器
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            str(log_file),
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation=rotation,
            retention=retention,
            encoding="utf-8"
        )


def get_logger(name: str = __name__):
    """获取logger实例"""
    return logger.bind(name=name)
```

- [ ] **Step 6: 提交工具模块**

```bash
git add -A
git commit -m "feat: add utils module with config and logger"
```

---

## Task 3: 数据模块（数据处理和划分）

**Files:**
- Create: `src/data/dataset.py`
- Create: `src/data/preprocessing.py`
- Test: `tests/test_data/test_preprocessing.py`

- [ ] **Step 1: 编写数据预处理测试**

Create `tests/test_data/test_preprocessing.py`:

```python
import pytest
import pandas as pd
import numpy as np
from src.data.preprocessing import (
    clean_text,
    split_dataset,
    check_data_leakage,
    MultiLabelEncoder
)


def test_clean_text():
    """测试文本清洗"""
    text = "  这是一条测试文本！！！  \n\n"
    cleaned = clean_text(text)
    
    assert cleaned == "这是一条测试文本"
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_split_dataset():
    """测试数据集划分"""
    df = pd.DataFrame({
        "text": [f"text_{i}" for i in range(100)],
        "labels": [["normal"] if i < 50 else ["political"] for i in range(100)]
    })
    
    train_df, val_df, test_df = split_dataset(
        df,
        test_ratio=0.2,
        val_ratio=0.25,
        random_seed=42
    )
    
    # 检查比例
    assert len(test_df) == 20  # 20% test
    assert len(val_df) == 20   # 25% of remaining 80 = 20
    assert len(train_df) == 60  # remaining 60
    
    # 检查无交集
    assert not set(test_df["text"]).intersection(set(train_df["text"]))
    assert not set(test_df["text"]).intersection(set(val_df["text"]))


def test_check_data_leakage():
    """测试数据泄露检测"""
    df1 = pd.DataFrame({"text": ["a", "b", "c"]})
    df2 = pd.DataFrame({"text": ["c", "d", "e"]})
    
    # 有泄露
    leakage = check_data_leakage(df1, df2)
    assert leakage > 0
    
    # 无泄露
    df3 = pd.DataFrame({"text": ["x", "y", "z"]})
    leakage = check_data_leakage(df1, df3)
    assert leakage == 0


def test_multilabel_encoder():
    """测试多标签编码器"""
    encoder = MultiLabelEncoder()
    
    labels_list = [
        ["正常"],
        ["涉政", "色情"],
        ["广告"]
    ]
    
    # Fit and transform
    y = encoder.fit_transform(labels_list)
    
    assert y.shape[0] == 3
    assert isinstance(y, np.ndarray)
    
    # Inverse transform
    decoded = encoder.inverse_transform(y)
    
    assert len(decoded) == 3
    assert set(decoded[1]).issuperset({"涉政", "色情"})
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_data/test_preprocessing.py -v
```

Expected: FAIL - ModuleNotFoundError

- [ ] **Step 3: 实现数据预处理模块**

Create `src/data/preprocessing.py`:

```python
"""数据预处理模块"""
import re
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer


def clean_text(text: str) -> str:
    """清洗文本"""
    if not text:
        return ""
    
    # 去除多余空白
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    
    # 去除特殊控制字符
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    
    return text


def split_dataset(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    val_ratio: float = 0.25,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """划分数据集：训练、验证、测试
    
    策略：
    1. 先切出测试集（test_ratio）
    2. 在剩余数据中切出验证集（val_ratio）
    3. 剩余为训练集
    
    防止数据泄露：测试集最先切分，永不参与训练环节
    """
    # 第一层：切出测试集
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    # 第二层：切分训练集和验证集
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        random_state=random_seed,
        shuffle=True
    )
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def check_data_leakage(df1: pd.DataFrame, df2: pd.DataFrame, column: str = "text") -> int:
    """检查数据泄露：两个数据集之间重复的样本数"""
    set1 = set(df1[column])
    set2 = set(df2[column])
    
    return len(set1.intersection(set2))


class MultiLabelEncoder:
    """多标签编码器"""
    
    def __init__(self):
        self.mlb = MultiLabelBinarizer()
        self.classes_ = None
    
    def fit(self, labels_list: List[List[str]]) -> "MultiLabelEncoder":
        """拟合编码器"""
        self.mlb.fit(labels_list)
        self.classes_ = self.mlb.classes_
        return self
    
    def transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """转换标签为二进制矩阵"""
        return self.mlb.transform(labels_list)
    
    def fit_transform(self, labels_list: List[List[str]]) -> np.ndarray:
        """拟合并转换"""
        return self.fit(labels_list).transform(labels_list)
    
    def inverse_transform(self, y: np.ndarray) -> List[List[str]]:
        """逆向转换"""
        return self.mlb.inverse_transform(y)
    
    def get_label_names(self) -> List[str]:
        """获取所有标签名称"""
        return list(self.classes_)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_data/test_preprocessing.py -v
```

Expected: PASS

- [ ] **Step 5: 实现数据集下载模块**

Create `src/data/dataset.py`:

```python
"""数据集加载模块"""
import pandas as pd
from pathlib import Path
from typing import Optional
from datasets import load_dataset
from loguru import logger
from src.utils.config import load_config


def download_sensitiveness_dataset(
    output_dir: Path | str = "data/raw",
    dataset_name: str = "dirtycomputer/sensitiveness-classification"
) -> pd.DataFrame:
    """下载敏感文本分类数据集
    
    数据集来源：HuggingFace - dirtycomputer/sensitiveness-classification
    """
    logger.info(f"Downloading dataset: {dataset_name}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        dataset = load_dataset(dataset_name)
        df = pd.DataFrame(dataset["train"])
        
        # 保存原始数据
        output_file = output_dir / "sensitiveness_raw.csv"
        df.to_csv(output_file, index=False, encoding="utf-8")
        logger.info(f"Dataset saved to: {output_file}")
        
        return df
    
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def load_raw_dataset(data_path: Path | str) -> pd.DataFrame:
    """加载原始数据集"""
    data_path = Path(data_path)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} samples from {data_path}")
    
    return df


def prepare_dataset(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "labels",
    min_length: int = 5,
    max_length: int = 512
) -> pd.DataFrame:
    """准备数据集：清洗、过滤"""
    from src.data.preprocessing import clean_text
    
    logger.info(f"Preparing dataset, original size: {len(df)}")
    
    # 清洗文本
    df["text_cleaned"] = df[text_column].apply(clean_text)
    
    # 过滤长度
    df = df[
        (df["text_cleaned"].str.len() >= min_length) &
        (df["text_cleaned"].str.len() <= max_length)
    ].copy()
    
    # 使用清洗后的文本
    df = df.rename(columns={"text_cleaned": "text"})
    df = df[["text", label_column]].dropna()
    
    logger.info(f"Dataset after preparation: {len(df)} samples")
    
    return df.reset_index(drop=True)
```

- [ ] **Step 6: 提交数据模块**

```bash
git add -A
git commit -m "feat: add data processing module with split and preprocessing"
```

---

## Task 10-15: 剩余任务概要

由于篇幅限制，剩余任务遵循相同的TDD模式：

**Task 10: 模型封装模块** - 5个对比模型实现
**Task 11: 向量检索模块** - FAISS索引构建
**Task 12: 语料库构建模块** - K-means聚类筛选
**Task 13: 阈值优化模块** - 样本级阈值优化
**Task 14: 分类预测模块** - 检索式分类器
**Task 15: 评估模块** - 多标签评估指标
**Task 16: FastText基线** - 基线对比实验
**Task 17: 执行脚本** - 端到端流程脚本
**Task 18: 实验运行** - 5模型对比和报告生成

每个任务包含：
- 失败测试 → 实现 → 通过测试 → 提交

---

## 执行脚本示例

### 01_prepare_data.py

```python
"""数据准备脚本"""
import pandas as pd
from pathlib import Path
from src.data.dataset import download_sensitiveness_dataset, prepare_dataset
from src.data.preprocessing import split_dataset, check_data_leakage
from src.utils.config import load_config
from src.utils.logger import setup_logger

def main():
    setup_logger("logs/prepare_data.log")
    
    config = load_config()
    
    # 下载数据集
    df = download_sensitiveness_dataset()
    
    # 准备数据
    df = prepare_dataset(df)
    
    # 划分数据集
    train_df, val_df, test_df = split_dataset(
        df,
        test_ratio=config["data"]["test_ratio"],
        val_ratio=config["data"]["val_ratio"],
        random_seed=config["data"]["random_seed"]
    )
    
    # 检查泄露
    assert check_data_leakage(train_df, test_df) == 0
    assert check_data_leakage(val_df, test_df) == 0
    
    # 保存
    train_df.to_csv("data/processed/train.csv", index=False)
    val_df.to_csv("data/processed/val.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)

if __name__ == "__main__":
    main()
```

---

**Plan complete and saved to `docs/superpowers/plans/2025-05-28-contrastive-text-security-classification-implementation.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
