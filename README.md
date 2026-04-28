
# 🤖 Minimind 智能对话系统

基于大语言模型（LLM）的智能对话系统，支持全链路微调、对齐、量化推理与本地部署。

## ✨ 功能特性

- **SFT监督微调**：使用LoRA技术进行参数高效微调
- **DPO偏好对齐**：基于人类偏好数据优化模型
- **模型量化**：支持INT4/INT8量化压缩，加速推理
- **RAG检索增强**：结合知识库提供准确回答，缓解幻觉问题
- **Web UI**：基于Gradio的聊天界面，支持模型切换

## 📁 项目结构

```
minimind-chatbot/
├── data/                    # 数据目录
│   └── train/
│       ├── sft_data.json    # 监督微调数据
│       └── dpo_data.json    # DPO偏好数据
├── model/                   # 模型目录（git忽略）
│   ├── minimind/            # 原始预训练模型
│   └── minimind_merged/     # 合并后的模型
├── quantization/            # 量化模块
│   └── quantize_model.py    # 模型量化脚本
├── rag/                     # RAG模块
│   ├── simple_rag.py        # 简化RAG实现（关键词匹配）
│   └── build_rag.py         # 完整Chroma RAG构建
├── training/                # 训练模块
│   ├── sft_train.py         # SFT监督微调
│   ├── dpo_train.py         # DPO偏好优化
│   └── merge_lora.py        # LoRA权重合并
├── ui/                      # UI模块
│   ├── chat_ui.py           # 基础聊天界面
│   ├── chat_ui_simple_rag.py # 简化RAG聊天界面
│   ├── chat_ui_rag.py       # 完整RAG聊天界面
│   └── demo_ui.py           # 演示版界面
├── .gitignore               # Git忽略配置
├── requirements.txt         # 依赖列表
└── README.md                # 项目说明
```

## 🛠️ 环境依赖

### 基础依赖

```bash
# Python版本要求
Python >= 3.8

# 核心依赖
transformers >= 4.35.0
torch >= 2.0.0
peft >= 0.6.0
datasets >= 2.14.0
accelerate >= 0.20.0
bitsandbytes >= 0.41.0
gradio >= 4.0.0
chromadb >= 0.4.0
langchain >= 0.0.300
```

### 可选依赖

```bash
# 用于DPO训练
trl >= 0.7.0

# 用于评估
evaluate >= 0.4.0
```

## 🚀 快速开始

### 1. 安装依赖

```bash
# 克隆仓库
git clone <仓库地址>
cd minimind-chatbot

# 安装依赖
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# 方法1：使用下载脚本
python download_model.py

# 方法2：手动下载
# 将Minimind模型文件放置到 model/minimind/ 目录下
```

### 3. 模型训练

#### 步骤1：SFT监督微调

```bash
python training/sft_train.py
```

#### 步骤2：LoRA权重合并

```bash
python training/merge_lora.py
```

#### 步骤3：DPO偏好对齐

```bash
python training/dpo_train.py
```

### 4. 模型量化

```bash
python quantization/quantize_model.py
```

### 5. 启动聊天界面

```bash
# 基础聊天界面
python ui/chat_ui.py

# RAG增强聊天界面
python ui/chat_ui_simple_rag.py

# 演示版界面（无需预训练模型）
python ui/demo_ui.py
```

### 6. 访问界面

打开浏览器访问：
- 基础版：http://127.0.0.1:7860
- RAG版：http://127.0.0.1:7861
- 演示版：http://127.0.0.1:7865

## 📊 RAG知识库

项目包含18条AI领域知识文档，涵盖：
- 大语言模型（LLM）
- RAG检索增强生成
- 模型量化（INT4/INT8）
- LoRA参数高效微调
- DPO直接偏好优化
- SFT监督微调
- PEFT参数高效微调技术
- PyTorch与Transformers库
- ChatGPT、GPT、BERT、LLaMA等模型介绍
- 幻觉问题、上下文窗口、Token等概念

## 🧪 测试

```bash
# 测试RAG检索功能
python rag/simple_rag.py

# 测试性能
python test/performance_test.py
```

## 📝 数据格式

### SFT数据格式（data/train/sft_data.json）

```json
[
  {
    "instruction": "问题描述",
    "input": "输入上下文（可选）",
    "output": "期望输出"
  }
]
```

### DPO数据格式（data/train/dpo_data.json）

```json
[
  {
    "prompt": "用户问题",
    "chosen": "偏好的回答",
    "rejected": "不偏好的回答"
  }
]
```

## 🔧 配置说明

### LoRA配置（sft_train.py）

```python
lora_config = LoraConfig(
    r=8,                    # 低秩维度
    lora_alpha=16,          # 缩放因子
    target_modules=["q_proj", "v_proj"],  # 目标模块
    lora_dropout=0.1,       # Dropout概率
    bias="none"             # 偏置处理
)
```

### 量化配置（quantize_model.py）

支持INT4和INT8两种量化精度：
- INT4：更高压缩率，更快推理速度
- INT8：更好的性能保持

## 📁 模型下载

由于模型文件较大，未包含在仓库中。请通过以下方式获取：

**Minimind基础模型**：[网盘链接]()

**训练后的模型**：[网盘链接]()

## 📄 许可证

本项目仅供学习和研究使用。

## 🤝 贡献

欢迎提交Issue和Pull Request！

---

*项目基于实验五：基于大语言模型（LLM）的智能体对话系统*
