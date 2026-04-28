import json
import os

# 准备SFT训练数据
def prepare_sft_data():
    sft_data = [
        {
            "instruction": "你是一个专业的AI助手，擅长回答关于人工智能的问题。",
            "input": "什么是大语言模型？",
            "output": "大语言模型（Large Language Model，LLM）是一种基于深度学习的人工智能模型，通过训练海量文本数据，能够理解和生成人类语言。它可以执行多种任务，如文本生成、问答、翻译、摘要等。大语言模型的典型代表包括GPT系列、BERT、LLaMA等。"
        },
        {
            "instruction": "你是一个专业的AI助手，擅长回答关于人工智能的问题。",
            "input": "什么是RAG技术？",
            "output": "RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI技术。它的工作原理是：当用户提出问题时，系统首先从外部知识库中检索相关信息，然后将这些信息与原始问题一起输入到大语言模型中，让模型基于检索到的信息生成更准确、更相关的回答。RAG可以有效缓解大语言模型的知识更新问题和幻觉问题。"
        },
        {
            "instruction": "你是一个专业的AI助手，擅长回答关于人工智能的问题。",
            "input": "什么是模型量化？",
            "output": "模型量化是一种模型压缩技术，通过减少模型参数的精度（例如从32位浮点数减少到8位整数）来减小模型体积和加速推理速度。常见的量化方法包括INT8量化、INT4量化等。量化后的模型在保持接近原始模型性能的同时，能够在资源受限的设备上运行。"
        },
        {
            "instruction": "你是一个专业的AI助手，擅长回答关于人工智能的问题。",
            "input": "什么是LoRA？",
            "output": "LoRA（Low-Rank Adaptation）是一种参数高效微调技术，通过引入低秩分解矩阵来减少微调所需的参数数量。它的核心思想是在原始模型的权重矩阵旁添加一个低秩分解的适应矩阵，只训练这些低秩矩阵的参数，从而大大减少了微调的计算和存储成本。LoRA特别适用于大语言模型的微调。"
        },
        {
            "instruction": "你是一个专业的AI助手，擅长回答关于人工智能的问题。",
            "input": "什么是DPO？",
            "output": "DPO（Direct Preference Optimization）是一种基于人类偏好的模型对齐方法。它直接使用人类偏好数据（例如对同一问题的多个回答进行排序）来优化模型，而不需要像RLHF（基于人类反馈的强化学习）那样训练一个奖励模型。DPO的计算成本更低，训练过程更稳定，是一种轻量级的模型对齐技术。"
        }
    ]
    
    output_path = os.path.join("data", "train", "sft_data.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sft_data, f, ensure_ascii=False, indent=2)
    
    print(f"SFT训练数据已保存到: {output_path}")

# 准备DPO训练数据
def prepare_dpo_data():
    dpo_data = [
        {
            "prompt": "什么是大语言模型？",
            "chosen": "大语言模型（Large Language Model，LLM）是一种基于深度学习的人工智能模型，通过训练海量文本数据，能够理解和生成人类语言。它可以执行多种任务，如文本生成、问答、翻译、摘要等。大语言模型的典型代表包括GPT系列、BERT、LLaMA等。",
            "rejected": "大语言模型就是一个很大的模型，能说很多话，好像很厉害的样子。"
        },
        {
            "prompt": "什么是RAG技术？",
            "chosen": "RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI技术。它的工作原理是：当用户提出问题时，系统首先从外部知识库中检索相关信息，然后将这些信息与原始问题一起输入到大语言模型中，让模型基于检索到的信息生成更准确、更相关的回答。RAG可以有效缓解大语言模型的知识更新问题和幻觉问题。",
            "rejected": "RAG就是一种技术，好像能让模型更聪明，具体怎么工作我也不太清楚。"
        },
        {
            "prompt": "什么是模型量化？",
            "chosen": "模型量化是一种模型压缩技术，通过减少模型参数的精度（例如从32位浮点数减少到8位整数）来减小模型体积和加速推理速度。常见的量化方法包括INT8量化、INT4量化等。量化后的模型在保持接近原始模型性能的同时，能够在资源受限的设备上运行。",
            "rejected": "模型量化就是把模型变小，让它跑得更快，其他我就不知道了。"
        }
    ]
    
    output_path = os.path.join("data", "train", "dpo_data.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dpo_data, f, ensure_ascii=False, indent=2)
    
    print(f"DPO训练数据已保存到: {output_path}")

if __name__ == "__main__":
    prepare_sft_data()
    prepare_dpo_data()
