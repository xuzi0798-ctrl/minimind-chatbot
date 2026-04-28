import os

KNOWLEDGE_BASE = [
    {
        "content": "大语言模型（Large Language Model，LLM）是一种基于深度学习的人工智能模型，通过训练海量文本数据，能够理解和生成人类语言。它可以执行多种任务，如文本生成、问答、翻译、摘要等。大语言模型的典型代表包括GPT系列、BERT、LLaMA等。",
        "keywords": ["大语言模型", "LLM", "深度学习", "文本生成", "GPT", "BERT", "LLaMA"]
    },
    {
        "content": "RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI技术。它的工作原理是：当用户提出问题时，系统首先从外部知识库中检索相关信息，然后将这些信息与原始问题一起输入到大语言模型中，让模型基于检索到的信息生成更准确、更相关的回答。RAG可以有效缓解大语言模型的知识更新问题和幻觉问题。",
        "keywords": ["RAG", "检索增强生成", "知识库", "幻觉问题", "知识更新"]
    },
    {
        "content": "模型量化是一种模型压缩技术，通过减少模型参数的精度（例如从32位浮点数减少到8位整数）来减小模型体积和加速推理速度。常见的量化方法包括INT8量化、INT4量化等。量化后的模型在保持接近原始模型性能的同时，能够在资源受限的设备上运行。",
        "keywords": ["模型量化", "模型压缩", "INT8", "INT4", "推理速度"]
    },
    {
        "content": "LoRA（Low-Rank Adaptation）是一种参数高效微调技术，通过引入低秩分解矩阵来减少微调所需的参数数量。它的核心思想是在原始模型的权重矩阵旁添加一个低秩分解的适应矩阵，只训练这些低秩矩阵的参数，从而大大减少了微调的计算和存储成本。LoRA特别适用于大语言模型的微调。",
        "keywords": ["LoRA", "低秩适应", "参数高效", "微调", "大语言模型"]
    },
    {
        "content": "DPO（Direct Preference Optimization）是一种基于人类偏好的模型对齐方法。它直接使用人类偏好数据（例如对同一问题的多个回答进行排序）来优化模型，而不需要像RLHF（基于人类反馈的强化学习）那样训练一个奖励模型。DPO的计算成本更低，训练过程更稳定，是一种轻量级的模型对齐技术。",
        "keywords": ["DPO", "直接偏好优化", "人类偏好", "模型对齐", "RLHF"]
    },
    {
        "content": "监督微调（Supervised Fine-Tuning，SFT）是一种机器学习训练方法，使用标注数据来训练模型。在大语言模型领域，SFT通常指使用高质量的指令-响应对来微调预训练模型，使其更好地理解和遵循人类指令。",
        "keywords": ["监督微调", "SFT", "指令微调", "标注数据", "预训练"]
    },
    {
        "content": "参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）是一类只更新模型少量参数的微调技术。除了LoRA，常见的PEFT方法还包括Adapter、Prefix Tuning、Prompt Tuning等。这些方法可以在保持模型性能的同时显著降低训练成本。",
        "keywords": ["参数高效微调", "PEFT", "Adapter", "Prefix Tuning", "Prompt Tuning"]
    },
    {
        "content": "PyTorch是一个开源的机器学习框架，由Meta公司开发。它提供了灵活的张量计算和自动微分功能，是深度学习研究和生产部署的首选框架之一。PyTorch支持动态计算图，使得模型开发和调试更加直观。",
        "keywords": ["PyTorch", "机器学习框架", "深度学习", "张量计算", "自动微分"]
    },
    {
        "content": "Transformers是Hugging Face开发的一个开源库，提供了大量预训练的Transformer模型。它支持多种自然语言处理任务，包括文本分类、问答、摘要、翻译等。Transformers库简化了大语言模型的使用和微调流程。",
        "keywords": ["Transformers", "Hugging Face", "预训练模型", "Transformer", "NLP"]
    },
    {
        "content": "ChatGPT是OpenAI开发的一个基于GPT系列模型的对话系统。它能够理解和生成人类语言，支持多种任务，包括问答、写作、编程等。ChatGPT是目前最流行的AI聊天机器人之一。",
        "keywords": ["ChatGPT", "OpenAI", "GPT", "对话系统", "AI聊天机器人"]
    },
    {
        "content": "GPT（Generative Pre-trained Transformer）是OpenAI开发的一系列大语言模型。GPT模型采用Transformer架构，通过预训练和微调可以执行多种自然语言处理任务。GPT-3和GPT-4是其中最著名的版本。",
        "keywords": ["GPT", "OpenAI", "Transformer", "预训练", "自然语言处理"]
    },
    {
        "content": "BERT（Bidirectional Encoder Representations from Transformers）是Google开发的一个预训练语言模型。与GPT不同，BERT采用双向Transformer架构，在预训练时同时考虑上下文的左右两侧。BERT在多种NLP任务上取得了state-of-the-art的结果。",
        "keywords": ["BERT", "Google", "Transformer", "预训练", "双向"]
    },
    {
        "content": "LLaMA（Large Language Model Meta AI）是Meta公司开发的一系列开源大语言模型。LLaMA模型在多种NLP任务上表现出色，并且可以在普通硬件上运行。LLaMA的开源性质促进了大语言模型的研究和应用。",
        "keywords": ["LLaMA", "Meta", "开源", "大语言模型", "NLP"]
    },
    {
        "content": "幻觉（Hallucination）是指AI模型生成的内容看起来合理但实际上是虚假或不准确的。这是大语言模型的一个常见问题，特别是在回答事实性问题时。RAG技术是缓解幻觉问题的有效方法之一。",
        "keywords": ["幻觉", "Hallucination", "虚假信息", "RAG", "事实性"]
    },
    {
        "content": "上下文窗口（Context Window）是指大语言模型能够处理的最大文本长度。不同模型的上下文窗口大小不同，例如GPT-3的上下文窗口为2048个token，GPT-4支持更大的上下文窗口。较大的上下文窗口允许模型处理更长的对话历史和文档。",
        "keywords": ["上下文窗口", "Context Window", "token", "文本长度", "对话历史"]
    },
    {
        "content": "Token是大语言模型处理文本的基本单位。一个token通常对应一个词或词的一部分。例如，\"unhappiness\"可能被分解为三个token：\"un\", \"happiness\"。模型的上下文窗口大小通常以token数量来衡量。",
        "keywords": ["Token", "分词", "文本处理", "上下文窗口", "GPT"]
    },
    {
        "content": "注意力机制（Attention Mechanism）是Transformer架构的核心组件。它允许模型在处理每个位置时关注输入序列的其他位置。自注意力机制（Self-Attention）使得模型能够捕捉输入序列内部的依赖关系。",
        "keywords": ["注意力机制", "Attention", "Transformer", "自注意力", "依赖关系"]
    },
    {
        "content": "Transformer是一种基于自注意力机制的深度学习架构，由Google在2017年提出。它已经成为自然语言处理领域的标准架构，被广泛应用于各种NLP任务，包括机器翻译、文本生成、问答等。",
        "keywords": ["Transformer", "自注意力", "深度学习", "NLP", "架构"]
    }
]

def retrieve_relevant_docs(query, top_k=3):
    query_lower = query.lower()
    
    doc_scores = []
    for i, doc in enumerate(KNOWLEDGE_BASE):
        score = 0
        for keyword in doc["keywords"]:
            if keyword.lower() in query_lower:
                score += 1
        for word in query_lower.split():
            if word in doc["content"].lower():
                score += 0.5
        doc_scores.append((score, doc["content"]))
    
    doc_scores.sort(reverse=True, key=lambda x: x[0])
    return [doc for score, doc in doc_scores[:top_k] if score > 0]

def test_retrieval():
    test_queries = ["什么是RAG技术？", "什么是大语言模型？", "模型量化有什么作用？"]
    
    for query in test_queries:
        print(f"查询: {query}")
        results = retrieve_relevant_docs(query)
        print(f"检索结果: {len(results)} 个相关文档")
        for i, doc in enumerate(results):
            print(f"{i+1}. {doc[:100]}...")
        print("=" * 50)

if __name__ == "__main__":
    test_retrieval()