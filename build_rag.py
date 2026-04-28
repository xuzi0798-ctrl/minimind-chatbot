import os
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

def build_rag_db():
    persist_directory = os.path.join("rag", "chroma_db")
    
    if os.path.exists(persist_directory):
        print(f"向量数据库已存在: {persist_directory}")
        return
    
    print("初始化向量数据库...")
    
    docs = [
        {
            "content": "大语言模型（Large Language Model，LLM）是一种基于深度学习的人工智能模型，通过训练海量文本数据，能够理解和生成人类语言。它可以执行多种任务，如文本生成、问答、翻译、摘要等。大语言模型的典型代表包括GPT系列、BERT、LLaMA等。",
            "source": "llm_intro"
        },
        {
            "content": "RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI技术。它的工作原理是：当用户提出问题时，系统首先从外部知识库中检索相关信息，然后将这些信息与原始问题一起输入到大语言模型中，让模型基于检索到的信息生成更准确、更相关的回答。RAG可以有效缓解大语言模型的知识更新问题和幻觉问题。",
            "source": "rag_intro"
        },
        {
            "content": "模型量化是一种模型压缩技术，通过减少模型参数的精度（例如从32位浮点数减少到8位整数）来减小模型体积和加速推理速度。常见的量化方法包括INT8量化、INT4量化等。量化后的模型在保持接近原始模型性能的同时，能够在资源受限的设备上运行。",
            "source": "quantization_intro"
        },
        {
            "content": "LoRA（Low-Rank Adaptation）是一种参数高效微调技术，通过引入低秩分解矩阵来减少微调所需的参数数量。它的核心思想是在原始模型的权重矩阵旁添加一个低秩分解的适应矩阵，只训练这些低秩矩阵的参数，从而大大减少了微调的计算和存储成本。LoRA特别适用于大语言模型的微调。",
            "source": "lora_intro"
        },
        {
            "content": "DPO（Direct Preference Optimization）是一种基于人类偏好的模型对齐方法。它直接使用人类偏好数据（例如对同一问题的多个回答进行排序）来优化模型，而不需要像RLHF（基于人类反馈的强化学习）那样训练一个奖励模型。DPO的计算成本更低，训练过程更稳定，是一种轻量级的模型对齐技术。",
            "source": "dpo_intro"
        },
        {
            "content": "监督微调（Supervised Fine-Tuning，SFT）是一种机器学习训练方法，使用标注数据来训练模型。在大语言模型领域，SFT通常指使用高质量的指令-响应对来微调预训练模型，使其更好地理解和遵循人类指令。",
            "source": "sft_intro"
        },
        {
            "content": "参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）是一类只更新模型少量参数的微调技术。除了LoRA，常见的PEFT方法还包括Adapter、Prefix Tuning、Prompt Tuning等。这些方法可以在保持模型性能的同时显著降低训练成本。",
            "source": "peft_intro"
        }
    ]
    
    try:
        from langchain.schema import Document
        
        langchain_docs = [Document(page_content=doc["content"], metadata={"source": doc["source"]}) for doc in docs]
        
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        vector_db = Chroma.from_documents(
            documents=langchain_docs,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        
        vector_db.persist()
        print(f"向量数据库构建完成，保存到: {persist_directory}")
        
    except Exception as e:
        print(f"构建向量数据库失败: {e}")
        print("请确保已安装必要的依赖: pip install langchain chromadb sentence-transformers")

if __name__ == "__main__":
    build_rag_db()