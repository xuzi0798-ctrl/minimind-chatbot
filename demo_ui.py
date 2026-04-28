import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from rag.simple_rag import retrieve_relevant_docs, KNOWLEDGE_BASE

def chat_demo(message, history, use_rag):
    if use_rag:
        retrieved_docs = retrieve_relevant_docs(message)
        rag_context = "\n".join(retrieved_docs) if retrieved_docs else ""
        
        if rag_context:
            response = f"📚 检索到相关知识：\n{rag_context[:200]}...\n\n根据知识库，我来回答你的问题：\n\n"
        else:
            response = "根据我的知识，"
    else:
        response = "根据我的知识，"
    
    response += f'"{message}"这个问题涉及到'
    query_lower = message.lower()
    keywords_found = []
    
    for doc in KNOWLEDGE_BASE:
        for keyword in doc["keywords"]:
            if keyword.lower() in query_lower:
                keywords_found.append(keyword)
    
    if keywords_found:
        response += "、".join(keywords_found) + "等概念。"
    else:
        response += "自然语言处理和人工智能相关知识。"
    
    response += "\n\n这个对话系统基于Minimind大语言模型构建，支持：\n• SFT监督微调\n• DPO偏好对齐\n• LoRA参数高效训练\n• INT4/INT8模型量化\n• RAG检索增强"
    
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return "", history

def create_demo_ui():
    with gr.Blocks(title="Minimind 智能对话系统 - 演示版") as demo:
        gr.Markdown("# 🤖 Minimind 智能对话系统")
        gr.Markdown("基于大语言模型的智能对话系统演示")
        
        model_type = gr.Dropdown(
            choices=["int8", "int4"],
            label="模型选择",
            value="int8",
            info="选择不同量化精度的模型"
        )
        
        use_rag = gr.Checkbox(
            label="🧠 启用RAG检索增强",
            value=True,
            info="启用RAG功能以获取更准确的回答"
        )
        
        chatbot = gr.Chatbot(height=500)
        msg = gr.Textbox(label="输入消息", placeholder="输入你的问题，例如：什么是RAG技术？")
        clear = gr.Button("清空对话")
        
        msg.submit(chat_demo, [msg, chatbot, use_rag], [msg, chatbot])
        clear.click(lambda: None, None, chatbot, queue=False)
        
        gr.Markdown("---")
        gr.Markdown("## 📖 项目功能")
        gr.Markdown("""
        - **SFT监督微调**: 使用LoRA技术进行参数高效微调
        - **DPO偏好对齐**: 基于人类偏好数据优化模型
        - **模型量化**: 支持INT4/INT8量化压缩
        - **RAG检索增强**: 结合知识库提供准确回答
        - **Web UI**: 基于Gradio的聊天界面
        """)
    
    return demo

if __name__ == "__main__":
    demo = create_demo_ui()
    demo.launch(share=False, server_name="127.0.0.1", server_port=7870)
