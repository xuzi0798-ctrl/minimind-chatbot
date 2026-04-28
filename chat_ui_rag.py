import os
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

class ModelManager:
    def __init__(self):
        self.models = {
            "int8": None,
            "int4": None
        }
        self.tokenizers = {
            "int8": None,
            "int4": None
        }
        self.current_model = None
        self.current_tokenizer = None
        self.vector_db = None
    
    def load_model(self, model_type):
        model_path = os.path.join("quantization", f"minimind_{model_type}")
        
        if not os.path.exists(model_path):
            return f"模型文件不存在: {model_path}"
        
        if self.models[model_type] is None:
            try:
                self.tokenizers[model_type] = AutoTokenizer.from_pretrained(model_path)
                
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=model_type == "int4",
                    load_in_8bit=model_type == "int8",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16
                )
                
                self.models[model_type] = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
                
            except Exception as e:
                return f"模型加载失败: {e}"
        
        self.current_model = self.models[model_type]
        self.current_tokenizer = self.tokenizers[model_type]
        return f"成功加载 {model_type} 模型"
    
    def load_vector_db(self):
        if self.vector_db is None:
            persist_directory = os.path.join("rag", "chroma_db")
            if os.path.exists(persist_directory):
                try:
                    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                    self.vector_db = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
                    return "成功加载向量数据库"
                except Exception as e:
                    return f"向量数据库加载失败: {e}"
            else:
                return "向量数据库不存在，请先运行 build_rag.py"
        return "向量数据库已加载"

model_manager = ModelManager()

def chat_with_rag(message, history, model_type, use_rag):
    load_result = model_manager.load_model(model_type)
    if "失败" in load_result:
        return load_result, history
    
    if use_rag:
        db_result = model_manager.load_vector_db()
        if "失败" in db_result or "不存在" in db_result:
            return db_result, history
    
    prompt = ""
    for user_msg, bot_msg in history:
        prompt += f"用户: {user_msg}\n助手: {bot_msg}\n"
    prompt += f"用户: {message}\n助手:"
    
    if use_rag and model_manager.vector_db:
        docs = model_manager.vector_db.similarity_search(message, k=3)
        if docs:
            rag_context = "\n".join([doc.page_content for doc in docs])
            prompt = f"参考资料:\n{rag_context}\n\n" + prompt
    
    try:
        inputs = model_manager.current_tokenizer(prompt, return_tensors="pt").to(model_manager.current_model.device)
        outputs = model_manager.current_model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            pad_token_id=model_manager.current_tokenizer.eos_token_id
        )
        response = model_manager.current_tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.replace(prompt, "").strip()
    except Exception as e:
        response = f"生成回答失败: {e}"
    
    history.append((message, response))
    
    return "", history

def create_rag_ui():
    with gr.Blocks(title="Minimind 智能对话系统 (完整RAG)") as demo:
        gr.Markdown("# Minimind 智能对话系统 (完整RAG)")
        gr.Markdown("基于Minimind模型的智能对话系统，集成了完整的RAG功能，使用Chroma向量数据库")
        
        model_type = gr.Dropdown(
            choices=["int8", "int4"],
            label="模型选择",
            value="int8",
            info="选择不同量化精度的模型"
        )
        
        use_rag = gr.Checkbox(
            label="启用RAG",
            value=True,
            info="启用RAG功能以获取更准确的回答"
        )
        
        chatbot = gr.Chatbot()
        msg = gr.Textbox(label="输入消息")
        clear = gr.Button("清空对话")
        
        msg.submit(chat_with_rag, [msg, chatbot, model_type, use_rag], [msg, chatbot])
        clear.click(lambda: None, None, chatbot, queue=False)
    
    return demo

if __name__ == "__main__":
    demo = create_rag_ui()
    demo.launch(share=False, server_name="127.0.0.1", server_port=7862)