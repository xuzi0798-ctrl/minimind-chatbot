import os
import requests
from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型下载函数
def download_minimind_model():
    model_name = "minimind"
    model_path = os.path.join("model", model_name)
    
    if not os.path.exists(model_path):
        os.makedirs(model_path)
        print(f"创建模型目录: {model_path}")
    
    # 这里假设Minimind模型可以通过Hugging Face下载
    # 实际使用时需要替换为正确的模型名称或下载链接
    try:
        print("正在下载Minimind模型...")
        # 注意：这里使用的是一个示例模型名称，实际需要替换为真实的Minimind模型
        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
        
        # 保存模型到本地
        tokenizer.save_pretrained(model_path)
        model.save_pretrained(model_path)
        print(f"模型下载完成，保存到: {model_path}")
    except Exception as e:
        print(f"模型下载失败: {e}")
        print("请手动下载Minimind模型并放置到model目录")

if __name__ == "__main__":
    download_minimind_model()
