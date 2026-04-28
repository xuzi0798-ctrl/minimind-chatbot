import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def quantize_model():
    merged_model_path = os.path.join("model", "minimind_merged")
    
    if not os.path.exists(merged_model_path):
        print(f"合并后的模型不存在: {merged_model_path}")
        print("请先运行 merge_lora.py 合并模型")
        return
    
    print("加载合并后的模型...")
    tokenizer = AutoTokenizer.from_pretrained(merged_model_path)
    
    quantization_configs = [
        {"name": "int8", "bits": 8, "desc": "8-bit quantization"},
        {"name": "int4", "bits": 4, "desc": "4-bit quantization"}
    ]
    
    for config in quantization_configs:
        print(f"\n正在进行{config['desc']}...")
        
        output_path = os.path.join("quantization", f"minimind_{config['name']}")
        
        if os.path.exists(output_path):
            print(f"输出目录已存在: {output_path}")
            continue
        
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=config['bits'] == 4,
                load_in_8bit=config['bits'] == 8,
                bnb_4bit_use_double_quant=config['bits'] == 4,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if config['bits'] == 4 else None
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                merged_model_path,
                quantization_config=bnb_config,
                device_map="auto"
            )
            
            model.save_pretrained(output_path)
            tokenizer.save_pretrained(output_path)
            print(f"量化模型已保存到: {output_path}")
            
        except Exception as e:
            print(f"量化失败: {e}")
            print(f"请确保已安装 bitsandbytes 库: pip install bitsandbytes")

def test_inference_speed():
    test_prompts = [
        "什么是大语言模型？",
        "什么是RAG技术？",
        "什么是模型量化？"
    ]
    
    quantized_models = [
        os.path.join("quantization", "minimind_int8"),
        os.path.join("quantization", "minimind_int4")
    ]
    
    for model_path in quantized_models:
        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            continue
        
        print(f"\n测试模型: {model_path}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit="int4" in model_path,
                load_in_8bit="int8" in model_path,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto"
            )
            
            total_time = 0
            total_tokens = 0
            
            for prompt in test_prompts:
                start_time = time.time()
                
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7
                )
                
                end_time = time.time()
                inference_time = end_time - start_time
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                tokens_generated = len(response.split())
                
                total_time += inference_time
                total_tokens += tokens_generated
                
                print(f"问题: {prompt}")
                print(f"回答: {response[:50]}...")
                print(f"推理时间: {inference_time:.2f}秒")
                print(f"生成词数: {tokens_generated}")
                print("=" * 50)
            
            avg_time_per_token = total_time / total_tokens if total_tokens > 0 else 0
            print(f"平均每词推理时间: {avg_time_per_token:.4f}秒")
            
        except Exception as e:
            print(f"测试失败: {e}")

if __name__ == "__main__":
    quantize_model()
    test_inference_speed()