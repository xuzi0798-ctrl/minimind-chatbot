import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 合并LoRA权重与基础模型
def merge_lora_weights():
    # 加载基础模型
    base_model_path = os.path.join("model", "minimind")
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # 加载DPO训练后的LoRA模型
    lora_model_path = os.path.join("training", "dpo_output")
    model = PeftModel.from_pretrained(base_model, lora_model_path)
    
    # 合并权重
    model = model.merge_and_unload()
    
    # 保存合并后的模型
    merged_model_path = os.path.join("model", "minimind_merged")
    model.save_pretrained(merged_model_path)
    tokenizer.save_pretrained(merged_model_path)
    
    print(f"LoRA权重已与基础模型合并，保存到: {merged_model_path}")

if __name__ == "__main__":
    merge_lora_weights()
