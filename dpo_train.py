import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from trl import DPOTrainer, DPOConfig

# 加载DPO数据
def load_dpo_data():
    with open(os.path.join("data", "train", "dpo_data.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 转换为datasets格式
    dataset = Dataset.from_list([
        {
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"]
        }
        for item in data
    ])
    
    return dataset

# 训练函数
def train_dpo():
    # 加载SFT微调后的模型
    sft_model_path = os.path.join("training", "sft_output")
    model = AutoModelForCausalLM.from_pretrained(sft_model_path)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    
    # 加载DPO数据
    dataset = load_dpo_data()
    
    # 配置DPO训练
    dpo_config = DPOConfig(
        output_dir=os.path.join("training", "dpo_output"),
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        save_steps=1000,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=5e-6,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="tensorboard"
    )
    
    # 创建DPO Trainer
    dpo_trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
        beta=0.1  # DPO超参数
    )
    
    # 开始训练
    print("开始DPO训练...")
    dpo_trainer.train()
    
    # 保存模型
    dpo_trainer.save_model(os.path.join("training", "dpo_output"))
    tokenizer.save_pretrained(os.path.join("training", "dpo_output"))
    print("DPO训练完成，模型已保存")

if __name__ == "__main__":
    train_dpo()
