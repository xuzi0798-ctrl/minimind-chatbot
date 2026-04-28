import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import Dataset

# 加载数据
def load_sft_data():
    with open(os.path.join("data", "train", "sft_data.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # 转换为datasets格式
    dataset = Dataset.from_list([
        {
            "text": f"### 指令: {item['instruction']}\n### 输入: {item['input']}\n### 输出: {item['output']}"
        }
        for item in data
    ])
    
    return dataset

# 训练函数
def train_sft():
    # 加载模型和分词器
    model_name = os.path.join("model", "minimind")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 配置LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none"
    )
    
    # 创建PEFT模型
    model = get_peft_model(model, lora_config)
    
    # 加载数据
    dataset = load_sft_data()
    
    # 分词函数
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)
    
    # 分词数据
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    
    # 配置训练参数
    training_args = TrainingArguments(
        output_dir=os.path.join("training", "sft_output"),
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        save_steps=1000,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        report_to="tensorboard"
    )
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset
    )
    
    # 开始训练
    print("开始SFT训练...")
    trainer.train()
    
    # 保存模型
    model.save_pretrained(os.path.join("training", "sft_output"))
    tokenizer.save_pretrained(os.path.join("training", "sft_output"))
    print("SFT训练完成，模型已保存")

if __name__ == "__main__":
    train_sft()
