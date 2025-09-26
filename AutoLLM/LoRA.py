import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from transformers import Trainer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from Deepspeed_pretrain import ModelArguments,DataTrainingArguments
from dataset.sftdataset import SFTDataset

parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()


# 加载基座模型
tokenizer = AutoTokenizer.from_pretrained(model_args.config_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_args.config_name, trust_remote_code=True
)

peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
        )

model = get_peft_model(model, peft_config)

# 创建数据集和数据加载器
train_ds = SFTDataset('/data1/chy/LLM/train_3.5M_CN/train_3.5M_CN.json', tokenizer, max_length=512)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset= train_ds,
    tokenizer=tokenizer
)
trainer.train()

