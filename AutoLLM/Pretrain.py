# 加载预训练数据
from datasets import load_dataset
# 使用 transforemrs 的 Config 类进行加载
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, default_data_collator
# 预训练一般将文本拼接成固定长度的文本段
from itertools import chain
from torchdata.nodes import IterableWrapper

def group_texts(examples,block_size=2048):
    # 将文本段拼接起来
    concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
    # 计算拼起来的整体长度
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # 如果长度太长，进行分块
    if total_length >= block_size:
        total_length = (total_length // block_size) * block_size
    # 按 block_size 进行切分
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated_examples.items()
    }
    # CLM 任务，labels 和 input 是相同的
    result["labels"] = result["input_ids"].copy()
    return result

# 对数据集进行 tokenize
def tokenize_function(examples):
    # 使用预先加载的 tokenizer 进行分词
    output = tokenizer([item for item in examples["text"]])
    return output


if __name__ == '__main__':
    # 下载参数的本地路径
    model_path = "/data1/chy/LLM/Model_save/Qwen2.5/"
    #这个config时模型定义好的参数设置
    config = AutoConfig.from_pretrained(model_path)

    #初始化一个从零开始的模型
    model = AutoModelForCausalLM.from_config(config,trust_remote_code=True)

    #这里是加载一个预训练好的CausalLM模型
    #model = AutoModelForCausalLM.from_pretrained(model_name_or_path,trust_remote_code=True)

    #加载一个训练好的tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 预训练数据集处理
    ds = load_dataset('json', data_files='/data1/chy/LLM/seq-monkey/mobvoi_seq_monkey_general_open_corpus.jsonl')
    # 查看特征
    column_names = list(ds["train"].features)
    # 批量处理
    tokenized_datasets = ds.map(
        tokenize_function,
        batched=True,
        num_proc=10,
        remove_columns=column_names,
        load_from_cache_file=True,
        desc="Running tokenizer on dataset",
    )

    block_size = 2048

    # 批量处理
    lm_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
        num_proc=10,
        load_from_cache_file=True,
        desc=f"Grouping texts in chunks of {block_size}",
        batch_size=40000,
    )
    train_dataset = lm_datasets["train"]

    training_args = TrainingArguments(
        output_dir="/data1/chy/LLM/AutoLLM/pretrained_model/",  # 训练参数输出路径
        per_device_train_batch_size=4,  # 训练的 batch_size
        gradient_accumulation_steps=4,  # 梯度累计步数，实际 bs = 设置的 bs * 累计步数
        logging_steps=10,  # 打印 loss 的步数间隔
        max_steps=270833,
        #num_train_epochs=1,  # 训练的 epoch 数
        save_steps=100,  # 保存模型参数的步数间隔
        learning_rate=1e-4,  # 学习率
        gradient_checkpointing=True  # 开启梯度检查点
    )

    # 训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        # train_dataset=IterableWrapper(train_dataset),
        train_dataset=train_dataset,
        eval_dataset=None,
        tokenizer=tokenizer,
        # 默认为 MLM 的 collator，使用 CLM 的 collater
        data_collator=default_data_collator
    )
    trainer.train()



