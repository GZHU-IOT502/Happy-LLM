import random
import json
import os
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from tokenizers import decoders,models,pre_tokenizers,trainers,Tokenizer
from tokenizers.normalizers import NFKC
from typing import Generator
from tqdm import tqdm


def read_texts_from_jsonl(file_path: str, n: int) -> Generator[str, None, None]:
    """读取JSONL⽂件并安全提取⽂本数据"""
    no_text = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line_num-no_text > n:
                print(f"Reached max_lines limit of {n}. Stopping data reading.")
                break  # 退出循环
            try:
                data = json.loads(line)
                if 'text' not in data:
                    raise KeyError(f"Missing 'text' field in line {line_num}")
                yield data['text']
            except json.JSONDecodeError:
                print(f"Error decoding JSON in line {line_num}")
                no_text += 1
                continue
            except KeyError as e:
                no_text += 1
                print(e)
                continue

def create_tokenizer_config(save_dir: str) -> None:
    """创建完整的tokenizer配置⽂件"""
    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|im_end|>",
        "unk_token": "<unk>",
        "model_max_length": 1000000000000000019884624838656,
        "clean_up_tokenization_spaces": False,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}"
            "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
            "{% elif message['role'] == 'user' %}"
            "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
            "{% elif message['role'] == 'assistant' %}"
            "<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\n' }}"
            "{% endif %}"
        )
    }

    with open(os.path.join(save_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)

    # 创建special_tokens_map.json
    special_tokens_map = {
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "unk_token": "<unk>",
        "pad_token": "<|im_end|>",
        "additional_special_tokens": ["<s>", "</s>"]
    }

    with open(os.path.join(save_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump(special_tokens_map, f, ensure_ascii=False, indent=4)


def train_tokenizer(data_path: str, save_dir: str, vocab_size: int = 8192) -> None:
    """训练并保存⾃定义tokenizer"""
    os.makedirs(save_dir, exist_ok=True)
    # 初始化tokenizer
    """
    这是训练阶段最核心的执行者。BpeTrainer会驱动BPE模型完成以下任务：

        接收Pre-tokenizer处理过的全部语料（字节序列）。
        
        初始化词汇表为256个基本字节。
        
        循环执行：统计所有相邻字节对的频率，找到最高频的那个（例如，代表't'和'h'的字节对）。
        
        将这个最高频的字节对合并成一个新的子词（token），并加入到词汇表中。
        
        重复第3、4步，直到词汇表达到设定的vocab_size。
    所以，BPE模型在训练阶段的作用就是构建出最终的“词汇表”和“合并规则表”。
    """
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    """
        Normalizer是流水线的第一步，负责**“清理”和“标准化”**原始文本，确保具有相同含义但写法不同的文本在处理前保持一致。NFKC是一种Unicode规范化形式，它会执行以下操作：

        将全角字符转换为半角字符（例如 ＂ -> "）。

        统一兼容字符（例如将罗马数字 Ⅱ 转换为 II）。

        合并连字（例如 ﬁ -> fi）。
        其他常见的Normalizer还包括Lowercase()（转小写）等。
    """
    tokenizer.normalizer = NFKC() # 添加⽂本规范化
    """Pre-tokenizer在规范化之后，对文本进行初步的、粗粒度的切分，将文本流分割成一个个“单词”或“块”，交给核心的Model（BPE）去处理。
    代码中使用的ByteLevel是一个非常特殊且强大的预分词器。它不按空格切分，而是直接将文本字符串解码成一个UTF-8字节序列。
    例如，"hello"会变成代表其UTF-8字节的整数序列。"""
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    tokenizer.decoder = decoders.ByteLevel()
    # 配置特殊token
    special_tokens = [
    "<unk>",
    "<s>",
    "</s>",
    "<|im_start|>",
    "<|im_end|>"
     ]

    # 配置训练器
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=2,  # 提⾼低频词过滤
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    # 训练tokenizer
    print(f"Training tokenizer with data from {data_path}")
    texts = read_texts_from_jsonl(data_path,1000000)
    tokenizer.train_from_iterator(texts, trainer=trainer)

    # 验证特殊token映射
    try:

        assert tokenizer.token_to_id("<unk>") == 0

        assert tokenizer.token_to_id("<s>") == 1
        assert tokenizer.token_to_id("</s>") == 2
        assert tokenizer.token_to_id("<|im_start|>") == 3
        assert tokenizer.token_to_id("<|im_end|>") == 4
    except AssertionError as e:
        print("Special tokens mapping error:", e)
        raise

    # 保存tokenizer⽂件
    tokenizer.save(os.path.join(save_dir, "tokenizer.json"))
    # 创建配置⽂件
    create_tokenizer_config(save_dir)
    print(f"Tokenizer saved to {save_dir}")


def eval_tokenizer(tokenizer_path: str) -> None:
    """评估tokenizer功能"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    # 测试基本属性
    print("\n=== Tokenizer基本信息 ===")
    print(f"Vocab size: {len(tokenizer)}")
    print(f"Special tokens: {tokenizer.all_special_tokens}")
    print(f"Special token IDs: {tokenizer.all_special_ids}")

    # 测试聊天模板
    messages = [
        {"role": "system", "content": "你是一个AI助手。"},
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": "I'm fine, thank you. and you?"},
        {"role": "user", "content": "I'm good too."},
        {"role": "assistant", "content": "That's great to hear!"},
    ]

    print("\n=== 聊天模板测试 ===")
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        # add_generation_prompt=True
    )
    print("Generated prompt:\n", prompt, sep="")

    # 测试编码解码
    print("\n=== 编码解码测试 ===")
    encoded = tokenizer(prompt, truncation=True, max_length=256)
    print(tokenizer('<|im_start|>assistant\n').data['input_ids'])
    decoded = tokenizer.decode(encoded["input_ids"], skip_special_tokens=False)
    print("Decoded text matches original:", decoded == prompt)

    # 测试特殊token处理
    print("\n=== 特殊token处理 ===")
    test_text = "<|im_start|>user\nHello<|im_end|>"
    encoded = tokenizer(test_text).input_ids
    decoded = tokenizer.decode(encoded)
    print(f"Original: {test_text}")
    print(f"Decoded:  {decoded}")
    print("Special tokens preserved:", decoded == test_text)


if __name__ == "__main__":
    data_path = "/data1/chy/LLM/seq-monkey/mobvoi_seq_monkey_general_open_corpus.jsonl"
    save_dir = "/data1/chy/LLM/Tokenizer"
    tokenizer_path = "/data1/chy/LLM/Tokenizer_config"

    # train_tokenizer(data_path, save_dir)
    eval_tokenizer(tokenizer_path)

