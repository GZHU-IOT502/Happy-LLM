from typing import Optional
import transformers
from transformers import PreTrainedModel
import math
from .ModelConfig import ModelConfig
import torch.nn as nn
import torch
from .RMSNorm import RMSNorm
from .DecoderLayer import DecoderLayer
import torch.nn.functional as F


class Decoder(PreTrainedModel):
    config_class = ModelConfig  # 配置类

    def precompute_freqs_cis(self, dim: int, end: int, theta: float = 10000.0):
        # torch.arange(0, dim, 2)[: (dim // 2)].float()⽣成了⼀个从0开始，步⻓为2的序列，⻓度为dim的⼀半
        # 然后每个元素除以dim，再取theta的倒数，得到频率
        position_elements = torch.arange(0, dim, 2)[: (dim // 2)]
        position_normalize = position_elements.float()/dim
        freqs = 1.0 / (theta ** position_normalize)
        # ⽣成⼀个从0到end的序列，⻓度为end
        t = torch.arange(end, device=freqs.device)
        # 计算外积，得到⼀个⼆维矩阵，每⼀⾏是t的元素乘以freqs的元素
        freqs = torch.outer(t, freqs).float()
        # 计算频率的余弦值，得到实部
        freqs_cos = torch.cos(freqs)
        # 计算频率的正弦值，得到虚部
        freqs_sin = torch.sin(freqs)
        return freqs_cos, freqs_sin

    def __init__(self, args):
        super().__init__(args)
        # 初始化模型参数
        self.args = args
        # 词汇表⼤⼩
        self.vocab_size = args.vocab_size
        # 层数
        self.n_layers = args.n_layers
        # 词嵌⼊层
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        # Dropout层
        self.dropout = nn.Dropout(args.dropout)
        # Decoder层
        self.layers = nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(DecoderLayer(layer_id, args))
        # 归⼀化层
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        # 输出层
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)
        # 将词嵌⼊层的权重与输出层的权重共享
        self.tok_embeddings.weight = self.output.weight
        # 预计算相对位置嵌⼊的频率
        freqs_cos, freqs_sin = self.precompute_freqs_cis(self.args.dim // self.args.n_heads,
                                                    self.args.max_seq_len)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # 初始化所有权重
        self.apply(self._init_weights)
        # 对残差投影进⾏特殊的缩放初始化
        for pn, p in self.named_parameters():
            if pn.endswith('w3.weight') or pn.endswith('wo.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * args.n_layers))
        # 初始化最后⼀次前向传播的损失属性
        self.last_loss = None
        self.OUT = transformers.modeling_outputs.CausalLMOutputWithPast()  # 输出容器
        self._no_split_modules = [name for name, _ in self.named_modules()]  # 不分割的模块列表

    def _init_weights(self, module):
        # 初始化权重的函数
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor,  targets: Optional[torch.Tensor] = None, **keyargs):
        """
         - tokens: Optional[torch.Tensor], 输⼊ token 张量。
         - targets: Optional[torch.Tensor], ⽬标 token 张量。
         - kv_cache: bool, 是否使⽤键值缓存。
         - keyargs: 其他关键字参数。
         - self.OUT: CausalLMOutputWithPast, 包含 logits 和损失。
         """
        if 'input_ids' in keyargs:
            tokens = keyargs['input_ids']
        if 'attention_mask' in keyargs:
            targets = keyargs['attention_mask']
        # 前向传播函数
        _bsz, seqlen = tokens.shape
        # 通过词嵌⼊层和Dropout层
        h = self.tok_embeddings(tokens)
        h = self.dropout(h)
        # 获取相对位置嵌⼊的频率
        freqs_cos = self.freqs_cos[:seqlen]
        freqs_sin = self.freqs_sin[:seqlen]
        # 通过Decoder层
        for i, layer in enumerate(self.layers):
            h = layer(h, i, freqs_cos, freqs_sin)
        # 通过归⼀化层
        h = self.norm(h)
        if targets is not None:
            # 如果给定了⽬标，计算损失
            logits = self.output(h)
            self.last_loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                             targets.view(-1), ignore_index=0, reduction='none')
        else:
            # 推理时的⼩优化：只对最后⼀个位置的输出进⾏前向传播
            logits = self.output(h[:, [-1], :])
            self.last_loss = None

        # 设置输出
        self.OUT.__setitem__('logits', logits)
        self.OUT.__setitem__('last_loss', self.last_loss)
        return self.OUT

    def generate(self, idx, stop_id=None, max_new_tokens=256, temperature=1.0, top_k=None):
        """
         给定输⼊序列 idx（形状为 (bz,seq_len) 的⻓整型张量），通过多次⽣成新 token 来完成序列。
         在 model.eval() 模式下运⾏。效率较低的采样版本，没有使⽤键k/v cache。
         """
        index = idx.shape[1]
        for _ in range(max_new_tokens):
            # 如果序列上下⽂过⻓，截断它到最⼤⻓度
            idx_cond = idx if idx.size(1) <= self.args.max_seq_len else idx[:, -self.args.max_seq_len:]
            # 前向传播获取序列中最后⼀个位置的 logits
            logits = self(idx_cond).logits
            logits = logits[:, -1, :]  # 只保留最后⼀个时间步的输出

            if temperature == 0.0:
                # 选择最有可能的索引
                _, idx_next = torch.topk(logits, k=1, dim=-1)
            else:
                # 缩放 logits 并应⽤ softmax
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            if idx_next == stop_id:
                break
            # 将采样的索引添加到序列中并继续
            idx = torch.cat((idx, idx_next), dim=1)

        return idx[:, index:]  # 只返回⽣成的token


if __name__ == '__main__':
    args = ModelConfig()
    x = torch.randint(0, 6144, (1, 50))  # [bs, seq_len]
    # 实例化LLaMA2Model
    model = Decoder(args=args)
    model.to(args.device)
    x = x.to(args.device)
    # 计算model的全部参数
    num_params = sum(p.numel() for p in model.parameters())
    print('Number of parameters:', num_params)
    out = model(x)
    print(out.logits.shape)