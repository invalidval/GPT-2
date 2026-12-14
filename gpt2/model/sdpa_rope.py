'''
在annotated-gpt2的基础上, 修改了mask, 将TransformerBlock中创建Attention的参数改为接受传参

'''

import torch
import copy
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import ModuleList
from torch.nn.modules.normalization import LayerNorm
import numpy as np
from tqdm import tqdm_notebook, trange
import logging
logging.basicConfig(level= logging.INFO)
logger = logging.getLogger()
import math

from torch.utils.checkpoint import checkpoint

def chunked_cross_entropy(hidden, weight, labels, chunk_size=512):
    # hidden: (B, S-1, d_model), weight: (vocab, d_model), labels: (B, S-1)
    h = hidden.reshape(-1, hidden.size(-1))      # (N, d_model), N = B * (S - 1)
    y = labels.reshape(-1)                       # (N,)
    n_positions = y.numel()                      # 全部位置(含被 mask 的),切 chunk 的循环上界
    n_tokens = (y != -100).sum()                 # 只数算 loss 的位置(SFT 时 prompt/pad 是 -100),求平均的分母

    def _chunk_loss(h_c, y_c, w):
        logits = F.linear(h_c, w)                # 仅 (chunk_size, vocab)
        return F.cross_entropy(logits.float(), y_c, reduction="sum")

    total_loss = 0.0
    for i in range(0, n_positions, chunk_size):
        h_c = h[i : i + chunk_size]
        y_c = y[i : i + chunk_size]
        if torch.is_grad_enabled():
            # 训练时: 用 checkpoint 丢弃每块的 logits, 反向时逐块重算
            loss_c = checkpoint(_chunk_loss, h_c, y_c, weight, use_reentrant=False)
        else:
            # 验证时 (@torch.no_grad): 直接算, 不会保存计算图
            loss_c = _chunk_loss(h_c, y_c, weight)
        total_loss = total_loss + loss_c

    return total_loss / n_tokens

class Conv1D(nn.Module):
    def __init__(self, nx, nf): #nx :输入维度,  nf: 输出维度
        super().__init__()
        self.nf = nf
        w = torch.empty(nx, nf) # 构造空张量
        nn.init.normal_(w, std=0.02) # 用标准差等于0.02的正态分布随机初始化权重?
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(nf))

    def forward(self, x):

        size_out = x.size()[:-1] + (self.nf, ) # 只动最后一维
        x = torch.addmm(self.bias, x.view(-1,x.size(-1)), self.weight)
        x = x.view(*size_out) # 解包参数
        return x
    '''
    d_model = 768
    conv1d  = Conv1D(d_model, d_model*3)
    x       = torch.rand(1,4,d_model) #represents a sequence of batch_size=1, seq_len=4 and embedding_sz=768, something like "Hello how are you"
    x       = conv1d(x)
    x.shape

    >> torch.Size([1, 4, 2304])
    '''

class FeedForward(nn.Module):
    def __init__(self, dropout, d_model=768, nx=768*4):
        super().__init__()
        self.c_fc    = Conv1D(d_model, nx)
        self.c_proj  = Conv1D(nx, d_model)
        self.act     = F.gelu
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))

class Attention(nn.Module):
    def __init__(self, d_model = 768, n_head = 12, n_ctx = 1024, dropout = 0.1, bias = True, scale = False):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.c_attn = Conv1D(d_model, d_model*3)

        self.attn_dropout = dropout

        self.c_proj = Conv1D(d_model, d_model)

    def split_heads(self, x):
        new_shape = x.size()[:-1] + (self.n_head, x.size(-1)//self.n_head)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3) # (b, s, 12, 64) → (b, 12, s, 64)


    def merge_heads(self, x):
        x = x.permute(0, 2, 1, 3).contiguous()
        new_shape = x.size()[:-2] + (x.size(-2)*x.size(-1), )
        return x.view(*new_shape)

    def forward(self, x, freqs_cis):
        x = self.c_attn(x)
        q, k, v = x.split(self.d_model, dim  = 2)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)
        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal = True,
            dropout_p = self.attn_dropout if self.training else 0.0
        )

        out = self.merge_heads(out)
        out = self.c_proj(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_head=12, dropout=0.1, n_ctx=1024, scale = False):
        super().__init__()
        self.attn = Attention(d_model=d_model, n_head=n_head, n_ctx=n_ctx, dropout=dropout, scale = scale)
        self.feedforward = FeedForward(dropout=dropout, d_model=d_model, nx=d_model*4)
        self.ln_1 = LayerNorm(d_model)
        self.ln_2 = LayerNorm(d_model)
        
    
    def forward(self, x, freqs_cis):
        x = x + self.attn(self.ln_1(x), freqs_cis)
        x = x + self.feedforward(self.ln_2(x))
        return x

def _get_clones(module, n):
    return ModuleList([copy.deepcopy(module) for i in range(n)])

def precompute_freqs_cis(d_head, max_seq_len, base=10000.0):
    assert d_head % 2 == 0, f"d_head 必须为偶数, 当前为 {d_head}"
    theta = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
    pos = torch.arange(max_seq_len).float()
    m_theta = torch.outer(pos, theta)                     # (max_seq_len, d_head // 2)
    # 以 float32 实数形式保存 (..., 2), 避免 DDP 初始化时 NCCL 不支持广播 complex64 buffer
    return torch.view_as_real(torch.polar(torch.ones_like(m_theta), m_theta))

def apply_rotary_emb(x, freqs_cis):
    # x: (B, H, S, d_head)
    # freqs_cis: (S, d_head // 2, 2) 或 (B, S, d_head // 2, 2)
    with torch.autocast(device_type=x.device.type, enabled=False):
        freqs = torch.view_as_complex(freqs_cis.float().contiguous())
        freqs = freqs[None, None, :, :] if freqs.ndim == 2 else freqs[:, None, :, :]
        x_reshaped = x.float().contiguous().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_reshaped)
        x_out = torch.view_as_real(x_complex * freqs).flatten(3)
    return x_out.type_as(x)


class GPT2(nn.Module):
    def __init__(self, nlayers = 12, n_ctx = 1024, d_model = 768, n_head = 12, vcb_sz = 50257, dropout = 0.1, scale = False):
        super(GPT2, self).__init__()
        self.nlayers = nlayers
        block = TransformerBlock(d_model=d_model, n_head=n_head, dropout=dropout, n_ctx=n_ctx, scale = scale)
        self.h = _get_clones(block, nlayers)
        self.wte = nn.Embedding(vcb_sz, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln_f = LayerNorm(d_model)
        self.out = nn.Linear(d_model, vcb_sz, bias = False)
        self.loss_fn = nn.CrossEntropyLoss()
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(d_model // n_head, n_ctx),
            persistent=False,
        )
        self.init_weights()
    
    def init_weights(self):
        self.out.weight = self.wte.weight
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding, Conv1D)):
            module.weight.data.normal_(mean=0.0, std = 0.02)
            if isinstance(module, (nn.Linear, Conv1D)) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def forward(self, src, labels= None, pos_ids = None):
        if pos_ids is None:
            freqs_cis = self.freqs_cis[:src.size(-1)]
        else:
            freqs_cis = self.freqs_cis[pos_ids]

        inp = self.drop(self.wte(src))
        for i in range(self.nlayers): inp = self.h[i](inp, freqs_cis)
        inp = self.ln_f(inp)

        if labels is not None:
            loss = chunked_cross_entropy(inp[..., :-1, :], self.out.weight, labels[..., 1:])
            return (loss,)
        return self.out(inp)