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

class RoPE(nn.Module):
    """旋转位置编码:对 q/k 的每对相邻维度按位置角度旋转,内积只依赖相对位置"""
    def __init__(self, d_head, n_ctx, base=10000.0):
        super().__init__()
        # 每一对维度的旋转角频率:低维转得快、高维转得慢(类似 sin/cos 编码的多尺度)
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))  # (d/2,)
        t = torch.arange(n_ctx).float()                                          # 位置 0..S-1
        freqs = torch.outer(t, inv_freq)                                         # (n_ctx, d/2) 每对维度在每个位置的角度
        self.register_buffer("cos", freqs.cos()[None, None, :, :])               # (1,1,S,d/2) 广播用
        self.register_buffer("sin", freqs.sin()[None, None, :, :])

    def forward(self, x):
        # x: (batch, head, seq, d_head);把维度两两配对(x 前一半与后一半对应位成对),做平面旋转
        S = x.size(-2)
        cos, sin = self.cos[..., :S, :], self.sin[..., :S, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, d_model = 768, n_head = 12, n_ctx = 1024, dropout = 0.1,  d_head = 64, bias = True, scale = False):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.c_attn = Conv1D(d_model, d_model*3)
        self.scale = scale
        self.softmax = nn.Softmax(dim = -1)

        mask = torch.triu(torch.full((n_ctx, n_ctx), float('-inf')), diagonal = 1) # exp(-inf)=0
        self.register_buffer("bias", mask.view(1, 1, n_ctx, n_ctx))
        # 原写法: self.register_buffer("bias", torch.tril(torch.ones(n_ctx, n_ctx)).view(1, 1, n_ctx, n_ctx))
        # 即, mask = torch.tril(torch.ones(n_ctx, n_ctx))

        self.dropout = nn.Dropout(dropout)
        self.c_proj = Conv1D(d_model, d_model)

        self.rope = RoPE(d_model // n_head, n_ctx)  # 每层一份(共享也无妨,但独立更清晰)

    def split_heads(self, x):
        new_shape = x.size()[:-1] + (self.n_head, x.size(-1)//self.n_head)
        x = x.view(*new_shape)
        return x.permute(0, 2, 1, 3) # (b, s, 12, 64) → (b, 12, s, 64)

    def _attn(self, q, k , v, attn_mask=None):
        scores = torch.matmul(q, k.transpose(-2,-1))
        if self.scale: scores = scores/math.sqrt(v.size(-1))
        nd, ns = scores.size(-2), scores.size(-1)
        if attn_mask is not None: scores = scores + attn_mask
        scores = self.softmax(scores)
        scores = self.dropout(scores)
        outputs = torch.matmul(scores, v)

        return outputs

    def merge_heads(self, x):
        x = x.permute(0, 2, 1, 3).contiguous()
        new_shape = x.size()[:-2] + (x.size(-2)*x.size(-1), )
        return x.view(*new_shape)

    def forward(self, x):
        x = self.c_attn(x)
        q, k, v = x.split(self.d_model, dim  = 2)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)

        # 取当前序列长度的因果掩码(预生成的 n_ctx×n_ctx 的左上角切片)
        mask = self.bias[..., :q.size(-2), :q.size(-2)]

        out = self._attn(q,k,v, attn_mask = mask)
        out = self.merge_heads(out)
        out = self.c_proj(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_head=12, dropout=0.1, n_ctx=1024):
        super().__init__()
        self.attn = Attention(d_model=d_model, n_head=n_head, n_ctx=n_ctx, dropout=dropout)
        self.feedfoward = FeedForward(dropout=dropout, d_model=d_model, nx=d_model*4)
        self.ln_1 = LayerNorm(d_model)
        self.ln_2 = LayerNorm(d_model)
    
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.feedfoward(self.ln_2(x))
        return x

def _get_clones(module, n):
    return ModuleList([copy.deepcopy(module) for i in range(n)])

class GPT2(nn.Module):
    def __init__(self, nlayers = 12, n_ctx = 1024, d_model = 768, n_head = 12, vcb_sz = 50257, dropout = 0.1):
        super(GPT2, self).__init__()
        self.nlayers = nlayers
        block = TransformerBlock(d_model=d_model, n_head=n_head, dropout=dropout, n_ctx=n_ctx)
        self.h = _get_clones(block, nlayers)   # 这里 nlayers 也写死成 12 了,改掉
        self.wte = nn.Embedding(vcb_sz, d_model)
        # self.wpe = nn.Embedding(n_ctx, d_model)
        self.drop = nn.Dropout(0.1)
        self.ln_f = LayerNorm(d_model)
        self.out = nn.Linear(d_model, vcb_sz, bias = False)
        self.loss_fn = nn.CrossEntropyLoss()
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
    
    # def forward(self, src, labels= None, pos_ids = None):
    #     if pos_ids is None: pos_ids = torch.arange(0, src.size(-1), device=src.device).unsqueeze(0)
    #     inp = self.drop((self.wte(src)+self.wpe(pos_ids)))

    def forward(self, src, labels=None):
        inp = self.drop(self.wte(src))  # 位置信息由各层 attention 里的 RoPE 注入
        for i in range(self.nlayers): inp = self.h[i](inp)
        inp     = self.ln_f(inp)
        logits  = self.out(inp)
        outputs = (logits,) + (inp,)
        
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = self.loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            outputs = (loss,) + outputs
            return outputs
        return logits

    