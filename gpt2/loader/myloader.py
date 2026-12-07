'''
从训练好的 checkpoint 加载模型做续写(交互式)。
在仓库根目录(gpt-2-my/)下运行:
    python3 -m gpt2.loader.myloader --config gpt2/configs/gpt2-44m.json \
        --ckpt ../ckpts/44m/checkpoint_4000.pt


    python3 -m gpt2.loader.myloader --config gpt2/configs/gpt2-1p7b.json \
        --ckpt ../ckpts/1p7b/checkpoint_20000.pt
'''

import argparse
import json

import torch
import torch.nn.functional as F

from gpt2.model import GPT2SDPARoPE as GPT2  # flash attention + rope


def load_model(config_path, ckpt_path, device = "cpu"):
    # 1. 按 config 重建模型结构(层数/维度/词表必须和训练时一致)
    with open(config_path) as f:
        cfg = json.load(f)
    model = GPT2(nlayers = cfg["nlayers"], n_ctx = cfg["n_ctx"],
                 d_model = cfg["d_model"], n_head = cfg["n_head"],
                 vcb_sz = cfg["vcb_sz"], dropout = 0.0, scale = cfg["scale"])

    # 2. 加载权重。FSDP 保存时已把 8 卡分片聚合成全量 state_dict,存在 ckp["model"] 里
    ckp = torch.load(ckpt_path, map_location = "cpu")
    model.load_state_dict(ckp["model"])
    model.eval()   # 推理模式(关闭 dropout)
    model.to(device)
    print(f"已加载 {ckpt_path} (step {ckp.get('step')}, epoch {ckp.get('epoch')})")
    return model, cfg

def load_tokenizer(cfg):
    # 训练数据是用 config 里指定的 Qwen 分词器切的,续写必须用同一个
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["tokenizer"])


def generate_topk(model, tokenizer, context, ntok = 200, top_k = 10, eos_id = 151643):
    print(tokenizer.decode(context[0]), end = "", flush = True)
    for _ in range(ntok):
        with torch.no_grad():
            # 上下文超过 n_ctx 时只保留最后 n_ctx 个 token
            if context.size(1) > model.freqs_cis.size(0):
                context = context[:, -model.freqs_cis.size(0):]
            out = model(context)
            logits = out[:, -1, :]
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = -float("inf")
            next_tok = torch.multinomial(F.softmax(logits, dim = -1), num_samples = 1).squeeze(1)

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break

            context = torch.cat([context, next_tok.unsqueeze(-1)], dim = -1)

            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end = "", flush = True)

    print()
    return context

def generate_greedy(model, tokenizer, context, ntok = 200, eos_id = 151643):
    print(tokenizer.decode(context[0]), end = "", flush = True)
    for _ in range(ntok):
        with torch.no_grad():
            if context.size(1) > model.freqs_cis.size(0):
                context = context[:, -model.freqs_cis.size(0):]
            logits = model(context)[:, -1, :]
            next_tok = logits.argmax(dim = -1, keepdim = True)   # 贪心:每步取概率最大的 token

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break

            context = torch.cat([context, next_tok], dim = -1)
            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end = "", flush = True)

    print()
    return context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required = True, help = "模型配置,如 gpt2/configs/gpt2-44m.json")
    ap.add_argument("--ckpt",  required = True, help = "checkpoint 路径,如 checkpoint_4000.pt")
    ap.add_argument("--device", default = "cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-tokens", type = int, default = 200)
    args = ap.parse_args()

    model, cfg = load_model(args.config, args.ckpt, device = args.device)
    tokenizer  = load_tokenizer(cfg)
    eos_id     = cfg.get("eos_id", 151643)

    prompt = input(">>")
    while prompt != "quit":
        if prompt.strip():
            context = torch.tensor([tokenizer.encode(prompt)], device = args.device)
            generate_topk(model, tokenizer, context, ntok = args.max_tokens, eos_id = eos_id)
        prompt = input("\n>>")


if __name__ == "__main__":
    main()
