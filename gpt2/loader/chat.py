'''
SFT 之后的对话式推理:prompt 按 chatml 模板拼,生成到 <|im_end|>(151645)停止。
和预训练续写(myloader)的区别:这里是"问一句、答一句",不是自由续写。

在仓库根(gpt-2-my/)下运行:
    python -m gpt2.loader.chat --config gpt2/configs/sft-1p7b.json \
        --ckpt ../ckpts/1p7b-sft/checkpoint_4600.pt

参数:
    --temperature 0   贪心解码(数学题要的就是确定答案,默认)
    --temperature 0.7 带随机性的采样,配上 top-k
'''

import argparse

import torch
import torch.nn.functional as F

from gpt2.loader.myloader import load_model, load_tokenizer

IM_END = 151645        # <|im_end|>,chatml 里 assistant 说完话的结束符(注意不是预训练的 eos 151643)


def build_prompt(tokenizer, history):
    """多轮对话 -> chatml 文本 -> token id。history = [("user", "..."), ("assistant", "..."), ...]"""
    text = ""
    for role, content in history:
        text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    text += "<|im_start|>assistant\n"     # 替模型把"该你回答了"拼好,模型只需生成内容
    return tokenizer.encode(text, add_special_tokens=False)


def generate(model, tokenizer, context, ntok=512, temperature=0.0, top_k=8):
    """逐 token 生成,吐出 <|im_end|> 就停。返回回答的文本(不含模板)。"""
    out_ids = []
    for _ in range(ntok):
        with torch.no_grad():
            if context.size(1) > model.freqs_cis.size(0):       # 超长时只保留最后 n_ctx 个 token
                context = context[:, -model.freqs_cis.size(0):]
            logits = model(context)[:, -1, :]
            if temperature > 0:
                logits = logits / temperature
                threshold = torch.topk(logits, top_k)[0][..., -1, None]
                logits[logits < threshold] = -float("inf")
                next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            else:
                next_tok = logits.argmax(dim=-1, keepdim=True)   # 贪心

            if next_tok.item() == IM_END:                        # 模型说"答完了"
                break

            out_ids.append(next_tok.item())
            context = torch.cat([context, next_tok], dim=-1)

    return tokenizer.decode(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="模型配置,如 gpt2/configs/sft-1p7b.json")
    ap.add_argument("--ckpt",  required=True, help="SFT checkpoint 路径")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = 贪心;0.7 左右 = 带随机采样")
    args = ap.parse_args()

    model, cfg = load_model(args.config, args.ckpt, device=args.device)
    tokenizer  = load_tokenizer(cfg)

    history = []
    print("输入问题开始对话,输入 quit 退出。")
    while True:
        q = input("\n你> ")
        if q.strip() in ("quit", "exit"):
            break
        if not q.strip():
            continue

        history.append(("user", q))
        context = torch.tensor([build_prompt(tokenizer, history)], device=args.device)
        answer = generate(model, tokenizer, context,
                          ntok=args.max_tokens, temperature=args.temperature)
        print(f"模型> {answer}")
        history.append(("assistant", answer))       # 多轮:把模型的话也记进上下文


if __name__ == "__main__":
    main()
