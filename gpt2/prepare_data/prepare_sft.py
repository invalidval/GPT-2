"""把指令微调(SFT)数据 tokenize 成训练用的 bin 文件。

和预训练的 prepare_mixture("文档流",全部 token 都算 loss)不同,
SFT 每条样本分"问"和"答",只有"答"的部分算 loss。所以除了
token 流,这里还写一份逐 token 对齐的 mask 流:0 = 不算 loss(提问、模板),1 = 算 loss(回答)。

样本之间不拼接(预训练那种 packing 会让相邻样本互相 attend),
而是各自独立记录长度;训练时一个 batch 内右侧 pad 到最长,
pad 位置的 label 是 -100。pad 在 causal attention 里位于"右侧",
任何算 loss 的位置都看不到它,所以不需要 attention mask。

对话模板用 Qwen 的 chatml(和分词器配套):
    <|im_start|>user
    {问题}<|im_end|>
    <|im_start|>assistant
    {回答}<|im_end|>

输入两种格式任选:
    --input xx.json    MetaMathQA 原始格式,一个大 json 数组,元素含 query / response
    --input xx.jsonl   通用格式,每行 {"messages": [{"role": ..., "content": ...}, ...]}

用法(服务器,train venv):
    python -m gpt2.prepare_data.prepare_sft \
        --input <MetaMathQA-395K.json 的路径> \
        --out-dir /workspace/chenyu/code/data/sft-metamath \
        --max-len 1024
"""

import argparse
import json
import os
import random

import numpy as np

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def iter_metamath(path):
    """MetaMathQA 原始格式:每条 query(问题)/ response(带 CoT 的回答)。"""
    with open(path) as f:
        for item in json.load(f):
            yield [
                {"role": "user", "content": item["query"]},
                {"role": "assistant", "content": item["response"]},
            ]


def iter_jsonl(path):
    """通用 messages 格式,支持多轮;必须以 assistant 轮结尾,否则该条没有算 loss 的 token。"""
    with open(path) as f:
        for line in f:
            yield json.loads(line)["messages"]


class SftWriter:
    """写三个文件(prefix 例如 ".../sft"):
       sft.bin      uint32  所有样本的 token 顺序拼接(样本之间无分隔符,靠 len 定界)
       sft.mask.bin uint8   与 token 一一对应的 0/1
       sft.len.bin  int32   每条样本的长度(训练时由此算每条的偏移)
    """

    def __init__(self, prefix):
        self.prefix = prefix
        self.f_bin = open(prefix + ".bin", "wb")
        self.f_mask = open(prefix + ".mask.bin", "wb")
        self.lens = []
        self.buf_ids = bytearray()
        self.buf_mask = bytearray()

    def write(self, ids, mask):
        self.buf_ids += np.asarray(ids, np.uint32).tobytes()
        self.buf_mask += np.asarray(mask, np.uint8).tobytes()
        self.lens.append(len(ids))
        if len(self.lens) % 10000 == 0:      # 网络盘小写很慢,攒一批再落盘
            self._flush()

    def _flush(self):
        self.f_bin.write(self.buf_ids)
        self.f_mask.write(self.buf_mask)
        self.buf_ids = bytearray()
        self.buf_mask = bytearray()

    def close(self):
        self._flush()
        self.f_bin.close()
        self.f_mask.close()
        with open(self.prefix + ".len.bin", "wb") as f:
            np.asarray(self.lens, np.int32).tofile(f)


def render(tokenizer, messages, max_len, cache):
    """一组 messages -> (token id 列表, mask 列表)。超长返回 None(整条丢弃)。

    mask=1 的只有 assistant 的回答内容和它的 <|im_end|>(模型要学会"答完就停");
    模板本身(如 <|im_start|>assistant\n)推理时是我们替模型拼好的,不算 loss。
    """
    ids, mask = [], []
    for turn in messages:
        role, content = turn["role"], turn["content"]
        is_asst = role == "assistant"
        segs = [
            (f"{IM_START}{role}\n", False),
            (content, is_asst),
            (IM_END, is_asst),
            ("\n", False),
        ]
        for text, m in segs:
            if text not in cache:            # 模板段全文重复,缓存一下快好几倍
                cache[text] = tokenizer.encode(text, add_special_tokens=False)
            ids += cache[text]
            mask += [1 if m else 0] * len(cache[text])
    if len(ids) > max_len:
        return None
    return ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="MetaMathQA 的 .json,或通用 messages 格式的 .jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=1024,
                    help="单条样本 token 上限;数学题的答案在尾部,截断会教坏模型,所以超长整条丢弃")
    ap.add_argument("--val-n", type=int, default=2000, help="洗牌后前 N 条留作验证集")
    ap.add_argument("--tokenizer", default=os.environ.get("QWEN_TOKENIZER", "Qwen/Qwen2.5-1.5B"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    reader = iter_jsonl if args.input.endswith(".jsonl") else iter_metamath
    samples = list(reader(args.input))       # 全读进内存(几百 MB)再整体洗牌
    random.Random(args.seed).shuffle(samples)
    print(f"读到 {len(samples)} 条样本", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    cache = {}
    stats = {"dropped": 0, "n_tok": 0, "n_loss": 0}
    all_lens = []
    writers = {split: SftWriter(os.path.join(args.out_dir, split)) for split in ("sft", "sft-val")}

    for i, messages in enumerate(samples):
        r = render(tokenizer, messages, args.max_len, cache)
        split = "sft-val" if i < args.val_n else "sft"
        if r is None:
            stats["dropped"] += 1
            continue
        ids, mask = r
        writers[split].write(ids, mask)
        stats["n_tok"] += len(ids)
        stats["n_loss"] += sum(mask)
        all_lens.append(len(ids))
        if (i + 1) % 50000 == 0:
            print(f"  {i + 1}/{len(samples)} ...", flush=True)

    for w in writers.values():
        w.close()

    lens = np.asarray(all_lens)
    meta = {
        "input": args.input,
        "tokenizer": args.tokenizer,
        "max_len": args.max_len,
        "samples": len(lens),
        "dropped": stats["dropped"],
        "avg_len": round(float(lens.mean()), 1),
        "p95_len": int(np.percentile(lens, 95)),
        "loss_frac": round(stats["n_loss"] / stats["n_tok"], 3),   # 算 loss 的 token 占比
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
