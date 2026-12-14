"""把手写 GPT-2(SDPA + RoPE)接进 lm-evaluation-harness 的适配器。

lm-eval 只需要模型做两件事:
  loglikelihood   给 (上文, 续写) 打分:续写部分每个 token 的 logprob 总和——选择题类任务用
  generate_until  贪心逐 token 生成,遇停止串或 EOS 停——GSM8K / MATH 这类生成式任务用

打分走的是 TemplateLM.loglikelihood → _loglikelihood_tokens,和 HFLM(gpt2-xl 基线那次)
同一条代码路径;few-shot 模板与随机种子都用 simple_evaluate 的默认值,结果可直接同表对比。

关键实现选择:批次内右填充。因果注意力下真实 token 只看得到自己左边的位置,
排在后面的 pad 永远不会被读到,所以不需要 attention mask(训练时也没有,模型不支持)。
"""

import torch

from lm_eval.api.model import TemplateLM


class HandmadeLM(TemplateLM):
    def __init__(self, model, tokenizer, batch_tokens=16384, device="cuda"):
        super().__init__()
        self.model = model.to(device)
        # 只把参数转 bf16(与 gpt2-xl 的 dtype=bfloat16 对齐);freqs_cis 等 buffer 保持
        # fp32——RoPE 角度精度不受影响(apply_rotary_emb 内部本来就是 fp32 算完再转回)
        for p in self.model.parameters():
            p.data = p.data.to(torch.bfloat16)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.batch_tokens = batch_tokens       # loglikelihood 一批最多多少 token(15 万词表的 logits 是显存大头)
        self.gen_batch = 24                    # 生成一批多少条(右填充并行贪心;显存大头同样是整段 logits)
        self.n_ctx = model.freqs_cis.size(0)   # RoPE 预算的位置数 = 模型上下文长度

    # ---- lm-eval 要求的接口 ----

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    def tok_encode(self, string, add_special_tokens=False):
        return self.tokenizer.encode(string, add_special_tokens=add_special_tokens)

    @torch.no_grad()
    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        # 每项是 ((context, continuation), context_ids, continuation_ids)
        jobs = [(ctx_ids, cont_ids) for _, ctx_ids, cont_ids in requests]
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0]) + len(jobs[i][1]))
        results = [None] * len(jobs)

        def flush(idx_batch):
            batch = [jobs[i] for i in idx_batch]
            # 超长时砍上文头部(与 HFLM 的左截断一致),续写完整保留
            cut = [max(0, len(c) + len(t) - self.n_ctx) for c, t in batch]
            batch = [(c[k:], t) for (c, t), k in zip(batch, cut)]
            L = max(len(c) + len(t) for c, t in batch)
            ids = torch.full((len(batch), L), self.eot_token_id, dtype=torch.long, device=self.device)
            for r, (c, t) in enumerate(batch):
                ids[r, : len(c) + len(t)] = torch.tensor(c + t, device=self.device)
            logits = self.model(ids)                    # (B, L, V) bf16
            for r, i in enumerate(idx_batch):
                c, t = batch[r]
                s, n = len(c), len(t)
                # 只对续写对应的 n 个位置做 log_softmax,避免整段 (L, V) 的 fp32 拷贝
                lp = torch.log_softmax(logits[r, s - 1 : s + n - 1].float(), dim=-1)
                tgt = ids[r, s : s + n]
                ll = lp.gather(1, tgt.unsqueeze(1)).sum().item()
                greedy = bool((logits[r, s - 1 : s + n - 1].argmax(-1) == tgt).all())
                results[i] = (ll, greedy)

        cur, cur_max = [], 0
        for i in order:
            need = len(jobs[i][0]) + len(jobs[i][1])
            if cur and max(cur_max, need) * (len(cur) + 1) > self.batch_tokens:
                flush(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, need)
        flush(cur)
        return results

    @torch.no_grad()
    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        # 本协议 12 个任务用不到;留个朴素实现(整段按 n_ctx 切窗求和)以防万一
        out = []
        for req in requests:
            ids = self.tok_encode(req.args[0])
            total = 0.0
            for st in range(1, len(ids), self.n_ctx - 1):
                chunk = ids[st - 1 : st - 1 + self.n_ctx]
                logits = self.model(torch.tensor([chunk], device=self.device))
                lp = torch.log_softmax(logits[0, :-1].float(), dim=-1)
                tgt = torch.tensor(chunk[1:], device=self.device)
                total += lp.gather(1, tgt.unsqueeze(1)).sum().item()
            out.append(total)
        return out

    @torch.no_grad()
    def generate_until(self, requests, disable_tqdm=False):
        # 批量贪心生成。关键正确性设计:【左对齐 + 逐行写到自己的长度位置】。
        # 不能用右填充接续生成——那会让短上下文行的生成 token 与其上下文之间
        # 隔着一段 EOS 填充,注意力被打断,输出全废(MATH 全 0 的教训)。
        # 打分路径(loglikelihood)右填充无害,是因为 pad 永远排在被读位置之后;
        # 生成路径每个新 token 都接在"该行真实内容的末尾"(scatter 写入),批内
        # 每行的内容因此始终连续地占据 0..len-1 列,pad 只出现在更右侧、不可见。
        jobs = []
        for req in requests:
            context, kw = req.args
            jobs.append((context, kw.get("until", []), kw.get("max_gen_toks", 256)))
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0]))
        results = [""] * len(jobs)
        for st in range(0, len(order), self.gen_batch):
            chunk = order[st : st + self.gen_batch]
            # 初始上下文超长的(如 minerva 4-shot 提示)只保留最后 n_ctx-1 个 token(左截断)
            ctxs = [self.tok_encode(jobs[i][0])[-(self.n_ctx - 1):] or [self.eot_token_id]
                    for i in chunk]
            max_new = max(jobs[i][2] for i in chunk)
            stops = [jobs[i][1] for i in chunk]
            b = len(chunk)
            W = min(self.n_ctx, max(len(c) for c in ctxs) + max_new)   # 矩阵宽度上限
            ids = torch.full((b, W), self.eot_token_id, dtype=torch.long, device=self.device)
            lens = []
            for r, c in enumerate(ctxs):
                ids[r, : len(c)] = torch.tensor(c, device=self.device)
                lens.append(len(c))
            gen = [[] for _ in range(b)]
            done = [False] * b
            for _ in range(max_new):
                logits = self.model(ids)                              # (b, W, V)
                for r in range(b):
                    if done[r]:
                        continue
                    nxt = int(logits[r, lens[r] - 1].argmax(-1).item())
                    if nxt == self.eot_token_id or lens[r] >= W:
                        done[r] = True
                        continue
                    ids[r, lens[r]] = nxt                             # 接在该行真实内容末尾
                    lens[r] += 1
                    gen[r].append(nxt)
                    text = self.tokenizer.decode(gen[r])
                    # 命中任一停止串:截到最早出现处
                    hit = [text.find(s) for s in stops[r] if s and s in text]
                    if hit:
                        results[chunk[r]] = text[: min(hit)]
                        done[r] = True
                if all(done):
                    break
                if max(lens) >= W:                                    # 滑窗:整体丢最左一列
                    ids = torch.cat([ids[:, 1:], torch.full((b, 1), self.eot_token_id,
                                                            dtype=torch.long, device=self.device)], dim=1)
                    lens = [l - 1 for l in lens]
            for r in range(b):
                if not done[r]:
                    results[chunk[r]] = self.tokenizer.decode(gen[r])
        return results
