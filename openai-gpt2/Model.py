from transformers import pipeline
import torch
import numpy as np
import torch.nn.functional as F


pipe = pipeline("text-generation", model = "openai-community/gpt2-xl")

from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2-xl")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-xl", device_map="auto")

def generate_topk(context, ntok=200, eos_id = 50256):
    print(tokenizer.decode(context[0]), end="", flush=True)

    for _ in range(ntok):
        with torch.no_grad(): 
            out = model(context).logits
            logits = out[:, -1, :]
            indices_to_remove = logits < torch.topk(logits, 10)[0][..., -1, None]
            logits[indices_to_remove] = np.NINF
            next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(1)

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break
            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end="", flush=True)
            context = torch.cat([context, next_tok.unsqueeze(-1)], dim=-1)
            
    return context

def generate_greedy(context, ntok=200, eos_id = 50256):
    print(tokenizer.decode(context[0]), end="", flush=True)

    for _ in range(ntok):
        with torch.no_grad(): 
            
            logits = model(context).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)   # 贪心:每步取概率最大的 token

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break
            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end="", flush=True)
            context = torch.cat([context, next_tok], dim=-1)
            
    return context

prompt = input(">>")



while(prompt != "quit"):
    if prompt.strip():
        context = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        out = generate_topk(context)
    prompt = input("\n>>")