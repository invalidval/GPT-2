import Model
import torch
import numpy as np
import torch.nn.functional as F

model = Model.GPT2(nlayers=48, n_ctx=1024, d_model=1600, n_head=25, vcb_sz=50257, scale=True).to("cuda")

# load pretrained_weights from hugging face
# download file https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-pytorch_model.bin to `.`

model_dict = model.state_dict() #currently with random initialization
state_dict = torch.load("/workspace/chenyu/code/handmake/gpt2-xl-pytorch_model.bin") #pretrained weights

old_keys = []
new_keys = []
for key in state_dict.keys(): 
    if "mlp" in key: #The hugging face state dict references the feedforward network as mlp, need to replace to `feedforward` be able to reuse these weights
        new_key = key.replace("mlp", "feedforward")
        new_keys.append(new_key)
        old_keys.append(key)

for old_key, new_key in zip(old_keys, new_keys): 
    state_dict[new_key]=state_dict.pop(old_key)

state_dict = {k:v for k, v in state_dict.items() if not k.endswith("attn.bias")}

pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict}

model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)


model.eval() #model in inference mode as it's now initialized with pretrained weights


from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")


def generate_topk(context, ntok=200, eos_id = 50256):

    print(tokenizer.decode(context[0]), end="", flush=True)
    for _ in range(ntok):
        with torch.no_grad(): 
            out = model(context)
            logits = out[:, -1, :]
            indices_to_remove = logits < torch.topk(logits, 10)[0][..., -1, None]
            logits[indices_to_remove] = np.NINF
            next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(1)

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break
            

            context = torch.cat([context, next_tok.unsqueeze(-1)], dim=-1)

            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end="", flush=True)
            
    return context

def generate_greedy(context, ntok=200, eos_id = 50256):

    print(tokenizer.decode(context[0]), end="", flush=True)
    for _ in range(ntok):
        with torch.no_grad(): 
            
            logits = model(context)[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)   # 贪心:每步取概率最大的 token

            if next_tok.item() == eos_id:      # 模型自己说"到此为止"
                break
            
            context = torch.cat([context, next_tok], dim=-1)
            # 逐 token 流式打印
            print(tokenizer.decode(next_tok[0]), end="", flush=True)

            
    return context

prompt = input(">>")

while(prompt != "quit"):
    if prompt.strip():
        context   = torch.tensor([tokenizer.encode(prompt)])
        context = context.to("cuda")
        out = generate_topk(context)
        
    prompt = input("\n>>")



