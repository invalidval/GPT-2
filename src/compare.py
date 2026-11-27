import torch
from transformers import AutoModelForCausalLM, GPT2Tokenizer
import Model

# ---------- 你的模型(Loader_XL.py 的加载流程) ----------
model = Model.GPT2(nlayers=48, n_ctx=1024, d_model=1600, n_head=25,
                   vcb_sz=50257, scale=True)

state_dict = torch.load("/workspace/chenyu/code/handmake/gpt2-xl-pytorch_model.bin",
                        map_location="cpu")

# mlp -> feedforward 改名
state_dict = {k.replace("mlp", "feedforward"): v for k, v in state_dict.items()}

# 剔除 checkpoint 里的 0/1 mask buffer,防止覆盖你的 -inf mask
state_dict = {k: v for k, v in state_dict.items()
              if not k.endswith(".attn.bias")}

model_dict = model.state_dict()
pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict}

# 形状校验
for k, v in pretrained_dict.items():
    if model_dict[k].shape != v.shape:
        print(f"形状不匹配: {k}, ckpt {tuple(v.shape)} vs model {tuple(model_dict[k].shape)}")

model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)
model.float().eval().cuda()

print(f"已加载 {len(pretrained_dict)} / {len(model_dict)} 个参数项")
print("missing:", sorted(set(model_dict) - set(pretrained_dict)))

# ---------- 参考模型(用你已缓存的 repo id) ----------
tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
ref_model = AutoModelForCausalLM.from_pretrained(
    "openai-community/gpt2-xl", torch_dtype=torch.float32).cuda().eval()

ids = tokenizer("china is no.1", return_tensors="pt").input_ids.to("cuda")

with torch.no_grad():
    ref  = ref_model(ids).logits
    mine = model(ids)

print("max |diff| =", (ref - mine).abs().max().item())
print("逐位置 argmax 一致:", (ref.argmax(-1) == mine.argmax(-1)).all().item())
print("HF  下一个 token:", tokenizer.decode(ref[0, -1].argmax()))
print("MY  下一个 token:", tokenizer.decode(mine[0, -1].argmax()))