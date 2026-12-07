#!/usr/bin/env bash
# gpt2-xl 基线评测(lm-evaluation-harness),协议见 docs/eval_plan.md
#
# 用法:在服务器 handmake 目录下,建议放进 tmux:
#     bash gpt2/eval/eval_gpt2xl.sh              # 默认用 GPU 0
#     GPU=7 bash gpt2/eval/eval_gpt2xl.sh        # 前缀变量 = 只给这次运行设值
# 全程(装环境 + 下载数据集 + 三组评测)约 1~3 小时;中断可直接重跑,已装的环境会跳过。
set -euo pipefail

# ===== 配置(同名环境变量可覆盖)=====
WEIGHT_DIR=${WEIGHT_DIR:-/workspace/chenyu/code/handmake/weight/gpt2-xl}   # 已配好的模型目录:config+tokenizer+pytorch_model.bin 软链
VENV_DIR=${VENV_DIR:-/root/evalenv-xl}   # venv 放容器本地盘:JuiceFS 上装 lm-eval 会因 1.5 万个小文件卡死(2026-12-07 实测);本地盘重建也只要几十秒,脚本缺了会自建
RESULTS_DIR=${RESULTS_DIR:-/workspace/chenyu/code/handmake/results/gpt2-xl}
GPU=${GPU:-0}                                                        # 挑空闲或显存富余的卡
RUN_GROUPS=${RUN_GROUPS:-123}   # 跑哪些组:1=0-shot 选择题,2=5-shot 知识问答,3=数学;缓存先齐了哪组就可以先跑哪组。注意不能用 GROUPS 这个名字——那是 bash 内置的用户组数组,赋值无效
TOKENIZER=${TOKENIZER:-$WEIGHT_DIR}                                  # tokenizer 文件已在 WEIGHT_DIR 里
PROXY=${PROXY:-http://httpproxy.glm.ai:3128}
PIP_INDEX=${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}   # 国内 PyPI 镜像,还可换阿里 mirrors.aliyun.com/pypi/simple/
HF_MIRROR=${HF_MIRROR:-https://hf-mirror.com}
LOG_DIR=${LOG_DIR:-/workspace/chenyu/logs/eval-gpt2xl}

mkdir -p "$RESULTS_DIR" "$LOG_DIR"

# 网络出口(2026-12-07 实测 pretrain2:直连外网全部超时,只能走代理;
# 代理下官方 PyPI 很慢,所以 pip 用国内镜像;数据集走代理 + HF 镜像)
export https_proxy="$PROXY" http_proxy="$PROXY"
export HF_ENDPOINT="$HF_MIRROR"

echo "== 当前各卡占用(评测只需几 GB 显存;被 1.7B 训练占用的卡别选,选错了 Ctrl-C 换 GPU= 重跑)=="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv

# ===== 1. 一次性环境准备 =====
# --system-site-packages:venv 能看到系统已装的包,复用系统 torch 2.2.0a0,不下新的 torch
if [ ! -x "$VENV_DIR/bin/python" ]; then
    python -m venv --system-site-packages "$VENV_DIR"
fi
# 注意:若 pip 输出出现 "Downloading ... torch...",说明依赖解析没认出系统版本,
# 立刻 Ctrl-C 停下来排查,不要让它把 torch 装进 venv。
if [ ! -e "$VENV_DIR/.lmeval-installed" ]; then
    # 走代理 + 国内镜像(直连实测不通,见顶部网络说明)。
    # 版本全部钉死:lm-eval 0.4.3 与系统的 transformers 4.38 / datasets 2.18 / py3.10 同年代配套;
    # 新版 lm-eval(0.4.13)要求新 transformers(gguf_file 等参数),新版 peft 要求新 accelerate,均连不上。
    "$VENV_DIR/bin/pip" install -i "$PIP_INDEX" "lm-eval==0.4.3" "peft==0.10.0" "huggingface-hub==0.23.2"
    touch "$VENV_DIR/.lmeval-installed"
fi

# ===== 2. 权重完整性检查 =====
echo "== weight 目录内容 =="
ls "$WEIGHT_DIR"
# 预期:config.json + 模型权重(pytorch_model.bin 或 *.safetensors);tokenizer 文件缺了不要紧,走 gpt2
if [ ! -e "$WEIGHT_DIR/config.json" ]; then
    echo "[错误] $WEIGHT_DIR 缺少 config.json,先解决再跑" >&2
    exit 1
fi

# ===== 3. 三组评测(few-shot 设置不同,必须分开调用)=====
PY="$VENV_DIR/bin/python"

# 离线模式:数据集已全部预取进 HF 缓存(见 prefetch_datasets.py 及其 mmlu/hendrycks 补充)。
# load_dataset 每次加载都会请求 Hub API 做更新检查,而镜像 429 限流是共享配额,
# 不离线的话"有缓存也会被限流害死"。以后要换新数据集,先注释这两行在线拉取再恢复。
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

run() {   # 用法: run 日志名 --tasks xxx [--num_fewshot N]
    local name=$1; shift
    echo "== 开始:$name =="
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m lm_eval --model hf \
        --model_args "pretrained=$WEIGHT_DIR,dtype=bfloat16,tokenizer=$TOKENIZER" \
        --batch_size auto \
        --output_path "$RESULTS_DIR" \
        "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
    echo "== 结束:$name(指标表格在上方日志末尾)=="
}

# 组1:选择题类,0-shot
case "$RUN_GROUPS" in *1*) run group1_zeroshot --tasks arc_challenge,arc_easy,hellaswag,piqa,openbookqa,commonsense_qa,boolq --num_fewshot 0 ;; esac
# 组2:知识与开放问答,5-shot
case "$RUN_GROUPS" in *2*) run group2_5shot --tasks mmlu,triviaqa,nq_open --num_fewshot 5 ;; esac
# 组3:数学。不传 --num_fewshot,用任务自带模板(gsm8k 5-shot CoT / minerva_math 4-shot)
case "$RUN_GROUPS" in *3*) run group3_math --tasks gsm8k,minerva_math ;; esac

echo "全部完成。结果 JSON 在 $RESULTS_DIR 下:"
find "$RESULTS_DIR" -name "results*.json"
