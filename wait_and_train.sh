#!/bin/bash
# 等到有足够多的空闲 GPU 时再启动训练,尽量不打扰别人。
#
# 每隔 INTERVAL 秒用 nvidia-smi 查一次显存(查询本身不占用 GPU)。
# 当有 N_GPUS 张卡同时满足"几乎没人用"且"空闲显存不少于 FREE_MB"时,启动训练。
# 训练异常退出(比如别人后来占了显存导致 OOM)就回到等待状态,下次从最近的存档续训。
#
# 用法:放在 tmux 里运行
#     tmux new -s wait
#     bash wait_and_train.sh 2>&1 | tee wait_and_train.log
#
# 这是 124M 任务专用的,参数都写死在下面。别的任务复制一份脚本再改。

# ---------- 这次训练任务(124M):别的任务复制本脚本再改这里 ----------
CFG=gpt2/configs/gpt2-124m.json
DATA=/workspace/chenyu/code/data/bin-8b
CKPT_DIR=/workspace/chenyu/code/ckpts/124m
REPO=/workspace/chenyu/code/handmake
VENV=/workspace/chenyu/venvs/train

# ---------- 选卡的规则 ----------
N_GPUS=4          # 需要几张卡
FREE_MB=25000     # 每张卡的空闲显存至少要有这么多
BUSY_MB=2000      # 已用显存低于这个数才算"没人用"。空闲的 H100 上只有几 MB
INTERVAL=60       # 每隔多少秒探测一次
COOLDOWN=120      # 训练异常退出后,隔多久再开始探测

# Ctrl+C 时直接退出,不要当成"训练失败"去重试
trap 'echo "$(date "+%F %T") 已中断"; exit 130' INT

[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$REPO" || exit 1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

log() { echo "$(date "+%F %T") $*"; }

# 输出符合条件的卡的编号(逗号分隔,最多 N_GPUS 张);不足 N_GPUS 张时输出为空
pick_gpus() {
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits \
      | awk -F', *' -v busy="$BUSY_MB" -v need="$FREE_MB" -v n="$N_GPUS" '
            $2 < busy && $3 >= need { c++; if (c <= n) list = (c == 1 ? $1 : list "," $1) }
            END { if (c >= n) print list }'
}

gpu_status() {
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits \
      | awk -F', *' '{ printf "%s:已用%dG/空闲%dG ", $1, $2 / 1024, $3 / 1024 }'
}

TRAIN_LOG="$CKPT_DIR.train.log"
mkdir -p "$CKPT_DIR"

while true; do
    gpus=$(pick_gpus)
    if [ -z "$gpus" ]; then
        log "等待中:没有 $N_GPUS 张(已用 < ${BUSY_MB}MB 且空闲 >= ${FREE_MB}MB)的卡 | $(gpu_status)"
        sleep "$INTERVAL"
        continue
    fi

    # 有存档就续训,没有就从头开始
    resume_args=()
    latest=$(ls "$CKPT_DIR"/checkpoint_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
    [ -n "$latest" ] && resume_args=(--resume "$latest")

    log "选到卡 $gpus,启动训练 ${resume_args[*]}"
    CUDA_VISIBLE_DEVICES=$gpus torchrun --nproc-per-node "$N_GPUS" -m gpt2.train \
        --config "$CFG" --data-dir "$DATA" --save-ckpt-path "$CKPT_DIR" ${resume_args[@]+"${resume_args[@]}"} \
        2>&1 | tee -a "$TRAIN_LOG"
    code=${PIPESTATUS[0]}

    if [ "$code" -eq 0 ]; then
        log "训练正常结束"
        exit 0
    elif [ "$code" -eq 130 ]; then
        log "训练被中断"
        exit 130
    fi
    log "训练异常退出(退出码 $code),$COOLDOWN 秒后重新探测。日志见 $TRAIN_LOG"
    sleep "$COOLDOWN"
done
