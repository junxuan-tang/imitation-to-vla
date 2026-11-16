#!/bin/bash
# 在 LIBERO（lerobot/libero，1693 条示范、四个套件）上训练 SmolVLA。LeRobot 0.6.2，单张 12 GB 显卡。
#
#   bash vla_libero/train_smolvla.sh scratch [步数]   # VLM 用 SmolVLM2 预训练权重并冻结，动作专家从零训练（主实验）
#   bash vla_libero/train_smolvla.sh base    [步数]   # 从 lerobot/smolvla_base 出发，全参微调动作专家
#   bash vla_libero/train_smolvla.sh lora    [步数]   # 从 lerobot/smolvla_base 出发做 LoRA（r=64，默认加在动作专家的 q/v 上）
#
# 只用一部分示范（小数据对照）：先 python vla_libero/sample_episodes.py，再
#   EPISODES=outputs/episodes_10pct.json bash vla_libero/train_smolvla.sh scratch 10000
# 说明：
#   batch 32：batch 64 在 12 GB 上爆显存（峰值 11.6 GB）；batch 32 峰值约 7.6 GB，约 0.5 秒/步。
#   学习率衰减步数和总步数保持一致，否则 LeRobot 会自动缩放调度。
set -eu
MODE=$1
STEPS=${2:-40000}
cd "$(dirname "$0")/.." && mkdir -p logs outputs
OUT=outputs/smolvla_${MODE}_${STEPS}${EPISODES:+_subset}
[ -e "$OUT" ] && { echo "$OUT 已存在"; exit 1; }

RM='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
case $MODE in
  scratch) ARGS=(--policy.type=smolvla --policy.load_vlm_weights=true) ;;
  base)    ARGS=(--policy.path=lerobot/smolvla_base --rename_map="$RM") ;;   # smolvla_base 的相机叫 camera1/2/3
  lora)    ARGS=(--policy.path=lerobot/smolvla_base --policy.input_features=null --policy.output_features=null
                 --policy.optimizer_lr=1e-3 --policy.scheduler_decay_lr=1e-4
                 --peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64) ;;   # 按 LeRobot PEFT 文档的设置
  *) echo "MODE 只能是 scratch / base / lora"; exit 1 ;;
esac
[ -n "${EPISODES:-}" ] && ARGS+=(--dataset.episodes="$(cat "$EPISODES")")

MUJOCO_GL=egl lerobot-train "${ARGS[@]}" --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero --dataset.video_backend=torchcodec \
  --steps=$STEPS --batch_size=32 --policy.scheduler_decay_steps=$STEPS \
  --log_freq=200 --save_freq=10000 --wandb.enable=false \
  --output_dir=$OUT 2>&1 | tee logs/$(basename $OUT).log
