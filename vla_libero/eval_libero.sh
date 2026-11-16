#!/bin/bash
# 在标准 LIBERO 四个套件上评测一个模型：每套件 10 个任务 × 每任务 10 个 episode，默认 3 个评测种子。
#   bash vla_libero/eval_libero.sh 模型路径 名字 [每次执行步数=10] [种子="1000 1001 1002"]
# 例子：
#   bash vla_libero/eval_libero.sh outputs/smolvla_scratch_40000/checkpoints/last/pretrained_model scratch40k
#   bash vla_libero/eval_libero.sh lerobot/pi05_libero_finetuned pi05 10 "1000"      # π0.5 显存约 11 GB，脚本自动改成单环境
#   EXTRA='--rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
#     bash vla_libero/eval_libero.sh outputs/smolvla_base_40000/checkpoints/last/pretrained_model base40k
# 注意：LIBERO 的初始摆放绑在 episode 序号上，换评测种子不换摆放，只换策略采样的随机噪声。
set -eu
MODEL=$1; NAME=$2; N=${3:-10}; SEEDS=${4:-"1000 1001 1002"}
cd "$(dirname "$0")/.." && mkdir -p outputs/eval
BATCH=5; [[ $MODEL == *pi05* ]] && BATCH=1
for s in $SEEDS; do for t in libero_spatial libero_object libero_goal libero_10; do
  MUJOCO_GL=egl lerobot-eval --policy.path=$MODEL --policy.n_action_steps=$N ${EXTRA:+"$EXTRA"} --seed=$s \
    --env.type=libero --env.task=$t --eval.batch_size=$BATCH --eval.n_episodes=10 \
    --output_dir=outputs/eval/${NAME}_${t}_n${N}_s$s > outputs/eval/${NAME}_${t}_n${N}_s$s.log 2>&1 < /dev/null
  echo "$NAME $t seed=$s: $(grep -oE 'Success rate [0-9.]+%' outputs/eval/${NAME}_${t}_n${N}_s$s.log | tail -1)"
done; done
