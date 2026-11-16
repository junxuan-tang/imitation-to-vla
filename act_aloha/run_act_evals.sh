#!/bin/bash
# 对同一个 ACT 模型，用三种推理方式各评估 200 轮。
#   bash run_act_evals.sh 标签 训练输出名
# 例子：bash run_act_evals.sh own100 act_own100
#   → 评估 outputs/train/act_own100/checkpoints/last/pretrained_model
#   → 结果在 outputs/eval/own100_act200_<方式>/ 和 outputs/eval_own100_act200_<方式>.log
set -u
TAG=$1
RUN=$2

cd "$(dirname "$0")/.." && mkdir -p logs outputs

MODEL=outputs/train/$RUN/checkpoints/last/pretrained_model
[ -d "$MODEL" ] || { echo "找不到模型：$MODEL"; exit 1; }

run_eval () {
  NAME=$1
  shift
  echo "===== $(date '+%H:%M:%S')  start: $NAME ====="
  lerobot-eval \
    --policy.path=$MODEL \
    --env.type=aloha \
    --env.task=AlohaTransferCube-v0 \
    --eval.n_episodes=200 \
    --eval.batch_size=10 \
    --eval.use_async_envs=false \
    --policy.device=cuda \
    --output_dir=outputs/eval/${TAG}_act200_$NAME \
    "$@" \
    2>&1 | tee outputs/eval_${TAG}_act200_$NAME.log
  echo "===== $(date '+%H:%M:%S')  done:  $NAME ====="
}

# 1) temporal ensembling: re-plan every step and average overlapping predictions
run_eval te   --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01
# 2) default: execute the whole 100-step chunk
run_eval a100 --policy.n_action_steps=100
# 3) execute 20 steps of each chunk
run_eval a20  --policy.n_action_steps=20

echo "All done. Summary:"
grep -h "Success rate" outputs/eval_${TAG}_act200_*.log
