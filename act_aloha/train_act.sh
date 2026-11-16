#!/bin/bash
# 训练一个 ACT 模型。做新实验不用再改脚本，直接在命令行传参数：
#   bash train_act.sh 名字 数据集 [本地数据集目录] [只用前N条] [训练步数]
# 例子：
#   bash train_act.sh act_scripted50 lerobot/aloha_sim_transfer_cube_scripted        # HF 上的数据（和之前一样）
#   bash train_act.sh act_own100 local/aloha_scripted_own data/lerobot/scripted_own 100
#   bash train_act.sh act_own200_200k local/aloha_scripted_own data/lerobot/scripted_own 200 200000
# 换随机种子（默认 1000）：前面加 SEED=2
# 不在训练中途评估（比如数据里有腕部相机，而 gym_aloha 的评估环境只给顶部画面）：前面加 NO_EVAL=1
#   NO_EVAL=1 bash train_act.sh act_wrist20 local/aloha_scripted_own_v2_wrist data/lerobot/scripted_own_v2_wrist 20
set -u
NAME=$1
DATASET=$2
ROOT=${3:-}
N_EP=${4:-}
STEPS=${5:-100000}

cd "$(dirname "$0")/.." && mkdir -p logs outputs

if [ -e "outputs/train/$NAME" ]; then
  echo "outputs/train/$NAME 已经存在，换个名字或者先删掉它"; exit 1
fi

EXTRA=()
[ -n "$ROOT" ] && EXTRA+=(--dataset.root="$ROOT")
[ -n "$N_EP" ] && EXTRA+=(--dataset.episodes="$(python -c "print(list(range($N_EP)))")")

echo "NAME=$NAME DATASET=$DATASET ROOT=$ROOT N_EP=$N_EP STEPS=$STEPS NO_EVAL=${NO_EVAL:-0} SEED=${SEED:-1000}" | tee logs/$NAME.log
if [ "${NO_EVAL:-0}" = 1 ]; then
  EVAL_ARGS=()
else
  EVAL_ARGS=(--env.type=aloha --env.task=AlohaTransferCube-v0 --env_eval_freq=20000
             --eval.n_episodes=50 --eval.batch_size=10 --eval.use_async_envs=false)
fi

lerobot-train \
  --policy.type=act \
  --dataset.repo_id=$DATASET \
  "${EXTRA[@]}" \
  "${EVAL_ARGS[@]}" \
  --output_dir=outputs/train/$NAME \
  --steps=$STEPS \
  --batch_size=8 \
  --save_freq=20000 \
  --seed=${SEED:-1000} \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --wandb.enable=false \
  2>&1 | tee -a logs/$NAME.log
