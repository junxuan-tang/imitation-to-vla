#!/bin/bash
# 在 LIBERO-Plus 抽样出的扰动任务上评测：每个任务跑 1 个 episode，执行 10 步。
#   bash vla_libero/libero_plus/eval_libero_plus.sh 模型路径 名字
# 先按 SETUP.md 装好 LIBERO-Plus，并 export LIBERO_PLUS_ROOT、LIBERO_PLUS_OVERLAY、LIBERO_PLUS_CFG。
# 传感器噪声一类目前跳过（LeRobot 渲染 360×360，LIBERO-Plus 的噪声图写死 256×256，见 SETUP.md）。
set -eu
MODEL=$1; NAME=$2
cd "$(dirname "$0")/../.." && mkdir -p outputs/eval_plus/$NAME
export MUJOCO_GL=egl PYTHONPATH=$LIBERO_PLUS_ROOT:$LIBERO_PLUS_OVERLAY LIBERO_CONFIG_PATH=$LIBERO_PLUS_CFG
grep -v Sensor_Noise outputs/libero_plus_sample.txt | while IFS='|' read -r suite cat ids; do
  lerobot-eval --policy.path=$MODEL --policy.n_action_steps=10 ${EXTRA:+"$EXTRA"} --env.type=libero_plus --env.task=$suite \
    --env.task_ids=$ids --eval.batch_size=1 --eval.n_episodes=1 \
    --output_dir=outputs/eval_plus/$NAME/${suite}__$cat > outputs/eval_plus/$NAME/${suite}__$cat.log 2>&1 < /dev/null
  echo "$NAME $suite $cat: $(grep -oE 'Success rate [0-9.]+%' outputs/eval_plus/$NAME/${suite}__$cat.log | tail -1)"
done
