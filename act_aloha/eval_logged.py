"""
自己写的评估：和 lerobot-eval 用同样的环境、同样的方块位置（seed = 1000 + 回合号），
但每一步都把动作、关节状态、方块位置和接触情况记下来，而且成功后不提前结束、一直跑满 400 步。
这样事后可以用任意标准判定成功，也能分析动作本身（比如手腕角度）。

成功判定（两种都算）：
  宽松（和 LeRobot 一样）：400 步里任意一步奖励达到 4（左手碰到方块且方块离开桌面）
  严格：最后 50 步（第 350~399 步）每一步都满足：方块离桌面高于 10 厘米、不碰桌子、右手已经松开
        也就是「交接完成、稳稳拿住 1 秒、没有掉」。
  拿住（10/28 加）：严格去掉「右手已经松开」这一条，只要求最后 50 步方块离桌高于 10 厘米、不碰桌子。
        原因：人类示范松手后右手常停在方块旁边，学人类风格的模型右手会时不时蹭到方块，
        严格判定会把「左手已经拿住、右手没移开」也算成失败。两个数都报，各自说明各自的问题。
        不要求「左手手指的接触」，因为 gym_aloha 的奖励只检查左手一根手指，
        实测有方块明明被左手夹在空中、却检测不到那根手指接触的情况；方块悬在空中又没碰右手，就只能是左手拿着。

用法：
  python act_aloha/eval_logged.py --run act_mix_h50_s50 --mode a100
  --mode 可选 a100（执行 100 步）、a20（执行 20 步）、te（时间集成）
  模型用了腕部相机时加 --cameras top right_wrist（顶部画面来自 gym_aloha，其余相机直接从仿真渲染）
输出：
  outputs/eval_logged/<run>_<mode>.npz   每一步的记录
  终端最后打印两种成功率
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from gym_aloha.env import AlohaEnv
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

EPISODE_LEN = 400
STRICT_WINDOW = 50   # 严格判定看最后多少步


def contacts(physics):
    """返回 (左手任一手指碰方块, 右手任一手指碰方块, 方块碰桌子)。
    比 gym_aloha 的奖励函数更全：两根手指都算，接触对的先后顺序也不限。"""
    touching = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        a, b = physics.model.id2name(c.geom1, "geom"), physics.model.id2name(c.geom2, "geom")
        if a == "red_box":
            touching.add(b)
        elif b == "red_box":
            touching.add(a)
    fingers = lambda arm: {f"vx300s_{arm}/10_left_gripper_finger", f"vx300s_{arm}/10_right_gripper_finger"}
    return bool(touching & fingers("left")), bool(touching & fingers("right")), "table" in touching


def load_policy(model_dir, mode, device):
    cfg = PreTrainedConfig.from_pretrained(model_dir)
    cfg.device = device
    if mode == "te":
        cfg.n_action_steps, cfg.temporal_ensemble_coeff = 1, 0.01
    else:
        cfg.n_action_steps, cfg.temporal_ensemble_coeff = int(mode[1:]), None
    policy = ACTPolicy.from_pretrained(model_dir, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(model_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def images_of(obs, physics, cameras):
    """顶部画面用环境给的；其他相机（比如 right_wrist）按同样的分辨率从仿真里渲染当前这一刻。"""
    imgs = {}
    for cam in cameras:
        img = obs["pixels"]["top"] if cam == "top" else physics.render(height=480, width=640, camera_id=cam)
        # MuJoCo 渲染出的数组是上下翻转后的「视图」（步长为负），torch 不接受，复制成连续内存
        imgs[cam] = np.ascontiguousarray(img)[None]
    return imgs


def run_episode(env, policy, pre, post, seed, cameras=("top",)):
    obs, _ = env.reset(seed=seed)
    policy.reset()
    physics = env._env.physics
    log = {k: [] for k in ["action", "qpos", "box", "reward", "left", "right", "table"]}
    for _ in range(EPISODE_LEN):
        batch = preprocess_observation({"pixels": images_of(obs, physics, cameras),
                                        "agent_pos": obs["agent_pos"][None]})
        batch["task"] = [""]
        with torch.inference_mode():
            action = post(policy.select_action(pre(batch)))
        action = action.cpu().numpy()[0]
        obs, reward, _, _, _ = env.step(action)   # 成功后不提前结束，跑满 400 步
        left, right, table = contacts(physics)
        log["action"].append(action)
        log["qpos"].append(obs["agent_pos"].copy())
        log["box"].append(physics.data.qpos[16:19].copy())
        log["reward"].append(reward)
        log["left"].append(left)
        log["right"].append(right)
        log["table"].append(table)
    return {k: np.array(v) for k, v in log.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="outputs/train 下的训练名，比如 act_mix_h50_s50")
    parser.add_argument("--mode", default="a100", choices=["a100", "a20", "te"])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1000, help="和 lerobot-eval 默认一致：第 i 回合用 seed+i")
    parser.add_argument("--model_dir", default=None, help="默认 outputs/train/<run>/checkpoints/last/pretrained_model")
    parser.add_argument("--out_dir", default="outputs/eval_logged")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cameras", nargs="+", default=["top"], help="要和训练数据一致，比如 top right_wrist")
    args = parser.parse_args()

    model_dir = Path(args.model_dir or f"outputs/train/{args.run}/checkpoints/last/pretrained_model").expanduser()
    out = Path(args.out_dir).expanduser() / f"{args.run}_{args.mode}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    policy, pre, post = load_policy(model_dir, args.mode, args.device)
    env = AlohaEnv(task="transfer_cube", obs_type="pixels_agent_pos")

    logs, t0 = [], time.time()
    for i in range(args.n):
        logs.append(run_episode(env, policy, pre, post, args.seed + i, args.cameras))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{args.n} 回合，{time.time() - t0:.0f}s", flush=True)

    data = {k: np.stack([lg[k] for lg in logs]) for k in logs[0]}
    loose = (data["reward"] >= 4).any(axis=1)
    w = slice(EPISODE_LEN - STRICT_WINDOW, EPISODE_LEN)
    held = ((data["box"][:, w, 2] > 0.1) & ~data["table"][:, w]).all(axis=1)
    strict = held & ~data["right"][:, w].any(axis=1)
    dropped = loose & data["table"][:, w].any(axis=1)   # 曾经算成功、最后方块又回到桌上
    np.savez_compressed(out, seeds=np.arange(args.seed, args.seed + args.n), loose=loose, strict=strict, held=held, **data)
    print(f"\n{args.run} {args.mode}：宽松成功 {loose.sum()}/{args.n}（{loose.mean():.1%}），"
          f"严格成功 {strict.sum()}/{args.n}（{strict.mean():.1%}），拿住 {held.sum()}/{args.n}（{held.mean():.1%}），"
          f"宽松成功但最后掉回桌上 {dropped.sum()} 次，记录在 {out}")


if __name__ == "__main__":
    main()
