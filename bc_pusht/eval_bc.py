"""
评估。把训好的 BC 模型放进 PushT 仿真里，让它自己推 T 形块，统计成功率和最高奖励。

运行：
  python eval_bc.py --ckpt bc_nostate.pt                # 评估某个模型（它的设置会从存档里读出来）
  python eval_bc.py --ckpt bc_chunk16.pt --n_exec 8     # 动作分块：每次预测 16 步，执行前 8 步再重新预测
  python eval_bc.py --stay                              # 基线：推杆每一步都停在原地，什么都不做
  加 --video 3 存前 3 回合的视频

成功的定义和 LeRobot 一样：环境自己判定（重合面积超过 95%），一回合最多 300 步，第 i 回合 seed = 1000 + i。
"""
import argparse
import time

import gymnasium as gym
import gym_pusht  # noqa: F401  导入它，gym.make 才认识 "gym_pusht/PushT-v0"
import imageio
import numpy as np
import torch

from model import BCPolicy


def to_model_input(obs, low, high, device):
    """把环境给的观测，变成和训练时一模一样的格式。"""
    img = torch.from_numpy(obs["pixels"]).float() / 255.0                    # (96, 96, 3)，0~1
    img = img.permute(2, 0, 1).unsqueeze(0).to(device)                      # (1, 3, 96, 96)
    state = torch.from_numpy(obs["agent_pos"]).float()
    state = ((state - low) / (high - low) * 2 - 1).unsqueeze(0).to(device)  # (1, 2)，-1~1
    return img, state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="bc_pusht.pt")
    parser.add_argument("--n", type=int, default=100, help="评估多少回合")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--n_exec", type=int, default=None, help="每次预测出来的动作执行几步；默认 min(8, chunk)")
    parser.add_argument("--stay", action="store_true", help="基线：不用模型，每一步都让推杆停在原地")
    parser.add_argument("--video", type=int, default=0, help="把前几回合存成视频")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.stay:
        ckpt = torch.load(args.ckpt, map_location=device)
        low, high = ckpt["low"].cpu(), ckpt["high"].cpu()     # 归一化在 CPU 上做：环境给的观测本来就在 CPU 上
        use_state, delta = ckpt.get("use_state", True), ckpt.get("delta", False)
        chunk, delta_scale = ckpt.get("chunk", 1), ckpt.get("delta_scale", 10.0)
        model = BCPolicy(use_state=use_state, chunk=chunk).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        n_exec = args.n_exec or min(8, chunk)
        print(f"模型设置：用位置输入 {use_state}，预测偏移量 {delta}，一次预测 {chunk} 步，每次执行 {n_exec} 步")

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", max_episode_steps=300,
                   render_mode="rgb_array")

    successes, max_rewards, t0 = [], [], time.time()
    for i in range(args.n):
        obs, _ = env.reset(seed=args.seed + i)
        success, max_reward, frames, queue = False, 0.0, [], []
        while True:
            if i < args.video:
                frames.append(env.render())
            if args.stay:
                action = obs["agent_pos"].copy()                  # 目标就是自己现在的位置：原地不动
            else:
                if not queue:                                     # 上一次预测的动作用完了，看新画面重新预测
                    img, state = to_model_input(obs, low, high, device)
                    with torch.no_grad():
                        pred = model(img, state)[0].cpu()         # (chunk, 2)
                    if delta:
                        pred = state.cpu() + pred / delta_scale   # 偏移量加回到现在的位置上，得到目标位置（仍是 -1~1）
                    pixels = (pred + 1) / 2 * (high - low) + low  # 换回像素坐标
                    queue = list(pixels[:n_exec].numpy())         # 只排队执行前 n_exec 步
                action = queue.pop(0)
            obs, reward, terminated, truncated, info = env.step(action)
            success = success or bool(info["is_success"])
            max_reward = max(max_reward, float(reward))
            if terminated or truncated:
                break
        successes.append(success)
        max_rewards.append(max_reward)
        if i < args.video:
            imageio.mimsave(f"video_{i:03d}.mp4", frames, fps=10, macro_block_size=1)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{args.n} 回合，目前成功 {sum(successes)}，平均最高奖励 {np.mean(max_rewards):.2f}，"
                  f"用时 {time.time() - t0:.0f}s", flush=True)

    k, n = sum(successes), len(successes)
    mr = np.array(max_rewards)
    name = "原地不动基线" if args.stay else args.ckpt
    print(f"\n{name}：成功率 {k}/{n} = {k / n:.1%}，最高奖励 平均 {mr.mean():.2f} / 中位数 {np.median(mr):.2f}，"
          f"超过 0.5 的 {int((mr > 0.5).sum())} 回合，超过 0.8 的 {int((mr > 0.8).sum())} 回合")


if __name__ == "__main__":
    main()
