"""
把人类示范和脚本示范按指定条数混成一个新的 LeRobot 数据集（数据配比实验用）。

为什么不直接用 LeRobot 自带的 merge_datasets：它要求两个数据集的 features 描述一字不差，
而 HF 上的数据集和我们自己写的数据集在描述格式上有细微差别（HF 的每个字段多了一个 "fps"，
视频字段叫 "video_info" 而我们的叫 "info"），会被判定为不兼容。
所以这里逐帧读出来，按我们自己的格式重新写一个新数据集。

两边都是「从视频解码 → 重新编码」，各多压缩一次，处理方式相同，不会让某一边吃亏。

用法（默认 50 条人类 + 50 条脚本）：
  python act_aloha/make_mix_dataset.py
训练时：
  --dataset.repo_id=local/aloha_mix_h50_s50 --dataset.root=data/lerobot/mix_h50_s50
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from convert_to_lerobot import FEATURES, FPS, TASK


def copy_episodes(src, n_episodes, dst, name):
    """把 src 的前 n_episodes 条逐帧写进 dst。"""
    if src.meta.total_episodes < n_episodes:
        raise SystemExit(f"{name} 只有 {src.meta.total_episodes} 条，不够 {n_episodes} 条")
    for ep in range(n_episodes):
        t0 = time.time()
        row = src.meta.episodes[ep]
        start, end = row["dataset_from_index"], row["dataset_to_index"]
        for idx in range(start, end):
            item = src[idx]
            img = (item["observation.images.top"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            dst.add_frame({
                "observation.images.top": img,                        # (480, 640, 3) uint8
                "observation.state": item["observation.state"].numpy().astype(np.float32),
                "action": item["action"].numpy().astype(np.float32),
                "next.done": np.array([idx == end - 1]),
                "task": TASK,
            })
        dst.save_episode()
        print(f"{name} 第 {ep:03d} 条，{end - start} 帧 ({time.time() - t0:.1f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_human", type=int, default=50)
    parser.add_argument("--n_scripted", type=int, default=50)
    parser.add_argument("--human_repo", type=str, default="lerobot/aloha_sim_transfer_cube_human")
    parser.add_argument("--human_root", type=str, default=None, help="不填就用 Hugging Face 缓存")
    parser.add_argument("--scripted_repo", type=str, default="local/aloha_scripted_own")
    parser.add_argument("--scripted_root", type=str, default="data/lerobot/scripted_own")
    parser.add_argument("--out_root", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    name = f"mix_h{args.n_human}_s{args.n_scripted}"
    out = Path(args.out_root or f"data/lerobot/{name}").expanduser()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} 已存在。确认要重写就加 --overwrite")
        shutil.rmtree(out)

    human = LeRobotDataset(args.human_repo, root=args.human_root)
    scripted = LeRobotDataset(args.scripted_repo, root=Path(args.scripted_root).expanduser())
    for src, label in [(human, "人类"), (scripted, "脚本")]:
        assert src.fps == FPS, f"{label}数据集 fps={src.fps}，应为 {FPS}"
        for key in ["observation.state", "action"]:
            assert list(src.meta.features[key]["shape"]) == [14], f"{label}数据集 {key} 形状不对"

    dst = LeRobotDataset.create(repo_id=f"local/aloha_{name}", fps=FPS, features=FEATURES, root=out,
                                robot_type="aloha", use_videos=True, image_writer_threads=4)
    t_start = time.time()
    copy_episodes(human, args.n_human, dst, "人类")
    copy_episodes(scripted, args.n_scripted, dst, "脚本")
    dst.finalize()
    print(f"\n完成：人类 {args.n_human} 条（编号 0~{args.n_human - 1}）+ 脚本 {args.n_scripted} 条"
          f"（编号 {args.n_human}~{args.n_human + args.n_scripted - 1}），共 {time.time() - t_start:.0f}s，在 {out}")


if __name__ == "__main__":
    main()
