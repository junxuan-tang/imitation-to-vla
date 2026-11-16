"""
把 gen_scripted_demos.py 存下的示范转成 LeRobot v3.0 数据集。

做法：对每条成功的示范，在关节环境里按存下的方块位姿 + 400 步动作重放一遍，这次打开顶部相机，
每一步把（图像、关节状态、动作）交给 LeRobot 的 add_frame，一条示范结束调 save_episode，
全部写完调 finalize。字段和 Hugging Face 上的 aloha_sim_transfer_cube_scripted 保持一致，
所以训练命令只需要把数据集换成这个，其余参数一个都不用改。

重放时会记录：重放出来的关节状态和生成时存下的差多少（理想情况是 0）。
重放没成功的示范会被跳过，不写进数据集。

用法：
  python act_aloha/convert_to_lerobot.py --num 200
输出：
  data/lerobot/scripted_own/   （本地 LeRobot 数据集，repo_id = local/aloha_scripted_own）
训练时：
  --dataset.repo_id=local/aloha_scripted_own --dataset.root=data/lerobot/scripted_own
  只用前 100 条：再加 --dataset.episodes='[0,1,...,99]'
加腕部相机（10/28）：
  python act_aloha/convert_to_lerobot.py --num 20 --cameras top right_wrist \
      --root data/lerobot/scripted_own_v2_wrist --repo_id local/aloha_scripted_own_v2_wrist
  每个相机多一个字段 observation.images.<相机名>，ACT 会对每个相机各提一份图像特征再拼在一起。
"""
import argparse
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import gym_aloha.tasks.sim as sim_module
from gen_scripted_demos import EPISODE_LEN, JointTask, contacts, handover_ok, make_env

FPS = 50
TASK = "Transfer the cube from the right arm to the left arm."
MOTORS = [
    "left_waist", "left_shoulder", "left_elbow", "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate", "left_gripper",
    "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]
# 和 HF 数据集 meta/info.json 里的 features 一致（episode_index、timestamp 这些由 LeRobot 自动生成，不用写）
def make_features(cameras):
    feats = {f"observation.images.{cam}": {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channel"]}
             for cam in cameras}
    feats.update({
        "observation.state": {"dtype": "float32", "shape": [14], "names": {"motors": MOTORS}},
        "action": {"dtype": "float32", "shape": [14], "names": {"motors": MOTORS}},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    })
    return feats


FEATURES = make_features(["top"])   # 只用顶部相机时的字段（make_mix_dataset.py 也用这个）


def replay_with_images(box_pose, actions, cameras=("top",)):
    """按方块位姿 + 400 个动作重放，返回每一步动作之前看到的图像（每个相机一个列表）和关节状态，以及是否真交接成功（handover_ok）。"""
    sim_module.BOX_POSE[0] = box_pose
    task = JointTask(cameras=list(cameras))
    env = make_env(task, "bimanual_viperx_transfer_cube.xml")
    ts = env.reset()
    images, qpos = {cam: [] for cam in cameras}, []
    box_z, right_touch, table_touch = [], [], []
    for t in range(EPISODE_LEN):
        for cam in cameras:
            images[cam].append(ts.observation["images"][cam])   # 第 t 帧的观测……
        qpos.append(ts.observation["qpos"].copy())
        ts = env.step(actions[t])                       # ……看到它之后执行第 t 个动作
        _, r, tb = contacts(env.physics)
        box_z.append(ts.observation["env_state"][2])
        right_touch.append(r)
        table_touch.append(tb)
    return images, np.array(qpos), handover_ok(box_z, right_touch, table_touch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, default="data/scripted_raw")
    parser.add_argument("--root", type=str, default="data/lerobot/scripted_own")
    parser.add_argument("--repo_id", type=str, default="local/aloha_scripted_own")
    parser.add_argument("--num", type=int, default=200, help="最多写入多少条成功的示范")
    parser.add_argument("--overwrite", action="store_true", help="目标目录已存在时先删掉")
    parser.add_argument("--cameras", nargs="+", default=["top"], help="要渲染哪些相机，比如 top right_wrist")
    args = parser.parse_args()

    raw = Path(args.raw).expanduser()
    root = Path(args.root).expanduser()
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} 已存在。确认要重写就加 --overwrite")
        shutil.rmtree(root)

    files = sorted(raw.glob("episode_*.npz"))
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=FPS, features=make_features(args.cameras), root=root,
        robot_type="aloha", use_videos=True, image_writer_threads=4,
    )

    written, skipped, t_start = 0, 0, time.time()
    max_err, failed_replay = 0.0, []
    for f in files:
        if written >= args.num:
            break
        ep = np.load(f)
        if not bool(ep["success"]):
            skipped += 1
            continue
        t0 = time.time()
        images, qpos, ok = replay_with_images(ep["box_pose"], ep["action"], args.cameras)
        # 数据集里的观测和动作都来自这一次重放，所以哪怕和生成时有细微差别，数据本身也是自洽的；
        # 这里只记录差多少（用来排查可复现性），真正的硬要求是这一次重放必须成功。
        err = float(np.abs(qpos - ep["qpos"]).max())
        max_err = max(max_err, err)
        if not ok:
            failed_replay.append(f.name)
            print(f"[跳过] {f.name}: 生成时成功，这次重放却失败了（关节最大偏差 {err:.2e}）")
            continue

        for t in range(EPISODE_LEN):
            frame = {f"observation.images.{cam}": images[cam][t] for cam in args.cameras}
            dataset.add_frame({
                **frame,
                "observation.state": qpos[t].astype(np.float32),
                "action": ep["action"][t].astype(np.float32),
                "next.done": np.array([t == EPISODE_LEN - 1]),
                "task": TASK,
            })
        dataset.save_episode()
        written += 1
        print(f"[{written:03d}] {f.name} seed={int(ep['seed'])} 关节偏差 {err:.1e} 写入完成 ({time.time() - t0:.1f}s)")

    dataset.finalize()
    print(f"\n写入 {written} 条，跳过生成时失败的 {skipped} 条、重放时失败的 {len(failed_replay)} 条 {failed_replay}，"
          f"重放与生成的关节最大偏差 {max_err:.1e}，共 {time.time() - t_start:.0f}s，数据集在 {root}")
    if written < args.num:
        print(f"注意：成功的示范不够 {args.num} 条，先用 gen_scripted_demos.py 多生成一些")


if __name__ == "__main__":
    main()
