"""
用脚本专家在 gym_aloha 里生成「递方块」示范（第一步：只跑通、统计成功率、存最少的信息）。

流程和 ACT 原版 record_sim_episodes.py 一样，分两遍：
  第 1 遍：末端执行器环境里跑脚本专家（拽着手走），记下每一步的 14 个关节角，夹爪换成下达的开合命令。
  第 2 遍：关节环境里，把这串关节角当作动作重放；成败按这一遍判断。

和原版的不同：
  1. 用 gym_aloha 里的任务类，自己搭 dm_control 环境（gym_aloha 的 AlohaEnv 没开放末端执行器版本）。
  2. 方块位置用 seed 生成（第 i 条用 seed_start + i），可复现。
  3. 成败不看奖励，看「交接真的完成了没有」（见 handover_ok）。gym_aloha 的奖励只要左手一根手指碰到方块、
     方块又离开桌面就给满分 4，方块随后掉回桌上也不管；我们第一版示范就是这样「全部成功」、实际全部掉落的。
  4. 这里不存图像，只存「重放所需的最少信息」：方块位姿 + 400 步关节动作 + 关节状态。
     MuJoCo 是确定性的，同样的方块位姿 + 同样的动作，重放出来的画面一模一样，
     所以明天转 LeRobot 格式时再重放一遍渲染图像即可。存原始图像每条约 370 MB，200 条就是 70 多 GB。

用法：
  python act_aloha/gen_scripted_demos.py --num 20 --preview 2
输出：
  data/scripted_raw/episode_XXXX.npz   每条示范一个文件
  data/scripted_raw/summary.json         成功率统计
  data/scripted_raw/preview_XXXX.png     前几条的关键帧拼图（用来肉眼检查）
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # 无窗口渲染，必须在 import dm_control 之前设置

import numpy as np
from dm_control import mujoco
from dm_control.rl import control

import gym_aloha.tasks.sim as sim_module  # 注意：要改的是这个模块里的 BOX_POSE 列表
from gym_aloha.constants import ASSETS_DIR, DT, normalize_puppet_gripper_position
from gym_aloha.tasks.sim import TransferCubeTask
from gym_aloha.tasks.sim_end_effector import TransferCubeEndEffectorTask
from scripted_expert import PickAndTransferPolicy

EPISODE_LEN = 400          # 和 HF 数据集一致：每条 400 帧，50 fps，8 秒
PREVIEW_STEPS = [0, 90, 170, 220, 310, 399]
STRICT_WINDOW = 50         # 最后 50 步（1 秒）都稳稳拿在左手里才算成功   # 拼图里看哪几帧：开始/到方块上方/夹住/送到交接点/交接/结束

# 末端执行器环境里，mocap「把手」和夹爪之间是一根软弹簧（weld 约束）。原文件里设得很软（solimp .25 .25），
# 在我们装的 MuJoCo 版本里手跟不上目标、夹爪会歪，脚本专家只有约 15%~45% 成功（实测 5/30、9/20）。
# 把弹簧调硬后 30/30 成功。这只影响第 1 遍（只是用来把末端轨迹翻译成关节角的工具），
# 数据集真正来自第 2 遍的关节环境，那个环境没有任何改动，和评估时用的是同一个。
WELD_ORIG = 'solref="0.01 1" solimp=".25 .25 0.001"'
WELD_STIFF = 'solref="0.01 1" solimp=".9 .95 0.001"'


def halton(i, base):
    """Halton 低差异序列的第 i 个数（i 从 1 开始），落在 [0, 1)。前 n 个点会比随机抽样更均匀地铺满区间。"""
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def halton_box_pose(i):
    """第 i 条示范（i 从 0 开始）的方块位姿：x 用以 2 为底、y 用以 3 为底的 Halton 序列，范围和 sample_box_pose 一样。
    前 10 条、前 20 条都各自比较均匀地铺满整个方块范围。"""
    xy = np.array([0.0, 0.4]) + 0.2 * np.array([halton(i + 1, 2), halton(i + 1, 3)])
    return np.concatenate([xy, [0.05], [1.0, 0.0, 0.0, 0.0]])


def sample_box_pose(seed):
    """方块初始位姿，范围和 gym_aloha.utils.sample_box_pose 完全一样（评估时也用这个范围）：
    x ∈ [0, 0.2]，y ∈ [0.4, 0.6]，z = 0.05，不旋转。
    区别：原函数用 np.random.RandomState(seed)，相邻的 seed 有时抽出几乎一样的位置（实测 100003~100005）；
    这里用 np.random.default_rng(seed)，相邻 seed 之间相互独立。"""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.0, 0.4], [0.2, 0.6])
    return np.concatenate([xy, [0.05], [1.0, 0.0, 0.0, 0.0]])


def contacts(physics):
    """返回 (左手任一手指碰方块, 右手任一手指碰方块, 方块碰桌子)。两根手指都算，接触对的先后顺序也不限。"""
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


def handover_ok(box_z, right_touch, table_touch):
    """严格成功（和 eval_logged.py 同一个标准）：最后 STRICT_WINDOW 步每一步都满足
    方块离桌面高于 10 厘米、不碰桌子、右手已经松开。三个参数都是长度 400 的逐步记录。"""
    w = slice(-STRICT_WINDOW, None)
    return bool((np.asarray(box_z)[w] > 0.1).all() and not np.asarray(right_touch)[w].any()
                and not np.asarray(table_touch)[w].any())


# ---------- 两个环境 ----------

class SeededEETask(TransferCubeEndEffectorTask):
    """末端执行器版任务。原版每次重置用不受控的随机数放方块，这里改成按 seed 放，结果可复现。
    另外关掉渲染：第 1 遍不需要任何图像，省时间。"""

    def __init__(self):
        super().__init__(random=False)
        self.box_seed = None
        self.box_pose = None   # 给了就直接用（比如 Halton 布局），否则按 box_seed 随机抽

    def initialize_episode(self, physics):
        self.initialize_robots(physics)
        cube_pose = self.box_pose if self.box_pose is not None else sample_box_pose(self.box_seed)
        box_start_idx = physics.model.name2id("red_box_joint", "joint")
        np.copyto(physics.data.qpos[box_start_idx: box_start_idx + 7], cube_pose)
        # 跳过父类 TransferCubeEndEffectorTask 的 initialize_episode（它会再随机一次），直接调更上层
        super(TransferCubeEndEffectorTask, self).initialize_episode(physics)

    def get_observation(self, physics):
        # 和父类一样，只是不渲染图像
        obs = _observation_without_images(self, physics)
        obs["mocap_pose_left"] = np.concatenate([physics.data.mocap_pos[0], physics.data.mocap_quat[0]]).copy()
        obs["mocap_pose_right"] = np.concatenate([physics.data.mocap_pos[1], physics.data.mocap_quat[1]]).copy()
        obs["gripper_ctrl"] = physics.data.ctrl.copy()  # 夹爪下达的命令，重放时要用
        return obs


class JointTask(TransferCubeTask):
    """关节版任务（评估时用的就是它）。只渲染 cameras 里列出的相机，空列表就不渲染。"""

    def __init__(self, cameras=()):
        super().__init__(random=False)
        self.cameras = list(cameras)

    def get_observation(self, physics):
        obs = _observation_without_images(self, physics)
        for cam in self.cameras:
            obs["images"][cam] = physics.render(height=480, width=640, camera_id=cam)
        return obs


def _observation_without_images(task, physics):
    import collections
    obs = collections.OrderedDict()
    obs["qpos"] = task.get_qpos(physics)
    obs["qvel"] = task.get_qvel(physics)
    obs["env_state"] = task.get_env_state(physics)
    obs["images"] = {}
    return obs


def make_env(task, xml_name, stiff_weld=False):
    if stiff_weld:
        xml = (ASSETS_DIR / xml_name).read_text()
        assert WELD_ORIG in xml, "weld 参数和预期不一样，检查 gym_aloha 版本"
        xml = xml.replace(WELD_ORIG, WELD_STIFF)
        assets = {p.name: p.read_bytes() for p in ASSETS_DIR.iterdir() if p.is_file()}
        physics = mujoco.Physics.from_xml_string(xml, assets=assets)
    else:
        physics = mujoco.Physics.from_xml_path(str(ASSETS_DIR / xml_name))
    return control.Environment(physics, task, time_limit=float("inf"),
                               control_timestep=DT, n_sub_steps=None, flat_observation=False)


# ---------- 两遍 ----------

def rollout_ee(seed, box_pose=None):
    """第 1 遍：脚本专家在末端执行器环境里跑 400 步，返回关节轨迹、方块位姿、这一遍是否成功。
    box_pose 不给就按 seed 随机放方块。"""
    task = SeededEETask()
    task.box_seed = seed
    task.box_pose = box_pose
    env = make_env(task, "bimanual_viperx_end_effector_transfer_cube.xml", stiff_weld=True)
    ts = env.reset()
    episode = [ts]
    policy = PickAndTransferPolicy(inject_noise=False)
    for _ in range(EPISODE_LEN):
        ts = env.step(policy(ts))
        episode.append(ts)
    ee_success = max(t.reward for t in episode[1:]) == task.max_reward

    # 每一步的 14 个关节角（共 401 个），夹爪那两位换成「下达的开合命令」并归一化到 0~1
    joint_traj = [t.observation["qpos"].copy() for t in episode]
    for joint, t in zip(joint_traj, episode):
        ctrl = t.observation["gripper_ctrl"]
        joint[6] = normalize_puppet_gripper_position(ctrl[0])
        joint[6 + 7] = normalize_puppet_gripper_position(ctrl[2])

    box_pose = episode[0].observation["env_state"].copy()   # 第 0 步的方块位姿（xyz + 四元数）
    return joint_traj, box_pose, ee_success


def replay_joint(joint_traj, box_pose, cameras=()):
    """第 2 遍：关节环境里重放。必须先把方块位姿写进 BOX_POSE[0]，关节环境重置时会读它。"""
    sim_module.BOX_POSE[0] = box_pose
    task = JointTask(cameras)
    env = make_env(task, "bimanual_viperx_transfer_cube.xml")
    ts = env.reset()
    replay = [ts]
    box_z, right_touch, table_touch = [], [], []
    for t, action in enumerate(joint_traj):   # 401 个动作，所以会多出一步，下面截掉
        ts = env.step(action)
        replay.append(ts)
        if t < EPISODE_LEN:
            _, r, tb = contacts(env.physics)
            box_z.append(ts.observation["env_state"][2])
            right_touch.append(r)
            table_touch.append(tb)
    reward_success = max(t.reward for t in replay[1:]) == task.max_reward   # 旧标准，只留着对比
    success = handover_ok(box_z, right_touch, table_touch)

    # 和原版一样截断成 400 对：第 t 帧的观测，配上看到它之后下达的第 t 个动作
    # 存 float64（和仿真内部精度一致），这样转换时重放用的是一模一样的命令；写进数据集时再转 float32
    actions = np.array(joint_traj[:-1], dtype=np.float64)       # (400, 14)
    frames = replay[:EPISODE_LEN]                                # 400 个时间步
    qpos = np.array([t.observation["qpos"] for t in frames], dtype=np.float64)  # (400, 14)
    return actions, qpos, frames, success, reward_success


def save_preview(frames, path):
    """把几张关键帧缩小后横向拼成一张图。"""
    from PIL import Image
    tiles = [Image.fromarray(frames[s].observation["images"]["top"]).resize((320, 240)) for s in PREVIEW_STEPS]
    sheet = Image.new("RGB", (320 * len(tiles), 240))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (320 * i, 0))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=20, help="尝试生成多少条")
    parser.add_argument("--seed_start", type=int, default=100000, help="第 i 条用 seed_start + i 放方块")
    parser.add_argument("--out", type=str, default="data/scripted_raw")
    parser.add_argument("--preview", type=int, default=2, help="前几条额外保存关键帧拼图")
    parser.add_argument("--layout", choices=["random", "halton"], default="random",
                        help="方块位置：random 按 seed 随机抽；halton 用低差异序列均匀铺开（覆盖实验用）")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    records = []
    t_start = time.time()
    for i in range(args.num):
        seed = args.seed_start + i
        t0 = time.time()
        joint_traj, box_pose, ee_ok = rollout_ee(seed, halton_box_pose(i) if args.layout == "halton" else None)
        cams = ["top"] if i < args.preview else []
        actions, qpos, frames, ok, reward_ok = replay_joint(joint_traj, box_pose, cams)

        np.savez(out / f"episode_{i:04d}.npz", seed=seed, box_pose=box_pose,
                 action=actions, qpos=qpos, ee_success=ee_ok, success=ok, reward_success=reward_ok)
        if cams:
            save_preview(frames, out / f"preview_{i:04d}.png")

        records.append({"episode": i, "seed": seed, "box_xy": [round(float(v), 3) for v in box_pose[:2]],
                        "ee_success": bool(ee_ok), "reward_success": bool(reward_ok), "success": bool(ok)})
        print(f"[{i:04d}] seed={seed} box_xy={records[-1]['box_xy']} "
              f"第1遍奖励={'成功' if ee_ok else '失败'} 第2遍奖励={'成功' if reward_ok else '失败'} "
              f"第2遍真交接={'成功' if ok else '失败'} ({time.time() - t0:.1f}s)")

    n_ee = sum(r["ee_success"] for r in records)
    n_rw = sum(r["reward_success"] for r in records)
    n_ok = sum(r["success"] for r in records)
    summary = {"num": args.num, "layout": args.layout, "ee_success": n_ee, "replay_reward_success": n_rw, "replay_success": n_ok,
               "replay_success_rate": n_ok / args.num, "seconds": round(time.time() - t_start, 1),
               "episodes": records}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n第 1 遍奖励成功 {n_ee}/{args.num}，第 2 遍奖励成功 {n_rw}/{args.num}，"
          f"第 2 遍真交接成功 {n_ok}/{args.num}，"
          f"共 {summary['seconds']}s，结果在 {out}")


if __name__ == "__main__":
    main()
