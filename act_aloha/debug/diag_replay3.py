"""排查第三步：同一个进程里，先不跑第 1 遍、直接重放；再跑一遍第 1 遍后重放。看偏差是不是只在「跑过第 1 遍」之后出现。
用法：python act_aloha/diag_replay3.py"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import numpy as np
import gym_aloha.tasks.sim as sim_module
from gen_scripted_demos import EPISODE_LEN, JointTask, make_env, rollout_ee, replay_joint

ep = np.load(Path("data/scripted_raw/episode_0001.npz").expanduser())

def replay_saved():
    sim_module.BOX_POSE[0] = ep["box_pose"]
    env = make_env(JointTask([]), "bimanual_viperx_transfer_cube.xml")
    ts = env.reset(); q = []
    for t in range(EPISODE_LEN):
        q.append(ts.observation["qpos"].copy()); ts = env.step(ep["action"][t])
    return np.array(q)

def diff(a, b):
    d = np.abs(a - b).max(axis=1); idx = np.where(d > 1e-9)[0]
    return f"{d.max():.1e}" + (f"（第 {idx[0]} 步开始）" if len(idx) else "")

qA = replay_saved()
print("A 直接重放存档动作 vs 存档：", diff(qA, ep["qpos"]))
qA2 = replay_saved()
print("A' 再来一次 vs A：", diff(qA2, qA))
jt, bp, _ = rollout_ee(int(ep["seed"]))
print("重新跑第 1 遍：动作 vs 存档", np.abs(np.array(jt[:-1]) - ep["action"]).max(), "| 方块 vs 存档", np.abs(bp - ep["box_pose"]).max())
_, qC, _, _ = replay_joint(jt, bp)
print("C 跑完第 1 遍后，用生成脚本的重放函数 vs 存档：", diff(qC, ep["qpos"]), "| vs A：", diff(qC, qA))
qD = replay_saved()
print("D 跑完第 1 遍后，再直接重放存档动作 vs A：", diff(qD, qA), "| vs 存档：", diff(qD, ep["qpos"]))
