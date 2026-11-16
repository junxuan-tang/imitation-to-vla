"""排查：同一条示范重放几次，关节状态是否完全一样？渲染相机会不会影响结果？
用法：python act_aloha/diag_replay.py"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import numpy as np, mujoco, dm_control
import gym_aloha.tasks.sim as sim_module
from gen_scripted_demos import EPISODE_LEN, JointTask, make_env, rollout_ee, replay_joint

print("mujoco", mujoco.__version__, "| dm_control", getattr(dm_control, "__version__", "?"))
ep = np.load(Path("data/scripted_raw/episode_0000.npz").expanduser())

def replay(actions, cams):
    sim_module.BOX_POSE[0] = ep["box_pose"]
    env = make_env(JointTask(cams), "bimanual_viperx_transfer_cube.xml")
    ts = env.reset(); q = []
    for t in range(EPISODE_LEN):
        q.append(ts.observation["qpos"].copy()); ts = env.step(actions[t])
    return np.array(q)

def first_diverge(a, b, tol=1e-6):
    d = np.abs(a - b).max(axis=1); idx = np.where(d > tol)[0]
    return f"最大偏差 {d.max():.1e}，第一次超过 {tol} 在第 {idx[0]} 步" if len(idx) else "完全一致"

a32 = ep["action"]
q_a = replay(a32, []); q_b = replay(a32, []); q_c = replay(a32, ["top"])
print("不渲染 vs 不渲染：", first_diverge(q_a, q_b))
print("不渲染 vs 渲染：  ", first_diverge(q_a, q_c))
print("这次重放 vs 存档：", first_diverge(q_a, ep["qpos"]))
jt, bp, _ = rollout_ee(int(ep["seed"]))
print("重新生成的方块位姿 vs 存档：", np.abs(bp - ep["box_pose"]).max())
print("重新生成的动作 vs 存档：", np.abs(np.array(jt[:-1], dtype=np.float32) - a32).max())
_, q64, _, _ = replay_joint(jt, bp)
print("float64 动作重放 vs float32 动作重放：", first_diverge(q64, q_a))
