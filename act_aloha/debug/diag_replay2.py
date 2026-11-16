"""排查第二步：同一条示范，在「什么都没导入」和「导入 torch / av / LeRobot 之后」分别重放，看结果会不会变。
怀疑点：某些库加载时会改 CPU 的浮点模式（把极小的「次正规数」直接当成 0，叫 FTZ/DAZ），
MuJoCo 的计算结果就会有极细微的不同，再被接触放大。
用法：python act_aloha/diag_replay2.py"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import numpy as np
import gym_aloha.tasks.sim as sim_module
from gen_scripted_demos import EPISODE_LEN, JointTask, make_env

ep = np.load(Path("data/scripted_raw/episode_0001.npz").expanduser())

def denormals_kept():
    return bool((np.array([5e-324]) * 1.0)[0] != 0)   # 被当成 0 说明 FTZ/DAZ 被打开了

def check(stage):
    sim_module.BOX_POSE[0] = ep["box_pose"]
    env = make_env(JointTask([]), "bimanual_viperx_transfer_cube.xml")
    ts = env.reset(); q = []
    for t in range(EPISODE_LEN):
        q.append(ts.observation["qpos"].copy()); ts = env.step(ep["action"][t])
    err = np.abs(np.array(q) - ep["qpos"]).max()
    print(f"{stage:<28} 次正规数保留={denormals_kept()}  重放 vs 存档 最大偏差={err:.1e}")

check("什么都没导入")
import torch  # noqa: E402
check("导入 torch 之后")
import av  # noqa: E402
check("再导入 av 之后")
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402,F401
check("再导入 LeRobot 之后")
