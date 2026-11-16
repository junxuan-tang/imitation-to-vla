"""对比自己生成的数据集和 HF 上 aloha_sim_transfer_cube_scripted 的统计量（均值、标准差）。
用法：python act_aloha/compare_stats.py"""
import glob
import json
import os

import numpy as np

hf_path = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/lerobot/hub/datasets--lerobot--aloha_sim_transfer_cube_scripted/snapshots/*/meta/stats.json"))[0]
own_path = os.path.expanduser("data/lerobot/scripted_own/meta/stats.json")
hf, own = json.load(open(hf_path)), json.load(open(own_path))

np.set_printoptions(precision=3, suppress=True, linewidth=150)
for key in ["action", "observation.state"]:
    for s in ["mean", "std"]:
        a, b = np.array(hf[key][s]), np.array(own[key][s])
        print(f"{key} {s}\n  HF : {a}\n  own: {b}\n  差 : {b - a}")
