"""
第一步：看懂 PushT 数据。这个文件只打印信息、存一张图，不训练任何东西。

运行：
  python explore_pusht.py

要回答的三个问题：
  1. 一共多少条示范、多少帧？每秒几帧？每条示范多长？
  2. 取出一帧，里面有哪些字段？每个字段什么形状、什么类型？
  3. 动作和状态的取值范围是多少？两者是什么关系？
"""
import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 打开数据集。本机已经缓存过，不会重新下载。
# ds 可以当成一个很长的列表：ds[i] 就是第 i 帧（所有示范首尾相接排在一起）。
ds = LeRobotDataset("lerobot/pusht")

# ---------- 问题 1：规模 ----------
print("===== 1. 规模 =====")
print("示范条数:", ds.meta.total_episodes)
print("总帧数:", len(ds))
print("每秒帧数 fps:", ds.fps, "（采样频率：每秒记录几次，不是每条示范多少帧）")

# 每条示范在 ds 里占第 from 到第 to-1 帧，长度 = to - from
lengths = []
for ep in range(ds.meta.total_episodes):
    row = ds.meta.episodes[ep]
    lengths.append(row["dataset_to_index"] - row["dataset_from_index"])
print(f"每条示范的帧数：最短 {min(lengths)}，最长 {max(lengths)}，平均 {np.mean(lengths):.0f}"
      f"（平均约 {np.mean(lengths) / ds.fps:.1f} 秒）")

# ---------- 问题 2：一帧里有什么 ----------
print("\n===== 2. 第 0 帧里的字段 =====")
frame = ds[0]   # 一个字典：字段名 -> 值
for key, value in frame.items():
    if hasattr(value, "shape"):            # 张量（tensor）有形状
        print(f"{key:24s} 形状 {str(tuple(value.shape)):14s} 类型 {value.dtype}")
    else:                                   # 其他，比如任务描述字符串
        print(f"{key:24s} 值 {value!r}")

# 把这一帧的图像存下来，看看模型看到的是什么
img = frame["observation.image"]                         # (3, 96, 96)，0~1 的小数
img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)   # 换成 (96, 96, 3)、0~255 才能存成图片
Image.fromarray(img).resize((384, 384), Image.NEAREST).save("frame0.png")
print("第 0 帧的图像存到了 frame0.png（放大到 384x384 方便看）")

# ---------- 问题 3：取值范围 ----------
print("\n===== 3. 动作和状态的范围 =====")
# ds[i] 每次都要解码视频，取几万帧会很慢；hf_dataset 是不含图像的表格，可以直接取整列
actions = np.stack([np.asarray(a) for a in ds.hf_dataset["action"]])
states = np.stack([np.asarray(s) for s in ds.hf_dataset["observation.state"]])
print("action 形状", actions.shape, " 每一维最小", actions.min(0).round(1), " 最大", actions.max(0).round(1))
print("state  形状", states.shape, " 每一维最小", states.min(0).round(1), " 最大", states.max(0).round(1))

# 看第 0 条示范的前 8 帧：状态（现在在哪）和动作（要去哪）并排
print("\n第 0 条示范前 8 帧：  state（现在在哪）      action（下一步要去哪）")
for t in range(8):
    print(f"  第 {t} 帧   {states[t].round(1)}      {actions[t].round(1)}")
