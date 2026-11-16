"""
数据加载。把 LeRobot 的 PushT 数据集包装成 PyTorch 能用的 Dataset。

11/10 加了 chunk 参数（动作分块）：chunk=1 时和原来一样，只给「这一帧的动作」；
chunk=K 时给「从这一帧开始的 K 个动作」，形状 (K, 2)。快到一条示范结尾、不够 K 个时，用最后一个动作补齐。

运行（检查一批数据的形状）：
  python data.py
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset


class PushTBC(Dataset):
    def __init__(self, repo_id="lerobot/pusht", chunk=1):
        self.ds = LeRobotDataset(repo_id)
        self.chunk = chunk

        # 只读表格部分（不解码图像），很快
        actions = np.stack([np.asarray(a) for a in self.ds.hf_dataset["action"]]).astype(np.float32)
        states = np.stack([np.asarray(s) for s in self.ds.hf_dataset["observation.state"]]).astype(np.float32)
        both = np.concatenate([actions, states])
        self.low = torch.tensor(both.min(axis=0))
        self.high = torch.tensor(both.max(axis=0))

        # 动作分块要用：所有动作（已归一化），以及每一帧所在示范的最后一帧是第几帧
        self.actions = self.normalize(torch.from_numpy(actions))          # (N, 2)
        ep_index = np.asarray(self.ds.hf_dataset["episode_index"]).reshape(-1)
        last_of_episode = {}
        for i, ep in enumerate(ep_index):
            last_of_episode[int(ep)] = i                                   # 同一条示范里越往后越大，最后留下的就是最后一帧
        self.episode_last = np.array([last_of_episode[int(ep)] for ep in ep_index])

    def normalize(self, x):
        """像素坐标 → [-1, 1]。"""
        return (x - self.low) / (self.high - self.low) * 2 - 1

    def unnormalize(self, y):
        """[-1, 1] → 像素坐标。"""
        return (y + 1) / 2 * (self.high - self.low) + self.low

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        frame = self.ds[i]                                     # 解码第 i 帧图像
        # 从第 i 帧开始的 chunk 个下标，超过这条示范最后一帧的部分，都用最后一帧代替
        idx = np.minimum(np.arange(i, i + self.chunk), self.episode_last[i])
        return {
            "image": frame["observation.image"],                       # (3, 96, 96)，0~1
            "state": self.normalize(frame["observation.state"]),       # (2,)，-1~1
            "action": self.actions[idx],                               # (chunk, 2)，-1~1
        }


if __name__ == "__main__":
    for chunk in (1, 16):
        data = PushTBC(chunk=chunk)
        batch = next(iter(DataLoader(data, batch_size=64, shuffle=True, num_workers=4)))
        print(f"chunk={chunk}:", {k: tuple(v.shape) for k, v in batch.items()})
