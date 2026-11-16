"""
模型。最简单的行为克隆策略：看一张图（可选再加推杆位置），输出接下来 chunk 步的动作。

  图像 (3, 96, 96) ──CNN──> 256 维特征 ─┐
                                        ├─拼接─> MLP ──> 动作 (chunk, 2)
  状态 (2,)（use_state=False 时不用）───┘

11/10 加了两个参数：
  use_state：要不要把推杆位置作为输入（用来检验「抄答案」问题）
  chunk：一次预测几步动作（动作分块）

运行（只检查形状）：python model.py
"""
import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    def __init__(self, state_dim=2, action_dim=2, use_state=True, chunk=1):
        super().__init__()
        self.use_state, self.chunk, self.action_dim = use_state, chunk, action_dim

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),     # (32, 48, 48)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),    # (64, 24, 24)
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # (128, 12, 12)
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # (128, 6, 6)
            nn.Flatten(),                                                        # 4608
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(),                              # 256
        )
        head_in = 256 + (state_dim if use_state else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, chunk * action_dim),   # 一次输出 chunk 个动作，拉平成一条
        )

    def forward(self, image, state):
        """image: (B, 3, 96, 96)，state: (B, 2)，返回 (B, chunk, 2)。"""
        x = self.cnn(image)                                  # (B, 256)
        if self.use_state:
            x = torch.cat([x, state], dim=1)                 # (B, 258)
        out = self.head(x)                                   # (B, chunk * 2)
        return out.view(-1, self.chunk, self.action_dim)     # 拉平的一条再折回 (B, chunk, 2)


if __name__ == "__main__":
    for kw in ({}, {"use_state": False}, {"chunk": 16}):
        m = BCPolicy(**kw)
        out = m(torch.rand(64, 3, 96, 96), torch.rand(64, 2))
        print(kw or "默认", "→ 输出", tuple(out.shape), f"参数量 {sum(p.numel() for p in m.parameters()):,}")
