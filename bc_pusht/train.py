"""
训练循环。用 data.py 的数据集和 model.py 的模型，训练一个行为克隆策略。

11/10 起可以用开关做对比实验（每次一个，名字用 --out 区分）：
  python train.py --out bc_base.pt                      # 原版：图像 + 位置，只预测下一步
  python train.py --no_state --out bc_nostate.pt        # 拿掉位置输入：没得抄，只能看图
  python train.py --delta --out bc_delta.pt             # 预测「往哪边挪多少」（action - state），而不是目标位置
  python train.py --chunk 16 --out bc_chunk16.pt        # 动作分块：一次预测接下来 16 步
"""
import argparse
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import PushTBC
from model import BCPolicy

DELTA_SCALE = 10.0   # 归一化后的偏移量大约只有 ±0.1，乘 10 放大到和目标位置差不多的量级

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--no_state", action="store_true", help="不把推杆位置作为输入")
parser.add_argument("--delta", action="store_true", help="预测偏移量 action - state，而不是目标位置")
parser.add_argument("--chunk", type=int, default=1, help="一次预测几步动作")
parser.add_argument("--seed", type=int, default=0, help="随机种子：决定初始权重和每轮打乱的顺序")
parser.add_argument("--out", default="bc_pusht.pt")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)

data = PushTBC(chunk=args.chunk)
loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=4)
model = BCPolicy(use_state=not args.no_state, chunk=args.chunk).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

print(f"样本数 {len(data)}，每轮 {len(loader)} 批，设备 {device}，设置 {vars(args)}")
for epoch in range(args.epochs):
    model.train()
    total_loss, n_batches, t0 = 0.0, 0, time.time()
    for batch in loader:
        image = batch["image"].to(device)     # (B, 3, 96, 96)
        state = batch["state"].to(device)     # (B, 2)
        action = batch["action"].to(device)   # (B, chunk, 2)，示范里的「标准答案」
        if args.delta:
            # 标准答案换成「从现在的位置出发，要挪多少」，state 在第 1 维上复制 chunk 份来相减
            action = (action - state.unsqueeze(1)) * DELTA_SCALE

        # ==================== 你写的训练核心 ====================
        pred = model(image, state)
        loss = F.mse_loss(pred, action)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # =======================================================

        total_loss += loss.item()
        n_batches += 1

    print(f"第 {epoch + 1:2d}/{args.epochs} 轮  平均 loss {total_loss / n_batches:.4f}  用时 {time.time() - t0:.0f}s")

# 存模型和设置。评估时要知道：用没用位置、是不是偏移量、一次预测几步、归一化范围
torch.save({"model": model.state_dict(), "low": data.low, "high": data.high,
            "use_state": not args.no_state, "delta": args.delta, "chunk": args.chunk,
            "delta_scale": DELTA_SCALE, "seed": args.seed}, args.out)
print(f"模型存到了 {args.out}")
