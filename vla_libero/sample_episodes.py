"""从 lerobot/libero 的 1693 条示范里，用固定种子随机抽 10%（169 条），给小数据对照实验用。
用法：python vla_libero/sample_episodes.py [比例]   输出 outputs/episodes_10pct.json
"""
import json, random, sys
from pathlib import Path

frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
random.seed(0)
picked = sorted(random.sample(range(1693), round(1693 * frac)))
out = Path(f"outputs/episodes_{round(frac * 100)}pct.json")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(picked))
print(out, len(picked), "episodes")
