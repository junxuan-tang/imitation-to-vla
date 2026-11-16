"""从 LIBERO-Plus 的约一万个扰动任务里抽样：每个套件 × 每类扰动随机抽 25 个任务（固定种子）。
需要在 LIBERO-Plus 的环境变量下运行（见 SETUP.md）：
  python vla_libero/libero_plus/make_sample.py      输出 outputs/libero_plus_sample.txt，每行「套件|扰动类别|[任务编号...]」
"""
import json, os, random
from libero.libero import benchmark

K = 25
random.seed(0)
root = os.environ["LIBERO_PLUS_ROOT"]   # 克隆下来的 LIBERO-Plus 目录
tc = json.load(open(f"{root}/libero/libero/benchmark/task_classification.json"))
bd = benchmark.get_benchmark_dict()
lines = []
for key in tc:
    suite = key if key in bd else "libero_10"
    s = bd[suite]()
    name2idx = {s.get_task(i).name: i for i in range(s.n_tasks)}
    cats = {}
    for x in tc[key]:
        cats.setdefault(x["category"], []).append(x["name"])
    for cat in sorted(cats):
        names = [n for n in cats[cat] if n in name2idx]
        pick = sorted(name2idx[n] for n in random.sample(names, K))
        lines.append(f"{suite}|{cat.replace(' ', '_')}|[{','.join(map(str, pick))}]")
os.makedirs("outputs", exist_ok=True)
open("outputs/libero_plus_sample.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "rows")
