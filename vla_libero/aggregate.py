"""汇总评测日志：标准 LIBERO（合并评测种子）和 LIBERO-Plus（按扰动类别合并套件），附 95% Wilson 区间。
用法：python vla_libero/aggregate.py 名字1 名字2 ...    （名字就是 eval 脚本里用的 NAME）
"""
import collections, glob, math, re, sys

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

def read(path):
    m = re.findall(r"Success rate [0-9.]+% \((\d+)/(\d+) episodes", open(path).read())
    return tuple(map(int, m[-1])) if m else None

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

for name in sys.argv[1:]:
    print(f"== {name}: standard LIBERO")
    K = N = 0
    for s in SUITES:
        rs = [r for f in sorted(glob.glob(f"outputs/eval/{name}_{s}_n*_s*.log")) if (r := read(f))]
        k, n = sum(r[0] for r in rs), sum(r[1] for r in rs); K += k; N += n
        if n: print(f"  {s:15s} {k}/{n} = {100*k/n:.1f}%  [{wilson(k,n)[0]:.1f}, {wilson(k,n)[1]:.1f}]")
    if N: print(f"  {'average':15s} {K}/{N} = {100*K/N:.1f}%  [{wilson(K,N)[0]:.1f}, {wilson(K,N)[1]:.1f}]")
    plus = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(f"outputs/eval_plus/{name}/*.log"):
        cat = f.split("__")[-1][:-4]
        if (r := read(f)):
            plus[cat][0] += r[0]; plus[cat][1] += r[1]
    if plus:
        print(f"== {name}: LIBERO-Plus")
        for cat, (k, n) in sorted(plus.items()):
            print(f"  {cat:24s} {k}/{n} = {100*k/n:.0f}%")
