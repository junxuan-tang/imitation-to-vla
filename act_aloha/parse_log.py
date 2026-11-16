"""Read LeRobot training logs and summarize them.

Usage:
    python parse_log.py run1.log run2.log
Prints, for each log: the key config fields, a loss checkpoint every 5000 steps,
and the result of each evaluation. If matplotlib is installed, it also saves
compare.png (loss curves on the left, success rates on the right).
"""
import re
import sys

LOG_FREQ = 200  # one loss line every 200 steps (log_freq in the config)

CONFIG_KEYS = ["horizon", "n_action_steps", "n_obs_steps", "chunk_size", "steps", "batch_size"]


def parse(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    cfg = {}
    for k in CONFIG_KEYS:
        # "steps" and "batch_size" are top-level keys (one space of indent); match those
        # first so we don't pick up e.g. gradient_accumulation's nested 'steps': 1.
        m = re.search(rf"\n '{k}': (\d+)", text) or re.search(rf"'{k}': (\d+)", text)
        cfg[k] = m.group(1) if m else "-"
    losses = [float(x) for x in re.findall(r"ot_train\.py:\d+ step:\S+ .*?loss:([\d.]+)", text)]
    steps = [(i + 1) * LOG_FREQ for i in range(len(losses))]
    evals = []
    for m in re.finditer(r"Eval policy at step (\d+)(.*?)Suite overall aggregated: \{(.*?)\}\n", text, re.S):
        body = m.group(3)
        sr = float(re.search(r"'pc_success': ([\d.]+)", body).group(1))
        ci = re.search(r"'pc_success_ci95': \[([\d.]+), ([\d.]+)\]", body)
        ep_s = float(re.search(r"'eval_ep_s': ([\d.]+)", body).group(1))
        max_r = float(re.search(r"'avg_max_reward': ([\d.]+)", body).group(1))
        evals.append((int(m.group(1)), sr, float(ci.group(1)), float(ci.group(2)), max_r, ep_s))
    return cfg, steps, losses, evals


def report(path, cfg, steps, losses, evals):
    print(f"\n===== {path} =====")
    print("Config: " + ", ".join(f"{k}={v}" for k, v in cfg.items() if v != "-"))
    print("Loss:   " + "  ".join(f"{s // 1000}k={l:.3f}" for s, l in zip(steps, losses) if s % 5000 == 0))
    print(f"{'step':>7} {'success':>8} {'95% CI':>15} {'avg max reward':>15} {'sec/episode':>12}")
    for step, sr, lo, hi, max_r, ep_s in evals:
        print(f"{step:>7} {sr:>7.0f}% {f'[{lo:.0f}, {hi:.0f}]':>15} {max_r:>15.3f} {ep_s:>12.2f}")


def plot(results):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed, skipping plot: pip install matplotlib)")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for path, (cfg, steps, losses, evals) in results.items():
        label = f"{path} (act={cfg['n_action_steps']})"
        ax1.plot(steps, losses, label=label)
        xs = [e[0] for e in evals]
        ax2.errorbar(xs, [e[1] for e in evals],
                     yerr=[[e[1] - e[2] for e in evals], [e[3] - e[1] for e in evals]],
                     marker="o", capsize=4, label=label)
    ax1.set(yscale="log", xlabel="step", ylabel="loss (log scale)", title="Training loss")
    ax2.set(xlabel="step", ylabel="success rate (%)", title="Evaluation success (95% CI)")
    ax1.legend(); ax2.legend()
    fig.tight_layout()
    fig.savefig("compare.png", dpi=120)
    print("\nSaved compare.png")


if __name__ == "__main__":
    results = {p: parse(p) for p in sys.argv[1:]}
    for p, r in results.items():
        report(p, *r)
    plot(results)
