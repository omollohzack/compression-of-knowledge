#!/usr/bin/env python3
"""Render the Experiment A live chart (PNG) from results.json + run state."""
import json, os, subprocess, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")
LOG = os.path.join(HERE, "sweep.log")
OUT = os.path.join(HERE, "chart.png")
CACHE = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct")
LEVELS = [0.0, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95]
MODEL_BYTES = 3_090_000_000  # approx download size until baseline measures it

rows = []
if os.path.exists(RESULTS):
    with open(RESULTS) as f:
        rows = json.load(f)
rows.sort(key=lambda r: r["sparsity"])
done = {r["sparsity"] for r in rows}

alive = subprocess.run(["pgrep", "-f", "run_exp_a.py"], capture_output=True).returncode == 0
log_tail = ""
if os.path.exists(LOG):
    with open(LOG, errors="replace") as f:
        log_tail = f.read()[-2000:]
finished = "ALL DONE" in log_tail

cache_bytes = 0
for root, _, files in os.walk(CACHE):
    for fn in files:
        try:
            cache_bytes += os.path.getsize(os.path.join(root, fn))
        except OSError:
            pass
dl_pct = min(100.0, 100.0 * cache_bytes / MODEL_BYTES)

if finished:
    status = "COMPLETE — all 7 levels measured"
elif rows and alive:
    nxt = next((l for l in LEVELS if l not in done), None)
    status = f"Running — {len(done)}/7 levels done" + (f", now on {int(nxt*100)}% sparsity" if nxt is not None else "")
elif alive:
    status = f"Downloading model — {dl_pct:.0f}% of ~3.1 GB"
elif rows:
    status = "Process stopped — check log"
else:
    status = "Starting up"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
fig.patch.set_facecolor("#111418")
for ax in axes:
    ax.set_facecolor("#171b21")
    ax.tick_params(colors="#c9d1d9")
    for s in ax.spines.values():
        s.set_color("#3a4150")
    ax.xaxis.label.set_color("#c9d1d9")
    ax.yaxis.label.set_color("#c9d1d9")
    ax.title.set_color("#e6edf3")

# Panel 1: progress
ax = axes[0]
ax.barh(["model download"], [dl_pct], color="#7c5cff", height=0.45)
ax.set_xlim(0, 100)
ax.set_xlabel("% downloaded")
ax.set_title("Progress")
labels = [f"{int(l*100)}%" for l in LEVELS]
colors = ["#2ea043" if l in done else ("#d29922" if alive and l == next((x for x in LEVELS if x not in done), None) else "#484f58") for l in LEVELS]
ax2 = ax.inset_axes([0.0, -0.62, 1.0, 0.42])
ax2.set_facecolor("#171b21")
ax2.bar(range(len(LEVELS)), [1] * len(LEVELS), color=colors)
ax2.set_xticks(range(len(LEVELS)))
ax2.set_xticklabels(labels, fontsize=7, color="#c9d1d9")
ax2.set_yticks([])
ax2.set_title("levels: green = measured", fontsize=8, color="#8b949e")
for s in ax2.spines.values():
    s.set_color("#3a4150")

# Panel 2: packed size ratio
ax = axes[1]
if rows:
    xs = [r["sparsity"] * 100 for r in rows]
    ys = [r["packed_ratio_vs_dense"] for r in rows]
    ax.plot(xs, ys, "o-", color="#7c5cff", lw=2)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7),
                    ha="center", color="#e6edf3", fontsize=9)
ax.axhline(0.70, color="#d29922", ls="--", lw=1)
ax.text(2, 0.72, "50% test line: 0.70", color="#d29922", fontsize=8)
ax.set_xlim(-3, 100)
ax.set_ylim(0, 1.08)
ax.set_xlabel("sparsity %")
ax.set_ylabel("packed size / dense size")
ax.set_title("Artifact size after pruning")

# Panel 3: perplexity + probes
ax = axes[2]
if rows:
    xs = [r["sparsity"] * 100 for r in rows]
    base = next((r["perplexity"] for r in rows if r["sparsity"] == 0.0), None)
    if base:
        ys = [100 * (r["perplexity"] / base - 1) for r in rows]
        ax.plot(xs, ys, "o-", color="#f778ba", lw=2, label="perplexity change %")
        ax.axhline(5, color="#d29922", ls="--", lw=1)
        ax.text(2, max(6, max(ys) * 0.9 if ys else 6), "50% test line: +5%", color="#d29922", fontsize=8)
    ax.set_xlabel("sparsity %")
    ax.set_ylabel("perplexity change vs baseline %")
    ax.set_title("Quality cost")
    axb = ax.twinx()
    axb.plot(xs, [r["probes_correct"] for r in rows], "s--", color="#2ea043", lw=1.5, label="probes /24")
    axb.set_ylim(-1, 25)
    axb.set_ylabel("probes correct (of 24)", color="#2ea043")
    axb.tick_params(colors="#2ea043")
    for s in axb.spines.values():
        s.set_color("#3a4150")

fig.suptitle(f"Experiment A — Qwen2.5-1.5B pruning cost curve   •   {status}   •   {time.strftime('%H:%M EAT')}",
             color="#e6edf3", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(OUT, dpi=130, facecolor=fig.get_facecolor())
print("wrote", OUT, "| status:", status)
