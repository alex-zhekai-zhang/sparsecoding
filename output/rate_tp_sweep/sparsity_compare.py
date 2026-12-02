# SNR against active coefficients per patch, converged runs, mean over the 24 Kodak images, one point per lambda (runner_kodak results)
import json, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
O = Path(__file__).resolve().parent
R = [json.loads(l)['row'] for l in open(O.parent / 'runner_kodak/results.jsonl')]
LAM = [0.1, 0.15, 0.2, 0.3, 0.5]
def key(r):
    m = r['method']
    if m == 'rate': return f"rate θ{r['theta']:g} ε{r['eps']:g} {r['step']:.1f}/L"
    if m in ('latency', 'latency_snap', 'rate_snap'): return f"{m} S{r['S']}"
    if m in ('tp', 'tp_snap'): return f"{m} {r['bits']}b"
    return m
last = {}
for r in R:
    k = (key(r), r['lam'], r['image'])
    if k not in last or r['steps'] > last[k]['steps']: last[k] = r
by = collections.defaultdict(lambda: collections.defaultdict(list))
for (k, l, i), r in last.items(): by[k][l].append(r)
pt = lambda k: [(np.mean([r['active'] for r in by[k][l]]), np.mean([r['snr'] for r in by[k][l]])) for l in LAM]
S = [("lca", "LCA, 1000 iterations", "#4b535d", (0, (5, 4)), "o"),
     ("du", "Du et al.", "#8b5fd3", "-", "^"),
     ("rate θ1 ε1 42.5/L", "Rate θ1", "#9cc3f0", "-", "o"),
     ("rate θ16 ε1 10.6/L", "Rate θ16", "#3a7fd2", "-", "o"),
     ("rate θ64 ε1 10.6/L", "Rate θ64", "#1b4f91", "-", "o"),
     ("latency S4096", "Latency S4096", "#f2a27e", "-", "s"),
     ("latency S512", "Latency S512", "#c94a14", "-", "s"),
     ("tp_snap 11b", "TP snapshot 11 bits", "#1baf7a", (0, (2, 2)), "D")]
INK, MUTED, GRID = "#1b1f24", "#5b6470", "#e3e7eb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, zoom in zip(axs, [False, True]):
    for k, name, c, ls, mk in S:
        x, y = zip(*pt(k)); ax.plot(x, y, color=c, ls=ls, marker=mk, ms=6, lw=2, label=name)
    if zoom: ax.set_xlim(29.5, 36.5); ax.set_ylim(20.9, 21.8); ax.set_title("λ = 0.1 region", loc="left", color=INK)
    else: ax.set_title("All λ (0.5, 0.3, 0.2, 0.15, 0.1 from left)", loc="left", color=INK)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.set_xlabel("Active coefficients per patch (mean)"); ax.set_ylabel("SNR (dB, mean)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06), labelcolor=INK)
fig.suptitle("SNR against sparsity, converged runs (65,536 steps; TP 128 cycles), mean over 24 Kodak images", y=1.12, color=INK, fontsize=12)
fig.tight_layout(); out = O / "figures/sparsity_snr_compare.png"; fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white"); print(out)
