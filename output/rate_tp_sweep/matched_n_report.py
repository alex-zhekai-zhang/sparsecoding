# matched timesteps, best setting per method: at each step budget N (every run lasts exactly N steps),
#   for each target G, the fewest total spikes (recurrent + input) among each method's settings whose SNR at N is within G dB of LCA-1000
import json
from pathlib import Path
O = Path(__file__).resolve().parent
U = [json.loads(l) for l in open(O / "match.jsonl")] + [json.loads(l) for l in open(O / "matched_n.jsonl")]
RR = [json.loads(l)["row"] for l in open(O.parent / "runner_kodak/results.jsonl")]
ref = {l: max(r["snr"] for r in RR if r["image"] == "kodim01" and r["lam"] == l and r["method"] == "lca") for l in [0.1, 0.5]}
FAM = {"latency": "latency live", "latency_snap": "latency snap", "rate": "rate"}
NS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]; G = [1, 0.5, 0.2, 0.1]
def label(x): return f"θ{x['theta']:g}" if x["kind"] == "rate" else f"S{x['S']}"
for lam in [0.1, 0.5]:
    print(f"\n===== lam {lam} (LCA-1000 {ref[lam]:.2f} dB) =====")
    pts = {}   # (family, N) -> [(setting, snr-ref, rec, inp)]
    for u in U:
        x = u["unit"]
        if x["lam"] != lam: continue
        for r in u["rows"]:
            if r["steps"] in NS: pts.setdefault((FAM[x["kind"]], r["steps"]), []).append((label(x), r["snr"] - ref[lam], r["rec"], r["inp"]))
    print("fewest total spikes at N steps among settings within G dB: total (recurrent+input) setting, SNR-ref")
    for g in G:
        print(f"  G {g}")
        for N in NS:
            cells = []
            for fam in ["rate", "latency live", "latency snap"]:
                ok = [p for p in pts.get((fam, N), []) if p[1] >= -g]
                b = min(ok, key=lambda p: p[2] + p[3]) if ok else None
                cells.append(f"{fam}: " + (f"{b[2] + b[3]:6.0f} ({b[2]:.0f}+{b[3]:.0f}) {b[0]} {b[1]:+.2f}" if b else "none"))
            print(f"    N {N:6d}: " + " | ".join(cells))
    print("  best SNR at N steps: SNR-ref, total spikes, setting")
    for N in NS:
        cells = []
        for fam in ["rate", "latency live", "latency snap"]:
            ps = pts.get((fam, N), [])
            b = max(ps, key=lambda p: p[1]) if ps else None
            cells.append(f"{fam}: " + (f"{b[1]:+.2f} {b[2] + b[3]:.0f} {b[0]}" if b else "none"))
        print(f"    N {N:6d}: " + " | ".join(cells))
