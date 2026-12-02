# fair matched-budget comparison, kodim01: at budget N, each method may use any setting and any run length <= N, decoding where it stops
#   latency: every-cycle curves (live S 256..8192, snapshot S 512/2048/8192); a run of c cycles at S costs S*c steps
#   rate: theta 4..1024 (x2 spacing, fixed inputs, eps 1, 10.6/L, f 0.9), checkpoints 2^(k/4)
#   cost = total spikes (recurrent + input); target counted one-sided (SNR >= ref - G) and two-sided (|SNR - ref| <= G)
import json
from pathlib import Path
O = Path(__file__).resolve().parent
U = sum(([json.loads(l) for l in open(O / f)] for f in ["match.jsonl", "matched_n.jsonl", "matched_theta2.jsonl"]), [])
RR = [json.loads(l)["row"] for l in open(O.parent / "runner_kodak/results.jsonl")]
ref = {l: max(r["snr"] for r in RR if r["image"] == "kodim01" and r["lam"] == l and r["method"] == "lca") for l in [0.1, 0.5]}
NS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]; G = [1, 0.5, 0.2, 0.1]
for two in [False, True]:
    print(f"\n######## target {'two-sided |SNR-ref| <= G' if two else 'one-sided SNR >= ref-G'}")
    for lam in [0.1, 0.5]:
        print(f"lam {lam} (LCA-1000 {ref[lam]:.2f}): fewest total spikes within budget N  [rate | latency]  (setting, steps used, SNR-ref)")
        pts = {"rate": [], "latency": []}
        for u in U:
            x = u["unit"]
            if x["lam"] != lam: continue
            fam = "rate" if x["kind"] == "rate" else "latency"
            lab = f"θ{x['theta']:g}" if fam == "rate" else (f"S{x['S']}{'' if x['kind'] == 'latency' else ' snap'} c{{c}}")
            for r in u["rows"]:
                pts[fam].append((lab.format(c=r.get("c")), r["steps"], r["snr"] - ref[lam], r["rec"] + r["inp"]))
        for g in G:
            ok = lambda p: abs(p[2]) <= g if two else p[2] >= -g
            cells = []
            for N in NS:
                b = {f: min([p for p in pts[f] if p[1] <= N and ok(p)], key=lambda p: p[3], default=None) for f in pts}
                cells.append(f"N{N}: " + " | ".join(f"{b[f][3]:.0f} ({b[f][0]}, {b[f][1]}, {b[f][2]:+.2f})" if b[f] else "none" for f in ["rate", "latency"]))
            print(f"  G {g}:\n    " + "\n    ".join(cells))
