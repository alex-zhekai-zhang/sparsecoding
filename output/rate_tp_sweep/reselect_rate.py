# re-runs the kodim01 live-rate selection sweep with the current SNN/spiking_LCA.py (f 0.9, input spikes worth theta), through runner.run_unit
#   grid as the original: theta {1, 4, 16, 64} x eps {0.1, 0.5, 1} x step eps*lr {0.53, 2.65, 10.6, 42.5}/L, every lambda, N in runner.RATE_N_GRID
#   selection rules as the original select_rate.py (per theta: fewest-spike config and highest-SNR-per-step config):
#     per spike: targets 1 / 0.5 / 0.2 dB below the LASSO optimum (non-negative FISTA, 20k iters); recurrent spikes at the first N from which SNR stays >= target;
#                rank by targets reached, then geometric mean of those spike counts
#     per step:  mean SNR over N 1024 ... 65536
# python reselect_rate.py run [workers gpu_workers threads]  -> output/rate_tp_sweep/reselect_rate.jsonl
# python reselect_rate.py pick                               -> print the new choice next to output/runner_kodak/rate_configs.json (writes nothing in the repo)
import json, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import runner
O = Path(__file__).resolve().parent
OUT, OPT = O / "reselect_rate.jsonl", O / "reselect_optimum.json"
#THETAS, EPSS, STEPS, TARGETS = [1.0, 4.0, 16.0, 64.0], [0.1, 0.5, 1.0], [0.530895188422761, 2.6544759421138044, 10.617903768455218, 42.47161507382087], [1.0, 0.5, 0.2]
THETAS, EPSS, STEPS, TARGETS = [1.0, 4.0, 16.0, 64.0], [0.1, 0.5, 1.0], [0.530895188422761, 2.6544759421138044, 10.617903768455218] + [42.47161507382087 * 2 ** k for k in range(5)], [1.0, 0.5, 0.2]   # steps above 42.5/L added: 85, 170, 340, 680/L
PATH = [p for p in runner.IMAGES if Path(p).stem == "kodim01"][0]


def units():
    out = []
    for lam in runner.LAMBDAS:
        base = dict(image="kodim01", path=PATH, lam=lam, prec=None, S=None, bits=None, method="rate", c=None)
        for th in THETAS:
            for ep in EPSS:
                for st in STEPS:
                    out += [dict(base, key=f"kodim01/lam{lam}/rate/th{th:g}_eps{ep:g}_st{st:.4g}/N{N}", theta=th, eps=ep, step=st, steps=N) for N in runner.RATE_N_GRID]
    return sorted(out, key=lambda u: -u["steps"])


def optimum():   # runner's image SNR of the non-negative FISTA solution, per lambda
    if OPT.exists(): return {float(k): v for k, v in json.loads(OPT.read_text()).items()}
    res = {}
    for lam in runner.LAMBDAS:
        d = runner._load(PATH, lam); X, Phi, lr = d["X"], d["Phi"], d["lr"]
        G = Phi.T @ Phi; b = Phi.T @ X; a = np.zeros((Phi.shape[1], X.shape[1])); y = a.copy(); tk = 1.0
        for _ in range(20000):
            an = np.maximum(y - lr * (G @ y - b) - lr * lam, 0); tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            y = an + ((tk - 1) / tn) * (an - a); a, tk = an, tn
        recon = runner.sci.from_patches((Phi @ a) * d["scale"], d["shape"])
        res[lam] = float(10 * np.log10(np.mean(d["W"] ** 2) / np.mean((recon - d["W"]) ** 2)))
    OPT.write_text(json.dumps(res)); return res


def crossing(v, target):   # recurrent spikes at the first N from which SNR stays >= target
    ok = None
    for n in sorted(v, reverse=True):
        if v[n][0] >= target: ok = n
        else: break
    return None if ok is None else v[ok][1]


def pick():
    so = optimum(); R = {}
    for l in open(OUT):
        r = json.loads(l)
        if not r["ok"]: print("FAILED", r["key"], r["error"]); continue
        x = r["row"]; R.setdefault((x["lam"], x["theta"], x["eps"], x["step"]), {})[x["steps"]] = (x["snr"], x["rec"])
    old = json.loads((ROOT / "output/runner_kodak/rate_configs.json").read_text())
    for lam in runner.LAMBDAS:
        ks = [k for k in R if k[0] == lam and len(R[k]) == len(runner.RATE_N_GRID)]
        print(f"\nlam {lam}: optimum {so[lam]:.2f} dB, {len(ks)}/{len(THETAS) * len(EPSS) * len(STEPS)} configs complete")
        new = []
        for th in THETAS:
            kt = [k for k in ks if k[1] == th]
            if not kt: continue
            def spike_score(k):
                c = [x for x in (crossing(R[k], so[lam] - t) for t in TARGETS) if x is not None]
                return (-len(c), float(np.exp(np.mean(np.log(c)))) if c else np.inf)
            step_score = lambda k: -np.mean([R[k][n][0] for n in runner.N_GRID if n >= 1024])
            bs, bt = min(kt, key=spike_score), min(kt, key=step_score); s = spike_score(bs)
            print(f"  theta {th:>4g}: per spike eps {bs[2]:g} step {bs[3]:.4g}/L ({-s[0]}/3 targets, geo-mean {s[1]:.0f} rec spikes) | per step eps {bt[2]:g} step {bt[3]:.4g}/L (mean SNR {-step_score(bt):.2f})")
            for k in dict.fromkeys([bs, bt]): new.append([th, k[2], k[3]])
        o = sorted(tuple(round(v, 4) for v in c) for c in old[str(lam)]); n = sorted(tuple(round(v, 4) for v in c) for c in new)
        print(f"  old: {o}\n  new: {n}\n  {'SAME' if o == n else 'CHANGED'}")


if __name__ == "__main__":
    if sys.argv[1] == "pick": pick()
    else:
        w, gw, th = (int(a) for a in (sys.argv[2:5] or [6, 2, 3]))
        U = units(); done = set()
        if OUT.exists(): done = {json.loads(l)["key"] for l in open(OUT) if json.loads(l)["ok"]}
        U = [u for u in U if u["key"] not in done]
        print(f"{len(U)} runs to go ({len(done)} done), {sum(u['steps'] for u in U) / 1e6:.1f}M steps; {gw} of {w} workers on the GPU", flush=True)
        ctx = mp.get_context("spawn"); t0 = time.time(); n = 0
        with ctx.Pool(w, initializer=runner._init, initargs=(th, gw, ctx.Value("i", 0))) as pool, open(OUT, "a") as fh:
            for r in pool.imap_unordered(runner.run_unit, U):
                fh.write(json.dumps(r) + "\n"); fh.flush(); n += 1
                if not r["ok"]: print("FAILED", r["key"], r["error"], flush=True)
                if n % 100 == 0: print(f"{n}/{len(U)} {time.time() - t0:.0f}s", flush=True)
        print("done", f"{time.time() - t0:.0f}s", flush=True)
