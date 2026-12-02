# extra curves for the matched-timestep comparison (kodim01, lambda 0.1 and 0.5, all patches); match.jsonl has the rest
#   latency live (eps 0.1, 4/L) S {256, 8192}; latency snapshot (eps 1, 1.95/L) S {512, 2048, 8192}; T = 2.5 max|X|, every cycle up to 65,536 steps
#   rate (fixed inputs, eps 1, 10.6/L, f 0.9) theta 4
# python matched_n.py -> output/rate_tp_sweep/matched_n.jsonl
import json, sys, time
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep, match, precision
from sweep import runner, np, torch
OUT = sweep.OUT / "matched_n.jsonl"


def units():
    out = []
    for lam in [0.1, 0.5]:
        out += [dict(lam=lam, kind="latency", S=S) for S in [8192, 256]]
        out += [dict(lam=lam, kind="latency_snap", S=S) for S in [8192, 2048, 512]]
        out += [dict(lam=lam, kind="rate", theta=4.0)]
    return out


def work(u):
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, u["lam"]); X, Phi, lr1 = d["X"], d["Phi"], d["lr"]; rows = []; t0 = time.time()
    if u["kind"] == "rate":
        for N, (A, rec, inp) in match.rate_run(X, u["lam"], Phi, 10.617903768455218 * lr1, 1.0, u["theta"], match.NS, 0.9).items():
            rows.append(dict(steps=N, snr=sweep.snr_active(d, A.numpy())[0], rec=rec, inp=inp))
    else:
        live = u["kind"] == "latency"; ep, st = (0.1, 4.0) if live else (1.0, 1.95); T = 2.5 * float(np.abs(X).max())
        for c, (A, rec, inp) in precision.lat_run(X, u["lam"], Phi, st * lr1 / ep, ep, u["S"], T, 65536 // u["S"], live).items():
            rows.append(dict(c=c, steps=c * u["S"], snr=sweep.snr_active(d, A.numpy())[0], rec=rec, inp=inp))
    return dict(unit=u, rows=rows, wall=time.time() - t0)


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(6, initializer=sweep._init, initargs=(3,)) as pool, open(OUT, "w") as fh:
        for r in pool.imap_unordered(work, units()):
            fh.write(json.dumps(r) + "\n"); fh.flush(); print(r["unit"], f"{r['wall']:.0f}s", flush=True)
    print("done", flush=True)
