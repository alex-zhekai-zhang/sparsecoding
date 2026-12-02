# one live-rate config on kodim01, every lambda: theta 64, eps 1, step eps*lr = 10.6/L (runner's fewest-spike theta-64 setting), f 0.9 (0.5 and 1 from the same run)
# one 65,536-step pass per lambda, checkpoints at 2^(k/4) steps -> output/rate_tp_sweep/rate_one.jsonl
import json, sys, time, numpy as np
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
NS = sorted({int(round(2 ** (k / 4))) for k in range(24, 65)})   # 64 ... 65536
FS = [0.5, 0.9, 1.0]; TH, EPS, STEP = 64.0, 1.0, 10.617903768455218
def work(lam):
    p = [q for q in sweep.runner.IMAGES if Path(q).stem == "kodim01"][0]; d = sweep.runner._load(p, lam); t0 = time.time()
    rows = []
    for (N, f), (A, rec, inp) in sweep.rate_run(d["X"], lam, d["Phi"], STEP * d["lr"] / EPS, EPS, TH, NS, FS).items():
        snr, act = sweep.snr_active(d, A.numpy()); rows.append(dict(steps=N, f=f, snr=snr, active=act, rec=rec, inp=inp))
    return dict(lam=lam, theta=TH, eps=EPS, step_L=STEP, rows=rows, wall=time.time() - t0)
if __name__ == "__main__":
    with mp.get_context("spawn").Pool(5, initializer=sweep._init, initargs=(3,)) as pool, open(sweep.OUT / "rate_one.jsonl", "w") as fh:
        for r in pool.imap_unordered(work, [0.1, 0.15, 0.2, 0.3, 0.5]):
            fh.write(json.dumps(r) + "\n"); fh.flush(); print("lam", r["lam"], f"{r['wall']:.0f}s", flush=True)
