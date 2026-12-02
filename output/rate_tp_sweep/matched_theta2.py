# rate (fixed inputs, eps 1, 10.6/L, f 0.9) at theta {8, 32, 128, 512}, kodim01, lambda 0.1 and 0.5 -> matched_theta2.jsonl (fills theta to x2 spacing)
import json, sys, time
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep, match
from sweep import runner
def work(u):
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, u["lam"]); t0 = time.time()
    rows = [dict(steps=N, snr=sweep.snr_active(d, A.numpy())[0], rec=rec, inp=inp)
            for N, (A, rec, inp) in match.rate_run(d["X"], u["lam"], d["Phi"], 10.617903768455218 * d["lr"], 1.0, u["theta"], match.NS, 0.9).items()]
    return dict(unit=u, rows=rows, wall=time.time() - t0)
if __name__ == "__main__":
    us = [dict(lam=l, kind="rate", theta=t) for l in [0.1, 0.5] for t in [8.0, 32.0, 128.0, 512.0]]
    with mp.get_context("spawn").Pool(8, initializer=sweep._init, initargs=(2,)) as pool, open(sweep.OUT / "matched_theta2.jsonl", "w") as fh:
        for r in pool.imap_unordered(work, us):
            fh.write(json.dumps(r) + "\n"); fh.flush(); print(r["unit"], f"{r['wall']:.0f}s", flush=True)
    print("done", flush=True)
