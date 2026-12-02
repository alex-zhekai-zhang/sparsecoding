# TP tuning on kodim01: eps and step (eps*lr in units of 1/L) per mode, matched range T = theta * 2.5 max|X|, bits 6-11, every cycle count in sweep.CS
#   snapshot: eps {0.75, 1, 1.5} x step {1.5, 1.95, 2.5}/L;  live: eps {0.2, 0.5, 1, 1.5} x step {1.95, 3, 4, 6}/L;  theta {0.5, 0.75, 1}
# python sweep_tp.py [workers threads] -> output/rate_tp_sweep/tp_tune.jsonl (resumes)
import json, sys, time, traceback
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
from sweep import runner, np, torch, snr_active, tp_run, CS, LAMBDAS, BITS

RES = sweep.OUT / "tp_tune.jsonl"
IMAGE = "kodim01"; THETAS = [0.5, 0.75, 1.0]
GRID = {"tp_snap": [(e, s) for e in [0.75, 1.0, 1.5] for s in [1.5, 1.95, 2.5]],
        "tp": [(e, s) for e in [0.2, 0.5, 1.0, 1.5] for s in [1.95, 3.0, 4.0, 6.0]]}


def units():
    p = [q for q in runner.IMAGES if Path(q).stem == IMAGE][0]; out = []
    for lam in LAMBDAS:
        for th in THETAS:
            for m, g in GRID.items():
                for ep, st in g:
                    for b in BITS:
                        out.append(dict(image=IMAGE, path=p, lam=lam, kind=m, theta=th, eps=ep, step=st, bits=b,
                                        key=f"{IMAGE}/lam{lam}/{m}/th{th}/e{ep}/s{st}/b{b}"))
    return out


def work(u):
    try:
        d = runner._load(u["path"], u["lam"]); X, Phi, lr1 = d["X"], d["Phi"], d["lr"]
        T = u["theta"] * 2.5 * float(np.abs(X).max()); rows = []; t0 = time.time()
        for c, (A, rec, inp) in tp_run(X, u["lam"], Phi, u["step"] * lr1 / u["eps"], u["eps"], u["bits"], T, CS, u["kind"] == "tp").items():
            snr, act = snr_active(d, A.numpy())
            rows.append(dict(c=c, steps=c * u["bits"], snr=snr, active=act, rec=rec, inp=inp))
        return dict(key=u["key"], ok=True, unit={k: v for k, v in u.items() if k != "path"} | dict(T=T), rows=rows, wall=time.time() - t0)
    except Exception as e:
        return dict(key=u["key"], ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())


def main():
    workers, threads = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 3)
    done = {json.loads(l)["key"] for l in open(RES)} if RES.exists() else set()
    us = [u for u in units() if u["key"] not in done]; us.sort(key=lambda u: u["lam"])
    print(f"{len(done)} done, {len(us)} to run", flush=True); t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(workers, initializer=sweep._init, initargs=(threads,)) as pool, open(RES, "a") as fh:
        for r in pool.imap_unordered(work, us, chunksize=4):
            n += 1
            if r["ok"]: fh.write(json.dumps(r) + "\n"); fh.flush()
            else: print("FAILED", r["key"], r["error"], flush=True)
            if n % 100 == 0 or n == len(us):
                el = time.time() - t0; print(f"[{n}/{len(us)}] {el / 60:.1f} min, about {el / n * (len(us) - n) / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
