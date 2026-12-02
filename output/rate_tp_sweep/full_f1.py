# all 24 Kodak images x 5 lambdas:
#   rate (live): theta 64, eps 1, step eps*lr = 10.6/L, f = 1 (decode every step, as Du et al.), one 32,768-step pass, checkpoints at 2^(k/4) steps
#   latency (live): eps 0.1, step 4/L, S 512, T = 2.5 max|X| (runner's setting), decoded after every cycle up to 64
#   lca: 1000 iterations (reference)
# every row also stores the LASSO objective F = mean over patches of 0.5 ||x - Phi a||^2 + lam ||a||_1 (normalized patches, as the methods see them)
# python full_f1.py [workers threads] -> output/rate_tp_sweep/full_f1.jsonl (resumes)
import io, json, sys, time, traceback
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep, lat_one
from sweep import runner, np, torch, NLCA
RES = sweep.OUT / "full_f1.jsonl"
LAMBDAS = [0.1, 0.15, 0.2, 0.3, 0.5]
RATE = dict(theta=64.0, eps=1.0, step=10.617903768455218, NS=sorted({int(round(2 ** (k / 4))) for k in range(24, 61)}))   # 64 ... 32768
LAT = dict(eps=0.1, step=4.0, S=512, cycles=64)


def objective(d, A, lam):
    A = np.asarray(A, dtype=np.float64); X = d["X"].astype(np.float64)
    return float(np.mean(0.5 * ((X - d["Phi"] @ A) ** 2).sum(0) + lam * A.sum(0)))


def units():
    out = []
    for p in runner.IMAGES:
        name = Path(p).stem
        for lam in LAMBDAS:
            for k, c in [("lca", 1000), ("rate", max(RATE["NS"])), ("latency", LAT["S"] * LAT["cycles"])]:
                out.append(dict(image=name, path=p, lam=lam, kind=k, cost=c, key=f"{name}/lam{lam}/{k}"))
    return sorted(out, key=lambda u: -u["cost"])


def work(u):
    try:
        d = runner._load(u["path"], u["lam"]); X, Phi, lr1, lam = d["X"], d["Phi"], d["lr"], u["lam"]; rows = []; t0 = time.time()
        if u["kind"] == "lca":
            with redirect_stdout(io.StringIO()):
                A = np.asarray(NLCA.LCA(X, lam, Phi, lr1, runner.EPS, Phi.shape[1], 1000), dtype=np.float64)
            snr, act = sweep.snr_active(d, A); rows.append(dict(snr=snr, active=act, F=objective(d, A, lam)))
        elif u["kind"] == "rate":
            for (N, f), (A, rec, inp) in sweep.rate_run(X, lam, Phi, RATE["step"] * lr1 / RATE["eps"], RATE["eps"], RATE["theta"], RATE["NS"], [1.0]).items():
                A = A.numpy(); snr, act = sweep.snr_active(d, A)
                rows.append(dict(steps=N, snr=snr, active=act, rec=rec, inp=inp, F=objective(d, A, lam)))
        else:
            T = 2.5 * float(np.abs(X).max())
            for c, (A, rec, inp) in lat_one.lat_run(X, lam, Phi, LAT["step"] * lr1 / LAT["eps"], LAT["eps"], LAT["S"], T, LAT["cycles"]).items():
                A = A.numpy(); snr, act = sweep.snr_active(d, A)
                rows.append(dict(c=c, steps=c * LAT["S"], snr=snr, active=act, rec=rec, inp=inp, F=objective(d, A, lam)))
        return dict(key=u["key"], ok=True, unit={k: v for k, v in u.items() if k != "path"}, rows=rows, wall=time.time() - t0)
    except Exception as e:
        return dict(key=u["key"], ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())


def main():
    workers, threads = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 3)
    done = {json.loads(l)["key"] for l in open(RES)} if RES.exists() else set()
    us = [u for u in units() if u["key"] not in done]
    print(f"{len(done)} done, {len(us)} to run", flush=True); t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(workers, initializer=sweep._init, initargs=(threads,)) as pool, open(RES, "a") as fh:
        for r in pool.imap_unordered(work, us):
            n += 1
            if r["ok"]: fh.write(json.dumps(r) + "\n"); fh.flush()
            else: print("FAILED", r["key"], r["error"], flush=True)
            if n % 12 == 0 or n == len(us):
                el = time.time() - t0; print(f"[{n}/{len(us)}] {el / 60:.1f} min, about {el / n * (len(us) - n) / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
