# rate on kodim01 with fine checkpoints, f = 0.9 (decode the last 90% of steps): same configs as sweep.py
#   checkpoints: every 8 steps to 256, 16 to 512, 32 to 1024, 64 to 2048 (80 in all), read from one 2048-step pass per config
# python sweep_fine.py [workers threads] -> output/rate_tp_sweep/rate_fine_f09.jsonl (resumes)
import json, sys, time
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep

NS = list(range(8, 257, 8)) + list(range(272, 513, 16)) + list(range(544, 1025, 32)) + list(range(1088, 2049, 64))
FS = [0.9]
RES = sweep.OUT / "rate_fine_f09.jsonl"


def work(u):
    sweep.NS, sweep.FS = NS, FS   # workers import sweep fresh, so set the grid here
    r = sweep.work(u)
    return r


def main():
    workers, threads = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 3)
    us = [dict(u, key=u["key"] + "/fine_f09") for u in sweep.units(["kodim01"]) if u["kind"] == "rate"]
    done = {json.loads(l)["key"] for l in open(RES)} if RES.exists() else set()
    us = [u for u in us if u["key"] not in done]; us.sort(key=lambda u: u["lam"])
    print(f"{len(done)} done, {len(us)} to run, {len(NS)} checkpoints", flush=True); t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(workers, initializer=sweep._init, initargs=(threads,)) as pool, open(RES, "a") as fh:
        for r in pool.imap_unordered(work, us, chunksize=2):
            n += 1
            if r["ok"]: fh.write(json.dumps(r) + "\n"); fh.flush()
            else: print("FAILED", r["key"], r["error"], flush=True)
            if n % 40 == 0 or n == len(us):
                el = time.time() - t0; print(f"[{n}/{len(us)}] {el / 60:.1f} min, about {el / n * (len(us) - n) / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
