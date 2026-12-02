import json, sys
import multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import match, sweep
if __name__ == "__main__":
    out = sweep.OUT / "match.jsonl"
    done = [json.loads(l)["unit"] for l in open(out)]
    todo = [u for u in match.units() if u not in done]; print("to run:", todo, flush=True)
    with mp.get_context("spawn").Pool(len(todo), initializer=sweep._init, initargs=(6,)) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(match.work, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush(); print(r["unit"], f"{r['wall']:.0f}s", flush=True)
