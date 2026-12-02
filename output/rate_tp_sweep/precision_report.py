# report for precision.jsonl: spikes (recurrent, input, total) and steps to reach and hold a relative coefficient error target
import json
from pathlib import Path
U = [json.loads(l) for l in open(Path(__file__).resolve().parent / "precision.jsonl")]
TARGETS = [0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01]
def name(u):
    x = u["unit"]; return f"rate θ{x['theta']:g}" if x["kind"] == "rate" else f"{'latency' if x['kind'] == 'latency' else 'lat snap'} S{x['S']}"
def held(rows, t):
    ok = None
    for r in reversed(rows):
        if r["err"] <= t: ok = r
        else: break
    return ok
U.sort(key=lambda u: (u["unit"]["kind"], u["unit"].get("theta", 0), u["unit"].get("S", 0)))
print("lowest coefficient error reached (and SNR at that point):")
for u in U:
    rows = sorted(u["rows"], key=lambda r: r["steps"]); b = min(rows, key=lambda r: r["err"]); e = rows[-1]
    print(f"   {name(u):16s} min err {b['err']:.4f} at {b['steps']} steps (SNR {b['snr']:.2f}); end err {e['err']:.4f} at {e['steps']} steps")
print("\ntotal spikes per patch (recurrent + input) to reach and hold err <= target   [steps]")
print("   " + " " * 16 + "".join(f"{t:>18}" for t in TARGETS))
for u in U:
    rows = sorted(u["rows"], key=lambda r: r["steps"])
    cells = [(f"{h['rec'] + h['inp']:.0f} [{h['steps']}]" if (h := held(rows, t)) else "never") for t in TARGETS]
    print(f"   {name(u):16s}" + "".join(f"{c:>18}" for c in cells))
print("\nrecurrent spikes only")
for u in U:
    rows = sorted(u["rows"], key=lambda r: r["steps"])
    cells = [(f"{h['rec']:.0f}" if (h := held(rows, t)) else "never") for t in TARGETS]
    print(f"   {name(u):16s}" + "".join(f"{c:>18}" for c in cells))
