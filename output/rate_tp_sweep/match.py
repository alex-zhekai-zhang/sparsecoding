# convergence-matched latency vs rate on kodim01, lambda 0.1 and 0.5
#   latency (live, runner's setting): eps 0.1, step 4/L, T = 2.5 max|X|, S {512, 1024, 2048, 4096}, decoded every cycle up to 65,536 steps
#   rate (live, repo SNN/spiking_LCA.py with input spikes worth theta): eps 1, step 10.6/L, f 0.9, theta {16, 64, 256, 1024}, checkpoints 2^(k/4) to 65,536
# python match.py check | run -> output/rate_tp_sweep/match.jsonl
import io, json, sys, time
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep, lat_one
from sweep import runner, np, torch
from SNN import spiking_LCA as SLCA
NS = sorted({int(round(2 ** (k / 4))) for k in range(16, 65)})   # 16 ... 65536
F = 0.9


def rate_run(X, lamby, Phi, lr, epsilon, theta, NS, f):
    """repo spiking_LCA live loop (input spikes worth theta), run once to max(NS); returns {N: (a over the last f*N steps, rec, inp)}"""
    Phi = torch.tensor(Phi, dtype=torch.float32); x = torch.tensor(X, dtype=torch.float32)
    x = torch.cat([torch.clamp(x, min=0), torch.clamp(-x, min=0)])
    I = torch.eye(Phi.shape[1])
    feedforward = lr * torch.cat([Phi, -Phi]).T * epsilon
    recurrent = (I - lr * (Phi.T @ Phi)) * epsilon
    dt = 1.0 / (2.5 * np.abs(X).max())
    u = torch.zeros_like(feedforward @ x); v = torch.zeros_like(u); v_in = torch.zeros_like(x)
    s = v >= theta; count = torch.zeros_like(u); n_out = n_in = 0
    marks = sorted({int(N * (1 - f)) for N in NS} | set(NS)); snap = {0: (count.clone(), 0.0, 0.0)}
    for t in range(max(NS)):
        v_in = v_in + x * dt
        s_in = v_in >= theta
        v_in = v_in - theta * s_in.float()
        u = recurrent @ (theta * s.float()) + feedforward @ (theta * s_in.float()) + (1 - epsilon * dt) * u
        v = v + (u - lamby * lr) * dt
        s = v >= theta
        v = v - (s).float() * theta
        n_out, n_in = n_out + s.sum().item(), n_in + s_in.sum().item()
        count = count + s.float()
        if t + 1 in marks: snap[t + 1] = (count.clone(), n_out, n_in)
    P = x.shape[1]; out = {}
    for N in NS:
        disc = int(N * (1 - f))
        out[N] = (theta * (snap[N][0] - snap[disc][0]) / ((N - disc) * dt), snap[N][1] / P, snap[N][2] / P)
    return out


def units():
    out = []
    for lam in [0.1, 0.5]:
        out += [dict(lam=lam, kind="latency", S=S) for S in [4096, 2048, 1024, 512]]
        out += [dict(lam=lam, kind="rate", theta=th) for th in [16.0, 64.0, 256.0, 1024.0]]
    return out


def work(u):
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, u["lam"]); X, Phi, lr1 = d["X"], d["Phi"], d["lr"]; rows = []; t0 = time.time()
    if u["kind"] == "latency":
        T = 2.5 * float(np.abs(X).max())
        for c, (A, rec, inp) in lat_one.lat_run(X, u["lam"], Phi, 4.0 * lr1 / 0.1, 0.1, u["S"], T, 65536 // u["S"] if u["S"] >= 2048 else 32).items():
            rows.append(dict(c=c, steps=c * u["S"], snr=sweep.snr_active(d, A.numpy())[0], rec=rec, inp=inp))
    else:
        for N, (A, rec, inp) in rate_run(X, u["lam"], Phi, 10.617903768455218 * lr1, 1.0, u["theta"], NS, F).items():
            rows.append(dict(steps=N, snr=sweep.snr_active(d, A.numpy())[0], rec=rec, inp=inp))
    return dict(unit=u, rows=rows, wall=time.time() - t0)


def check():
    torch.set_num_threads(6)
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, 0.1); X, Phi, lr1 = d["X"], d["Phi"], d["lr"]
    mine = rate_run(X, 0.1, Phi, 10.617903768455218 * lr1, 1.0, 16.0, [300], 0.9)[300]
    with redirect_stdout(io.StringIO()) as buf:
        ref = SLCA.spiking_LCA(X, 0.1, Phi, 10.617903768455218 * lr1, 1.0, 300, Phi.shape[1], record=False, theta=16.0)
    sp = runner.SPIKES.search(buf.getvalue())
    print(f"repo f = {SLCA.f}; max|diff| {float((mine[0] - ref).abs().max()):.3g}; rec {mine[1]:.1f} vs {sp.group(1)}; inp {mine[2]:.1f} vs {sp.group(2)}")


if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else:
        with mp.get_context("spawn").Pool(6, initializer=sweep._init, initargs=(3,)) as pool, open(sweep.OUT / "match.jsonl", "w") as fh:
            for r in pool.imap_unordered(work, units()):
                fh.write(json.dumps(r) + "\n"); fh.flush(); print(r["unit"], f"{r['wall']:.0f}s", flush=True)
