# precision scaling: spikes needed to reach a coefficient-error target, latency vs rate
#   kodim01, lam 0.1, every 4th patch (672). Reference a* = non-negative FISTA, 20,000 iterations.
#   metric: relative coefficient error ||a - a*||_F / ||a*||_F at every checkpoint (plus SNR and spike counts)
#   latency live (eps 0.1, 4/L) and snapshot (eps 1, 1.95/L), T = 2.5 max|X|, S {512, 2048, 8192}, decoded every cycle (same math as SNN/latency_SLCA.py)
#   rate live (repo SNN/spiking_LCA.py, input spikes worth theta): eps 1, 10.6/L, f 0.9, theta {16, 64, 256}, checkpoints 2^(k/4) up to 2^18
# python precision.py check | run -> output/rate_tp_sweep/precision.jsonl
import io, json, sys, time
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep, match
from sweep import runner, np, torch
from SNN import latency_SLCA as LSLCA
OUT = sweep.OUT / "precision.jsonl"
LAM = 0.1
NS = sorted({int(round(2 ** (k / 4))) for k in range(24, 73)})   # 64 ... 262144


def data():
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, LAM)
    X = d["X"][:, ::4]; Phi = d["Phi"]; lr1 = d["lr"]
    G = Phi.T @ Phi; b = Phi.T @ X; a = np.zeros((Phi.shape[1], X.shape[1])); y = a.copy(); tk = 1.0
    for _ in range(20000):   # non-negative FISTA
        an = np.maximum(y - lr1 * (G @ y - b) - lr1 * LAM, 0); tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        y = an + ((tk - 1) / tn) * (an - a); a, tk = an, tn
    return X, Phi, lr1, a


def metrics(A, X, Phi, astar):
    A = np.asarray(A, dtype=np.float64)
    err = float(np.linalg.norm(A - astar) / np.linalg.norm(astar))
    snr = float(10 * np.log10(np.mean(X ** 2) / np.mean((X - Phi @ A) ** 2)))   # patch-domain SNR (normalized patches)
    return err, snr


def lat_run(X, lamby, Phi, lr, epsilon, S, T, cycles, live):
    """SNN/latency_SLCA.py (record=False), live or snapshot, decoded after every cycle"""
    Phi = torch.tensor(Phi, dtype=torch.float32); x = torch.tensor(X, dtype=torch.float32)
    x = torch.cat([torch.clamp(x, min=0), torch.clamp(-x, min=0)])
    I = torch.eye(Phi.shape[1])
    feedforward = lr * torch.cat([Phi, -Phi]).T * epsilon
    recurrent = (I - lr * (Phi.T @ Phi)) * epsilon
    u = torch.zeros_like(feedforward @ x); v = torch.zeros_like(u)
    dt = T / S; theta = T + lr * lamby
    fired = torch.zeros_like(v); n_out = n_in = 0; P = x.shape[1]; out = {}
    slot = torch.clamp(torch.round(S - x / dt), min=0)
    for c in range(cycles):
        u_prev = u
        if not live: u = (1 - epsilon) * u
        Icur = 0
        v = torch.clamp(v - (-(fired - 1)) * theta, min=0)
        fired = torch.zeros_like(v)
        v += u_prev
        t_first = torch.full_like(u, S)
        for t in range(S):
            s = (v >= theta) & (fired == 0)
            fired += s
            v = v - (s).float() * theta
            v = v + dt * (-(fired - 1))
            input_spikes_feedforward = (slot == t).float()
            n_out, n_in = n_out + s.sum().item(), n_in + input_spikes_feedforward.sum().item()
            Icur += feedforward @ input_spikes_feedforward + recurrent @ s.float()
            if live:
                u_old = u
                u = (1 - epsilon / S) * u + Icur * dt
                v = v + (u - u_old) * (fired == 0).float()
            else:
                u = u + Icur * dt
            t_first = torch.where(s & (t_first == S), t, t_first)
        out[c + 1] = (T - t_first * dt, n_out / P, n_in / P)
    return out


def units():
    out = [dict(kind="rate", theta=th) for th in [16.0, 64.0, 256.0]]
    for live in [True, False]:
        out += [dict(kind="latency" if live else "latency_snap", S=S, cycles=min(64, 262144 // S)) for S in [8192, 2048, 512]]
    return out


def work(u):
    X, Phi, lr1, astar = DATA; t0 = time.time(); rows = []
    if u["kind"] == "rate":
        for N, (A, rec, inp) in match.rate_run(X, LAM, Phi, 10.617903768455218 * lr1, 1.0, u["theta"], NS, 0.9).items():
            e, s = metrics(A.numpy(), X, Phi, astar); rows.append(dict(steps=N, err=e, snr=s, rec=rec, inp=inp))
    else:
        live = u["kind"] == "latency"; ep, st = (0.1, 4.0) if live else (1.0, 1.95)
        T = 2.5 * float(np.abs(X).max())
        for c, (A, rec, inp) in lat_run(X, LAM, Phi, st * lr1 / ep, ep, u["S"], T, u["cycles"], live).items():
            e, s = metrics(A.numpy(), X, Phi, astar); rows.append(dict(c=c, steps=c * u["S"], err=e, snr=s, rec=rec, inp=inp))
    return dict(unit=u, rows=rows, wall=time.time() - t0)


def _init(threads):
    global DATA
    torch.set_num_threads(threads); DATA = data()


def check():
    torch.set_num_threads(6); X, Phi, lr1, astar = data(); T = 2.5 * float(np.abs(X).max())
    print(f"a*: active {np.count_nonzero(astar, axis=0).mean():.1f}, patch SNR {metrics(astar, X, Phi, astar)[1]:.2f} dB")
    for live, ep, st in [(True, 0.1, 4.0), (False, 1.0, 1.95)]:
        mine = lat_run(X, LAM, Phi, st * lr1 / ep, ep, 128, T, 3, live)[3]
        with redirect_stdout(io.StringIO()) as buf:
            ref = LSLCA.spiking_LCA(X, LAM, Phi, st * lr1 / ep, ep, 128, T, Phi.shape[1], 3, record=False, live=live)
        sp = runner.SPIKES.search(buf.getvalue())
        print(f"latency live={live}: max|diff| {float((mine[0] - ref).abs().max()):.3g}, rec {mine[1]:.1f} vs {sp.group(1)}, inp {mine[2]:.1f} vs {sp.group(2)}")


if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else:
        with mp.get_context("spawn").Pool(9, initializer=_init, initargs=(2,)) as pool, open(OUT, "w") as fh:
            for r in pool.imap_unordered(work, units()):
                fh.write(json.dumps(r) + "\n"); fh.flush(); print(r["unit"], f"{r['wall']:.0f}s", flush=True)
