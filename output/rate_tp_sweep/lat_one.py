# one live-latency setting on kodim01, every lambda: eps 0.5, step eps*lr = 4/L, S 512, T = 2.5 max|X|; decoded after every cycle up to 64
# same math as SNN/latency_SLCA.py live mode (record=False). python lat_one.py check | run -> output/rate_tp_sweep/lat_one.jsonl
import io, json, sys, time, numpy as np, torch
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep
from sweep import runner
from SNN import latency_SLCA as LSLCA
EPS, STEP, S, CYC = 0.5, 4.0, 512, 64

def lat_run(input, lamby, Phi, lr, epsilon, S, T, cycles):
    Phi = torch.tensor(Phi, dtype=torch.float32); x = torch.tensor(input, dtype=torch.float32)
    x = torch.cat([torch.clamp(x, min=0), torch.clamp(-x, min=0)])
    I = torch.eye(Phi.shape[1])
    feedforward = lr * torch.cat([Phi, -Phi]).T * epsilon
    recurrent = (I - lr * (Phi.T @ Phi)) * epsilon
    u = torch.zeros_like(feedforward @ x); v = torch.zeros_like(u)
    dt = T / S; theta = T + lr * lamby
    fired = torch.zeros_like(v); n_out = n_in = 0; P = x.shape[1]; out = {}
    slot = torch.clamp(torch.round(S - x / dt), min=0)
    for c in range(cycles):
        u_prev = u; Icur = 0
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
            input_spikes_recurrent = s.float()
            n_out, n_in = n_out + s.sum().item(), n_in + input_spikes_feedforward.sum().item()
            Icur += feedforward @ input_spikes_feedforward + recurrent @ input_spikes_recurrent
            u_old = u
            u = (1 - epsilon / S) * u + Icur * dt
            v = v + (u - u_old) * (fired == 0).float()
            t_first = torch.where(s & (t_first == S), t, t_first)
        out[c + 1] = (T - t_first * dt, n_out / P, n_in / P)
    return out

def work(lam):
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, lam); t0 = time.time()
    T = 2.5 * float(np.abs(d["X"]).max()); rows = []
    for c, (A, rec, inp) in lat_run(d["X"], lam, d["Phi"], STEP * d["lr"] / EPS, EPS, S, T, CYC).items():
        snr, act = sweep.snr_active(d, A.numpy()); rows.append(dict(c=c, steps=c * S, snr=snr, active=act, rec=rec, inp=inp))
    return dict(lam=lam, eps=EPS, step_L=STEP, S=S, T=T, rows=rows, wall=time.time() - t0)

def check():
    torch.set_num_threads(6)
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, 0.1); X, Phi = d["X"], d["Phi"]
    T = 2.5 * float(np.abs(X).max()); g = STEP * d["lr"] / EPS
    mine = lat_run(X, 0.1, Phi, g, EPS, 128, T, 5)
    for c in [2, 5]:
        with redirect_stdout(io.StringIO()) as buf:
            ref = LSLCA.spiking_LCA(X, 0.1, Phi, g, EPS, 128, T, Phi.shape[1], c, record=False, live=True)
        sp = runner.SPIKES.search(buf.getvalue()); a, rec, inp = mine[c]
        print(f"c{c}: max|diff| {float((a - ref).abs().max()):.3g}, rec {rec:.1f} vs {sp.group(1)}, inp {inp:.1f} vs {sp.group(2)}")

if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else:
        with mp.get_context("spawn").Pool(5, initializer=sweep._init, initargs=(3,)) as pool, open(sweep.OUT / "lat_one.jsonl", "w") as fh:
            for r in pool.imap_unordered(work, [0.1, 0.15, 0.2, 0.3, 0.5]):
                fh.write(json.dumps(r) + "\n"); fh.flush(); print("lam", r["lam"], f"{r['wall']:.0f}s", flush=True)
