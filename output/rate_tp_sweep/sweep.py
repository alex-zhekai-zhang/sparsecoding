# rate vs TP timestep sweep on all 24 Kodak images x 5 lambdas, matched range
#   rate (live): theta {0.25, 0.5, 0.75, 1} x alpha = eps*dt {0.06, 0.125, 0.25} x beta = eps*lr*dt / (2/L) {0.75, 0.95, 1.4, 2};
#                input spike value 1, dt = 1/(2.5 max|X|) as in SNN/spiking_LCA.py; one 2048-step run per config, decoded at every
#                checkpoint in NS and every decode fraction in FS (same math as spiking_LCA's live loop, which decodes the last f*N steps)
#   TP (live and snapshot): T = theta * 2.5 max|X| (the rate range), bits 6-11, decoded after every cycle count in CS
#                (same math as SNN/temporal_pattern_SLCA.py); snapshot eps 1, 1.95/L; live eps 0.2, 3/L (runner's settings)
#   lca: 1000-iteration non-negative LCA per image and lambda: fraction of patches / coefficients above each T
# python sweep.py check   -> compare against the repo functions;   python sweep.py [workers threads]   -> run / resume
import io, json, os, sys, time, traceback
import multiprocessing as mp
from contextlib import redirect_stdout
from pathlib import Path
REPO = Path("/Users/chairstands/Desktop/sparsecoding"); sys.path.insert(0, str(REPO)); os.chdir(REPO)
import numpy as np, torch
import runner, sparse_code_image as sci
from SNN import spiking_LCA as SLCA, temporal_pattern_SLCA as TPSLCA
import classical.nonnegative_LCA as NLCA

OUT = REPO / "output" / "rate_tp_sweep"; RES = OUT / "results.jsonl"
LAMBDAS = [0.1, 0.15, 0.2, 0.3, 0.5]
THETAS, ALPHAS, BETAS = [0.25, 0.5, 0.75, 1.0], [0.06, 0.125, 0.25], [0.75, 0.95, 1.4, 2.0]
NS = [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]; FS = [0.5, 0.9, 1.0]
BITS = [6, 7, 8, 9, 10, 11]; CS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
TP_MODES = {"tp": (0.2, 3.0), "tp_snap": (1.0, 1.95)}   # (eps, eps*lr in units of 1/L)


def snr_active(d, A):
    A = np.asarray(A, dtype=np.float64)
    recon = sci.from_patches((d["Phi"] @ A) * d["scale"], d["shape"])
    return float(10 * np.log10(np.mean(d["W"] ** 2) / np.mean((recon - d["W"]) ** 2))), float(np.count_nonzero(A, axis=0).mean())


def rate_run(X, lamby, Phi, lr, epsilon, theta, NS, FS):
    """SNN/spiking_LCA.py live loop (record=False), run once to max(NS); returns {(N, f): (a, rec, inp)} with a decoded over the last f*N steps."""
    Phi = torch.tensor(Phi, dtype=torch.float32); x = torch.tensor(X, dtype=torch.float32)
    x = torch.cat([torch.clamp(x, min=0), torch.clamp(-x, min=0)])
    I = torch.eye(Phi.shape[1])
    feedforward = lr * torch.cat([Phi, -Phi]).T * epsilon
    recurrent = (I - lr * (Phi.T @ Phi)) * epsilon
    dt = 1.0 / (2.5 * np.abs(X).max())
    u = torch.zeros_like(feedforward @ x); v = torch.zeros_like(u); v_in = torch.zeros_like(x)
    s = v >= theta; count = torch.zeros_like(u); n_out = n_in = 0
    need = {N: {} for N in NS}
    marks = sorted({int(N * (1 - f)) for N in NS for f in FS} | set(NS))   # cumulative spike counts needed: count over steps [0, t)
    snap = {}
    if 0 in marks: snap[0] = (count.clone(), 0.0, 0.0)
    for t in range(max(NS)):
        v_in = v_in + x * dt
        s_in = v_in >= 1.0
        v_in = v_in - s_in.float()
        u = recurrent @ (theta * s.float()) + feedforward @ s_in.float() + (1 - epsilon * dt) * u
        v = v + (u - lamby * lr) * dt
        s = v >= theta
        v = v - (s).float() * theta
        n_out, n_in = n_out + s.sum().item(), n_in + s_in.sum().item()
        count = count + s.float()
        if t + 1 in marks: snap[t + 1] = (count.clone(), n_out, n_in)
    P = x.shape[1]; out = {}
    for N in NS:
        for f in FS:
            disc = int(N * (1 - f))
            out[(N, f)] = (theta * (snap[N][0] - snap[disc][0]) / ((N - disc) * dt), snap[N][1] / P, snap[N][2] / P)
    return out


def tp_run(X, lamby, Phi, lr, epsilon, S, T, CS, live):
    """SNN/temporal_pattern_SLCA.py (record=False), run once to max(CS) cycles; returns {c: (a_last, rec, inp)} after c cycles."""
    Phi = torch.tensor(Phi, dtype=torch.float32); x = torch.tensor(X, dtype=torch.float32)
    x = torch.cat([torch.clamp(x, min=0), torch.clamp(-x, min=0)])
    I = torch.eye(Phi.shape[1])
    feedforward = lr * torch.cat([Phi, -Phi]).T * epsilon
    recurrent = (I - lr * (Phi.T @ Phi)) * epsilon
    u = torch.zeros_like(feedforward @ x); v = torch.zeros_like(u)
    q = T / 2**S
    theta = T / 2 ** torch.arange(1, S + 1, dtype=torch.float32)
    n_out = n_in = 0; P = x.shape[1]; out = {}; want = set(CS)
    for c in range(max(CS)):
        u_prev = u
        if not live:
            u = (1 - epsilon) * u
        v = torch.clamp(v, min=-q)
        v += u_prev - lr * lamby
        a_last = torch.zeros_like(u)
        for t in range(S):
            s = v >= theta[t]
            v = v - (s).float() * theta[t]
            input_spikes_feedforward = (torch.floor(torch.clamp(x / q + 0.5, max=2**S - 1) / 2**(S - 1 - t)) % 2)
            input_spikes_recurrent = s.float()
            n_out, n_in = n_out + s.sum().item(), n_in + input_spikes_feedforward.sum().item()
            Icur = feedforward @ input_spikes_feedforward + recurrent @ input_spikes_recurrent
            if live:
                u_old = u
                u = (1 - epsilon / S) * u + Icur * theta[t]
                v = v + (u - u_old)
            else:
                u = u + Icur * theta[t]
            a_last = a_last + s.float() * theta[t]
        if c + 1 in want: out[c + 1] = (a_last.clone(), n_out / P, n_in / P)
    return out


def units(only=None):
    out = []
    for p in runner.IMAGES:
        name = Path(p).stem
        if only and name not in only: continue
        for lam in LAMBDAS:
            base = dict(image=name, path=p, lam=lam)
            out.append(dict(base, key=f"{name}/lam{lam}/lca", kind="lca", cost=1000))
            for th in THETAS:
                for b in BITS:
                    for m in TP_MODES:
                        out.append(dict(base, key=f"{name}/lam{lam}/{m}/th{th}/b{b}", kind=m, theta=th, bits=b, cost=b * max(CS)))
                for al in ALPHAS:
                    for be in BETAS:
                        out.append(dict(base, key=f"{name}/lam{lam}/rate/th{th}/a{al}/b{be}", kind="rate", theta=th, alpha=al, beta=be, cost=max(NS)))
    return out


def work(u):
    try:
        d = runner._load(u["path"], u["lam"]); X, Phi, lr1, lam = d["X"], d["Phi"], d["lr"], u["lam"]
        mx = float(np.abs(X).max()); dt = 1 / (2.5 * mx); rows = []; t0 = time.time()
        if u["kind"] == "lca":
            with redirect_stdout(io.StringIO()):
                A = np.asarray(NLCA.LCA(X, lam, Phi, lr1, runner.EPS, Phi.shape[1], 1000), dtype=np.float64)
            snr, act = snr_active(d, A)
            rows.append(dict(snr=snr, active=act, clip={str(th): [float(np.mean((A > th * 2.5 * mx).any(axis=0))), float(np.mean(A[A > 0] > th * 2.5 * mx))] for th in THETAS}))
        elif u["kind"] == "rate":
            eps = u["alpha"] / dt; elr = u["beta"] * 2 * lr1 / dt; g = elr / eps   # eps*lr*dt = beta * 2/L
            for (N, f), (A, rec, inp) in rate_run(X, lam, Phi, g, eps, u["theta"], NS, FS).items():
                snr, act = snr_active(d, A.numpy()); rows.append(dict(steps=N, f=f, snr=snr, active=act, rec=rec, inp=inp))
            u = dict(u, eps=eps, step_L=elr / lr1)
        else:
            ep, st = TP_MODES[u["kind"]]; T = u["theta"] * 2.5 * mx
            for c, (A, rec, inp) in tp_run(X, lam, Phi, st * lr1 / ep, ep, u["bits"], T, CS, u["kind"] == "tp").items():
                snr, act = snr_active(d, A.numpy()); rows.append(dict(c=c, steps=c * u["bits"], snr=snr, active=act, rec=rec, inp=inp))
            u = dict(u, T=T)
        meta = {k: v for k, v in u.items() if k not in ("path", "cost")}
        return dict(key=u["key"], ok=True, unit=meta, rows=rows, wall=time.time() - t0)
    except Exception as e:
        return dict(key=u["key"], ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc())


def _init(threads):
    torch.set_num_threads(threads)


def check():
    """single-pass versions against the repo functions, kodim01 lam 0.1"""
    torch.set_num_threads(6)
    p = [q for q in runner.IMAGES if Path(q).stem == "kodim01"][0]; d = runner._load(p, 0.1); X, Phi, lr1 = d["X"], d["Phi"], d["lr"]
    mx = np.abs(X).max(); dt = 1 / (2.5 * mx); nb = Phi.shape[1]
    for th, al, be in [(0.5, 0.125, 1.4), (1.0, 0.06, 2.0)]:
        eps = al / dt; g = be * 2 * lr1 / dt / eps
        mine = rate_run(X, 0.1, Phi, g, eps, th, [64, 256], [0.5])
        for N in [64, 256]:
            with redirect_stdout(io.StringIO()) as buf:
                ref = SLCA.spiking_LCA(X, 0.1, Phi, g, eps, N, nb, record=False, theta=th)
            sp = runner.SPIKES.search(buf.getvalue())
            a, rec, inp = mine[(N, 0.5)]
            print(f"rate th{th} a{al} b{be} N{N}: max|diff| {float((a - ref).abs().max()):.3g}, rec {rec:.1f} vs {sp.group(1)}, inp {inp:.1f} vs {sp.group(2)}")
    for m, (ep, st) in TP_MODES.items():
        T = 0.5 * 2.5 * mx; g = st * lr1 / ep
        mine = tp_run(X, 0.1, Phi, g, ep, 8, T, [3, 16], m == "tp")
        for c in [3, 16]:
            with redirect_stdout(io.StringIO()) as buf:
                ref = TPSLCA.spiking_LCA(X, 0.1, Phi, g, ep, 8, T, nb, c, record=False, live=m == "tp")
            sp = runner.SPIKES.search(buf.getvalue())
            a, rec, inp = mine[c]
            print(f"{m} 8 bits c{c}: max|diff| {float((a - ref).abs().max()):.3g}, rec {rec:.1f} vs {sp.group(1)}, inp {inp:.1f} vs {sp.group(2)}")


def main():
    workers, threads = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (6, 3)
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None   # e.g. kodim01: run only these images
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in open(RES)} if RES.exists() else set()
    us = [u for u in units(only) if u["key"] not in done]
    us.sort(key=lambda u: (u["image"], u["lam"]))   # same image and lambda together, so each worker's cache is reused
    print(f"{len(done)} done, {len(us)} to run ({workers} workers x {threads} threads)", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(threads,)) as pool, open(RES, "a") as fh:
        for r in pool.imap_unordered(work, us, chunksize=4):
            n += 1
            if r["ok"]:
                fh.write(json.dumps(r) + "\n"); fh.flush()
            else:
                print("FAILED", r["key"], r["error"], flush=True)
            if n % 50 == 0 or n == len(us):
                el = time.time() - t0; print(f"[{n}/{len(us)}] {el / 60:.1f} min, about {el / n * (len(us) - n) / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    check() if len(sys.argv) > 1 and sys.argv[1] == "check" else main()
