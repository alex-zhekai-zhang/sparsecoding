import sys
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent))  # so SNN.config can be imported when running this file directly
import SNN.config as config

bins = 512   # latency bins per cycle
period = 8   # phase bins: steps per oscillation; even, so phase pi lands on a step
cycles = 16
def spiking_LCA(input, lamby, Phi, lr, epsilon, bins, T, num_bases, cycles, period=period, record=True, live=True):   # bins = latency bins, period = phase bins, T = cycle length in value units (largest representable |x| or |a|); live=False is snapshot mode
    S = bins * period   # steps per cycle
    Phi = torch.tensor(Phi, dtype=torch.complex64)
    x = torch.tensor(input).to(torch.complex64)   # no ON/OFF split: negative values have phase pi
    I = torch.eye(num_bases, dtype=torch.complex64)
    feedforward = lr * Phi.conj().T * epsilon
    recurrent = (I - lr * (Phi.conj().T @ Phi)) * epsilon

    u = torch.zeros_like(feedforward @ x) # same shape as the input current, so x can be one patch or a matrix of patches (one per column)
    u_prev = torch.zeros_like(feedforward @ x)
    v = torch.zeros_like(u)   # oscillating membrane; v.real is the membrane potential
    dt = T / S
    theta = T + lr*lamby
    w = 2 * np.pi / period   # phase advance per step
    R = torch.exp(torch.tensor(-1j * w))   # one step of oscillation
    x_phase = torch.round(torch.angle(x) / w) % period   # step within the oscillation at which each input fires
    vs, spikes = [], []
    start, n_out, n_in = time.perf_counter(), 0, 0   # wall-clock and spike counts, for comparing against spiking_LCA
    fired = torch.zeros(u.shape)
    if not live:   # snapshot mode: v only sees u at the start of each cycle, with a per-cycle leak
        for c in range(cycles):
            u_prev = u
            u = (1-epsilon)*u   # per-cycle leak
            I = 0
            v = v * fired   # unfired neurons restart; fired ones keep their leftover
            fired = torch.zeros(u.shape)
            v += u_prev # IF neuron with u_prev added to previous leftovers, so over time, it averages the rounding error out
            t_first = torch.full(u.shape, S) # step of each neuron's first spike this cycle; S = hasn't fired

            for t in range(S):
                s = (v.real >= theta) & (fired == 0)#spikes
                fired += s
                v = v - s * ((t * dt + lr*lamby) * torch.sgn(v) + T - t * dt)   # v - theta: ramp and lambda along v, the spike's value at the spike's phase (real)
                v = v + dt * (fired == 0) * torch.sgn(v)   # ramp: amplitude grows with slope 1, as what you're adding is in phase
                input_spikes_feedforward = (torch.clamp(torch.round((S - x.abs()/dt - x_phase) / period), min=0) * period + x_phase == t).to(torch.complex64)
                input_spikes_recurrent = s.to(torch.complex64)
                n_out, n_in = n_out + s.sum(), n_in + input_spikes_feedforward.real.sum()
                I += feedforward @ input_spikes_feedforward + recurrent @ input_spikes_recurrent
                u = u + I * dt   # v only sees u at the start of the next cycle
                v, u, I = v * R, u * R, I * R   # everything resonates; multiplying by R adds w to phase
                if record:
                    vs += [v.real]; spikes += [s]
                else:
                    t_first = torch.where(s & (t_first == S), t, t_first)   # only track first spikes: storing every step for thousands of patches won't fit in memory
        print(f"phase snapshot: {S * cycles} steps ({bins} bins x {period} phases, dt={dt:.3g}), {n_out.item() / (x.shape[1] if x.dim() > 1 else 1):.0f} recurrent spikes/patch, {n_in.item() / (x.shape[1] if x.dim() > 1 else 1):.0f} input spikes/patch, {time.perf_counter() - start:.1f}s")
        if not record:
            return (T - t_first * dt) * torch.exp(1j * w * (t_first % period)) * (t_first < S)   # decode the final cycle; neurons that never fired get 0
        spikes = torch.stack(spikes)
        final_cycle = spikes[-S:]
        diditspike = final_cycle.any(0)
        t_last = final_cycle.int().argmax(0)
        a = (T - t_last * dt) * torch.exp(1j * w * (t_last % period)) * diditspike

        return a, torch.stack(vs), spikes
    for c in range(cycles):
        u_prev = u
        I = 0
        v = v * fired   # unfired neurons restart; fired ones keep their leftover
        fired = torch.zeros(u.shape)
        v += u_prev # IF neuron with u_prev added to previous leftovers, so over time, it averages the rounding error out
        t_first = torch.full(u.shape, S) # step of each neuron's first spike this cycle; S = hasn't fired

        for t in range(S):
            s = (v.real >= theta) & (fired == 0)#spikes
            fired += s
            v = v - s * ((t * dt + lr*lamby) * torch.sgn(v) + T - t * dt)   # v - theta: ramp and lambda along v, the spike's value at the spike's phase (real)
            v = v + dt * (fired == 0) * torch.sgn(v)   # ramp: amplitude grows with slope 1
            input_spikes_feedforward = (torch.clamp(torch.round((S - x.abs()/dt - x_phase) / period), min=0) * period + x_phase == t).to(torch.complex64)
            input_spikes_recurrent = s.to(torch.complex64)
            n_out, n_in = n_out + s.sum(), n_in + input_spikes_feedforward.real.sum()
            I += feedforward @ input_spikes_feedforward + recurrent @ input_spikes_recurrent
            u_old = u
            u = (1 - epsilon / S) * u + I * dt  # per-step leak, as in spiking_LCA
            v = v + (u - u_old) * (fired == 0)   # live u
            v, u, I = v * R, u * R, I * R   # everything resonates
            if record:
                vs += [v.real]; spikes += [s]
            else:
                t_first = torch.where(s & (t_first == S), t, t_first)   # only track first spikes: storing every step for thousands of patches won't fit in memory
    print(f"phase: {S * cycles} steps ({bins} bins x {period} phases, dt={dt:.3g}), {n_out.item() / (x.shape[1] if x.dim() > 1 else 1):.0f} recurrent spikes/patch, {n_in.item() / (x.shape[1] if x.dim() > 1 else 1):.0f} input spikes/patch, {time.perf_counter() - start:.1f}s")
    if not record:
        return (T - t_first * dt) * torch.exp(1j * w * (t_first % period)) * (t_first < S)   # decode the final cycle; neurons that never fired get 0
    spikes = torch.stack(spikes)
    final_cycle = spikes[-S:]
    diditspike = final_cycle.any(0)
    t_last = final_cycle.int().argmax(0)
    a = (T - t_last * dt) * torch.exp(1j * w * (t_last % period)) * diditspike

    return a, torch.stack(vs), spikes

if __name__ == "__main__":
    Phi = config.Phi
    image = config.image - config.image.mean()
    T = 2.5 * np.abs(image).max()   # cycle covers 2.5x the largest input, so large coefficients are not clipped
    a, vs, spikes = spiking_LCA(image, config.lamby, Phi, config.step_size, config.epsilon, bins, T, Phi.shape[1], cycles)
    print(a)
    plt.imshow(spikes.T, aspect='auto', interpolation='nearest')
    plt.show()
