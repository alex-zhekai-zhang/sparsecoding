# Sparse Coding for Spiking Neural networks

See [`Alternative_Coding_Methods.pdf`](Alternative_Coding_Methods.pdf) for formulations.

To visualize Phi, run `python SNN/config.py n` for an index n in Phi, or `python SNN/config.py` to see all of it.



| | |
|---|---|
| Images | Kodak `kodim01`–`kodim24`, grayscale, long side 512 px, whitened, 8×8 patches scaled to unit variance per image |
| Dictionary | 64×128, non-negative ISTA on 100k whitened patches of all 24 images, λ = 0.1 |
| Step units | 1/L = 1/‖Φ‖₂²; a step of k/L means ε·lr = k/L |
| LCA reference | Non-negative LCA, ε = 1, step 1/L, 1–1000 iterations |
| Rate (live) | 8 configs (legend), chosen on `kodim01` from θ {1, 4, 16, 64} × ε {0.1, 0.5, 1} × step {0.53, …, 680}/L; dt = 1/(2.5·max\|X\|), decode the last 90% of steps; 8–65,536 steps |
| Latency (live) | ε = 0.1, step 4/L, T = 2.5·max\|X\|, S = 512 |
| TP (live) | ε = 0.2, step 3/L, T = 2.5·max\|X\|, 9 bits, 1–128 cycles (steps = 9 × cycles) |
| Snapshot modes | ε = 1, step 1.95/L; latency and rate snapshot at S = 512, TP snapshot at 9 bits |
| Du et al. | `baselines/lesscool_ratecodedSLCA.py`, dt = 0.01, all steps decoded |

SNR = 10·log10(mean(W²)/MSE) on the whitened image W. Spike counts are recurrent spikes per patch.

### SNR against timesteps

<img src="output/runner_kodak/figures/timesteps_lam0.1.png" width="600" alt="SNR against timesteps, λ = 0.1">

### SNR against recurrent spikes

<img src="output/runner_kodak/figures/spikes_lam0.1.png" width="450" alt="SNR against recurrent spikes, λ = 0.1">


## Rounding error

The latency and temporal pattern codes only check the threshold at integer timesteps, so values are rounded down: in latency coding, u_i − λ·lr = 4.5dt fires at timestep S − 4.0 instead of S − 4.5 and represents 4.0dt; in temporal pattern coding, 8.2q is sent as [..., 1, 0, 0, 0] = 8q. Instead of hard-resetting v at the start of each cycle, the leftover membrane potential (0.5dt in the example) is carried into the next cycle, where it makes later spikes fire slightly earlier and adds the missing value back to u_i. Since u_i is a leaky integrator, the correction is not exact: recent leftovers are weighted more than older ones.

See `errorbound.png` for informal calculations; formalization will be added soon.

Earlier single-setting Kodak results (λ = 0.1, 204,800 steps) are in `output/kodak_long_runs/results.csv`; older tests are in `legacy_tests/`.
