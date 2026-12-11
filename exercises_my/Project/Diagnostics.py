"""Minimal MCMC checks for emcee chains (functions only, safe to import)."""
import numpy as np
import emcee
import matplotlib.pyplot as plt


def split_rhat(raw):
    """Split-R-hat per parameter. raw: (steps, walkers, params), burn-in removed.
    Every walker is cut into two halves; R-hat compares all half-walkers."""
    n = raw.shape[0] // 2
    x = np.concatenate([raw[:n], raw[n:2 * n]], axis=1)          # (n, 2*walkers, params)
    W = x.var(axis=0, ddof=1).mean(axis=0)                       # within half-walkers
    B = n * x.mean(axis=0).var(axis=0, ddof=1)                   # between half-walkers
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def check_runs(readers, ncols=3):
    """One line per chain (tau, N/tau, acceptance, max split-R-hat) and a grid of log-prob plots."""
    nrows = int(np.ceil(len(readers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.7 * nrows), squeeze=False)
    for ax, (name, r) in zip(axes.flat, readers.items()):
        raw, lp = r.get_chain(), r.get_log_prob()
        tau = emcee.autocorr.integrated_time(raw, tol=0).max()
        burn = int(3 * tau)
        rhat = split_rhat(raw[burn:]).max()
        print(f"{name:22s} tau_max {tau:5.0f}   N/tau {raw.shape[0] / tau:4.0f}   "
              f"acceptance {r.accepted.mean() / r.iteration:.2f}   split-R-hat max {rhat:.3f}")

        top = np.percentile(lp, 99.9)
        ax.plot(lp, alpha=0.3, lw=0.5)
        ax.axvline(burn, color="k", ls="--", lw=0.8)              # burn-in = 3 tau
        ax.set_ylim(top - 30, top + 2)
        ax.set_title(name, fontsize=9)
    for ax in list(axes.flat)[len(readers):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def posterior(reader, burn=None):
    """Flat posterior sample: burn-in (default 3 tau_max) removed, walkers merged."""
    raw = reader.get_chain()
    if burn is None:
        burn = int(3 * emcee.autocorr.integrated_time(raw, tol=0).max())
    return raw[burn:].reshape(-1, raw.shape[2])