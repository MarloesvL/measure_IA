import numpy as np


def zscores(X):
    """Per-entry t-statistics of the mean over realisations (axis 0), real and imaginary parts
    separately; entries with no scatter (exactly zero by construction) are dropped."""
    X = np.asarray(X)
    n = len(X)
    out = []
    for part in (X.real, X.imag):
        m, s = part.mean(0), part.std(0, ddof=1) / np.sqrt(n)
        ok = s > 1e-12 * max(np.abs(part).max(), 1e-300)
        out.append(np.where(ok, m / np.where(ok, s, 1), np.nan))
    z = np.empty(out[0].shape, complex)
    z.real, z.imag = out          # not out[0] + 1j * out[1]: 1j * nan = nan + nanj
    return z


def summary(z, keep=None):
    zz = np.concatenate([z.real.ravel(), z.imag.ravel()])
    zz = zz[np.isfinite(zz)]
    return f"max|z| {np.abs(zz).max():5.1f}, rms z {np.sqrt((zz ** 2).mean()):.2f} over {len(zz)} values"
