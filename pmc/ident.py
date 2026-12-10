"""System identification.

1. Closed-loop non-parametric FRF: a broadband force d is injected at the plant
   input while a low-bandwidth controller keeps the stage in place.
   P = S_dy / S_du  (cross-spectra with the injected signal, so measurement
   noise and the feedback path drop out: the standard indirect method).
2. Parametric fit of a physical model (rigid mass + non-collocated 2-mass mode
   + local mode + known servo delay) by nonlinear least squares on the complex
   log error, weighted by coherence.
3. Friction (Coulomb + viscous) from constant-velocity runs and cogging
   (Fourier series in position) from the controller force during a scan.
"""
import numpy as np
from scipy import signal, optimize
from .plant import StageParams, FS


def frf_closed_loop(d, u, y, fs=FS, nper=8192):
    f, Sdu = signal.csd(d, u, fs=fs, nperseg=nper)
    _, Sdy = signal.csd(d, y, fs=fs, nperseg=nper)
    _, Sdd = signal.welch(d, fs=fs, nperseg=nper)
    _, Syy = signal.welch(y, fs=fs, nperseg=nper)
    P = Sdy / Sdu
    coh = np.abs(Sdy) ** 2 / (Sdd * Syy)
    return f, P, coh


RATIO_FIXED = 0.4  # m2/m is not identifiable from the load-side FRF (it cancels), see README


def model_params(theta):
    m, f1, z1, b, f2, z2, g2 = theta
    return StageParams(m1=m * (1 - RATIO_FIXED), m2=m * RATIO_FIXED, f_res=f1, zeta=z1, b=b,
                       f2=f2, zeta2=z2, gamma2=g2)


def snap_coefficient(pp):
    """1/P(s) = m s^2 + c4 s^4 + ...  ->  c4 = m (1/w1^2 - gamma2/w2^2)."""
    w1, w2 = 2 * np.pi * pp.f_res, 2 * np.pi * pp.f2
    return pp.m * (1 / w1 ** 2 - pp.gamma2 / w2 ** 2)


def model_frf(theta, f, delay_samples=1.5):
    p = model_params(theta)
    return p.frf(f) * np.exp(-2j * np.pi * f / FS * delay_samples)


def fit_parametric(f, P, coh, fmin=5, fmax=2500, fit_delay=False):
    sel = (f >= fmin) & (f <= fmax) & (coh > 0.6)
    ff, PP, w = f[sel], P[sel], np.sqrt(coh[sel])
    # initial guess from the data: mass from the rigid-body line, modes from peaks
    m0 = np.median(1 / (np.abs(PP[ff < 60]) * (2 * np.pi * ff[ff < 60]) ** 2))
    dev = np.abs(PP) * m0 * (2 * np.pi * ff) ** 2
    lo = (ff > 150) & (ff < 650)
    hi = (ff > 650) & (ff < 2000)
    f1 = ff[lo][np.argmax(dev[lo])]
    f2 = ff[hi][np.argmax(dev[hi])]
    x0 = np.array([m0, f1, 0.03, 5.0, f2, 0.01, 0.5])
    lb = [0.5 * m0, 0.8 * f1, 0.002, 0.0, 0.9 * f2, 0.001, 0.05]
    ub = [2.0 * m0, 1.2 * f1, 0.2, 100.0, 1.1 * f2, 0.1, 3.0]

    if fit_delay:
        x0 = np.append(x0, 1.0); lb = lb + [0.0]; ub = ub + [20.0]

    def res(th):
        if fit_delay:
            e = np.log(model_frf(th[:-1], ff, delay_samples=th[-1]) / PP)
        else:
            e = np.log(model_frf(th, ff) / PP)
        return np.concatenate([w * e.real, w * e.imag])

    sol = optimize.least_squares(res, x0, bounds=(lb, ub), x_scale='jac')
    names = ['m', 'f_res', 'zeta', 'b', 'f2', 'zeta2', 'gamma2'] + (['delay'] if fit_delay else [])
    return dict(zip(names, sol.x)), sol


def fit_friction(v_levels, f_mean):
    """F = Fc*sign(v) + b*v by least squares."""
    A = np.column_stack([np.sign(v_levels), v_levels])
    (fc, b), *_ = np.linalg.lstsq(A, f_mean, rcond=None)
    return fc, b


def fit_cogging(x, force, pitch, n_harm=3):
    cols = []
    for h in range(1, n_harm + 1):
        cols += [np.sin(2 * np.pi * h * x / pitch), np.cos(2 * np.pi * h * x / pitch)]
    A = np.column_stack(cols + [np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, force, rcond=None)
    return coef


def cogging_eval(coef, x, pitch):
    n_harm = (len(coef) - 1) // 2
    out = np.zeros_like(np.asarray(x, float))
    for h in range(1, n_harm + 1):
        out = out + coef[2 * h - 2] * np.sin(2 * np.pi * h * x / pitch) + coef[2 * h - 1] * np.cos(2 * np.pi * h * x / pitch)
    return out
