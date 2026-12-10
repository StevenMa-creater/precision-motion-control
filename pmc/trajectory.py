"""Point-to-point setpoints by cascaded moving-average (boxcar) filters.

A velocity rectangle of duration T_v filtered by normalised boxcars of length
T_a, T_j, T_s gives 2nd / 3rd / 4th-order profiles (bounded acc / jerk / snap).
Each boxcar has a sinc spectrum with zeros at n / T, so choosing T_j (or T_s)
as an integer multiple of the resonance period puts a spectral zero on the
flexible mode (built-in input shaping).

The same structure is a FIR filter chain with integer-sample delay lines,
which is how it is implemented in cpp/motion.hpp.
"""
import numpy as np
from .plant import FS


def boxcar_profile(D, vmax, amax, jmax=None, smax=None, fs=FS, Tj=None, Ts=None, tail=0.15):
    """The limits hold only if T_v >= T_a + T_j + T_s; otherwise the ramp-down of the
    acceleration overlaps the ramp-up of the deceleration and jerk/snap add up (up to 2x).
    For short strokes the peak velocity is therefore lowered to satisfy that condition."""
    if jmax is not None or Tj is not None:
        Tj = Tj if Tj is not None else amax / jmax
    if smax is not None or Ts is not None:
        Ts = Ts if Ts is not None else (jmax / smax)
    T_extra = (Tj or 0.0) + (Ts or 0.0)
    v_short = amax / 2 * (-T_extra + np.sqrt(T_extra ** 2 + 4 * D / amax))
    vpk = min(vmax, v_short)
    Tv = D / vpk
    Ta = vpk / amax
    Ns = [int(round(Tv * fs)), int(round(Ta * fs))]
    if Tj is not None:
        Ns.append(int(round(Tj * fs)))
    if Ts is not None:
        Ns.append(int(round(Ts * fs)))
    Ns = [max(n, 1) for n in Ns]
    n_move = sum(Ns) - len(Ns) + 1
    n_tot = n_move + int(tail * fs)
    v = np.zeros(n_tot)
    v[:Ns[0]] = D / (Ns[0] / fs)          # exact area = D
    for n in Ns[1:]:
        k = np.ones(n) / n
        v = np.convolve(v, k)[:n_tot]
    r = np.cumsum(v) / fs
    a = np.gradient(v, 1 / fs)
    j = np.gradient(a, 1 / fs)
    s = np.gradient(j, 1 / fs)
    t = np.arange(n_tot) / fs
    return dict(t=t, r=r, v=v, a=a, j=j, s=s, t_move=n_move / fs, N=Ns, v_peak=vpk)


def derivatives_exact(r, fs=FS):
    """Backward-difference derivatives used by the feedforward (causal, what a drive would see)."""
    v = np.diff(r, prepend=r[0]) * fs
    a = np.diff(v, prepend=v[0]) * fs
    j = np.diff(a, prepend=a[0]) * fs
    s = np.diff(j, prepend=j[0]) * fs
    return v, a, j, s
