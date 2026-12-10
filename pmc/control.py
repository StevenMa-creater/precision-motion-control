"""Feedback controller design (loop shaping) as a cascade of discrete biquads.

C(s) = K * PI(s) * Lead(s) * LP2(s) * Notch(s)
Each section is discretised with Tustin + pre-warping at its own key frequency,
which keeps notch and low-pass corners exactly where they were designed.
"""
import numpy as np
from scipy import signal
from .plant import FS

TWO_PI = 2 * np.pi


def tustin(num, den, f_warp, fs=FS):
    w = TWO_PI * f_warp
    K = w / np.tan(w / (2 * fs))
    b, a = signal.bilinear(num, den, fs=K / 2)
    b = np.atleast_1d(b).astype(float)
    a = np.atleast_1d(a).astype(float)
    # same-length descending powers of z == ascending powers of z^-1; pad the tail to a biquad
    n = max(len(b), len(a))
    b = np.pad(b, (n - len(b), 0))
    a = np.pad(a, (n - len(a), 0))
    b = np.pad(b, (0, 3 - n))
    a = np.pad(a, (0, 3 - n))
    return b / a[0], a / a[0]


def closed_loop_poles(Ad, Bd, Cd, K, sections, delay):
    """Exact discrete closed-loop poles: plant (ZOH) * z^-delay * K*C(z), unity feedback."""
    num_p, den_p = signal.ss2tf(Ad, Bd.reshape(-1, 1), Cd.reshape(1, -1), np.zeros((1, 1)))
    num_p = np.trim_zeros(num_p[0], 'f')  # descending z, i.e. z^-1 ascending after padding
    # convert plant to z^-1 form
    n = len(den_p)
    num_p = np.pad(num_p, (n - len(num_p), 0))
    Nc, Dc = np.array([K]), np.array([1.0])
    for b, a in sections:
        Nc, Dc = np.convolve(Nc, b), np.convolve(Dc, a)
    Nl = np.convolve(np.concatenate([np.zeros(delay), num_p]), Nc)
    Dl = np.convolve(den_p, Dc)
    m = max(len(Nl), len(Dl))
    char = np.pad(Dl, (0, m - len(Dl))) + np.pad(Nl, (0, m - len(Nl)))
    return np.roots(char)


def pi_section(fi):
    wi = TWO_PI * fi
    return tustin([1, wi], [1, 0], fi)


def lead_section(fz, fp):
    wz, wp = TWO_PI * fz, TWO_PI * fp
    return tustin([1 / wz, 1], [1 / wp, 1], np.sqrt(fz * fp))


def lowpass2(f0, zeta=0.7):
    w = TWO_PI * f0
    return tustin([w * w], [1, 2 * zeta * w, w * w], f0)


def notch(f0, zeta_num, zeta_den):
    w = TWO_PI * f0
    return tustin([1, 2 * zeta_num * w, w * w], [1, 2 * zeta_den * w, w * w], f0)


class Biquad:
    """Direct form II transposed; identical arithmetic to cpp/motion.hpp."""

    def __init__(self, b, a):
        self.b0, self.b1, self.b2 = map(float, b)
        self.a1, self.a2 = float(a[1]), float(a[2])
        self.z1 = self.z2 = 0.0

    def step(self, x):
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y

    def reset(self):
        self.z1 = self.z2 = 0.0


def sections_frf(sections, f, fs=FS):
    z = np.exp(1j * TWO_PI * np.asarray(f) / fs)
    H = np.ones_like(z)
    for b, a in sections:
        H *= (b[0] + b[1] / z + b[2] / z ** 2) / (a[0] + a[1] / z + a[2] / z ** 2)
    return H


def design(P_frf_fn, fc, m_hat, f_notch=None, notch_width=0.25, notch_depth=0.02,
           lead_ratio=3.0, fi_ratio=5.0, flp_ratio=5.0, integrator=True):
    """Return (K, sections). P_frf_fn(f) must include delays (measured FRF model)."""
    secs = [lead_section(fc / lead_ratio, fc * lead_ratio), lowpass2(fc * flp_ratio, 0.7)]
    if integrator:
        secs.insert(0, pi_section(fc / fi_ratio))
    if f_notch is not None:
        secs.append(notch(f_notch, notch_depth, notch_width))
    L0 = P_frf_fn(np.array([fc])) * sections_frf(secs, np.array([fc]))
    K = 1.0 / abs(L0[0])
    return K, secs


def margins(L, f):
    """Gain margin, phase margin, modulus margin (max |S|) from an open-loop FRF."""
    S = 1 / (1 + L)
    Ms = np.max(np.abs(S))
    mag = np.abs(L)
    ph = np.unwrap(np.angle(L))
    # crossover (first time |L| drops below 1)
    idx = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    fc = f[idx[0]] if len(idx) else np.nan
    pm = np.degrees(np.pi + ph[idx[0]]) if len(idx) else np.nan
    # phase margin wrapped into (-180, 180]
    pm = (pm + 180) % 360 - 180 if not np.isnan(pm) else pm
    # gain margin: min over -180 crossings above fc
    gm = np.inf
    wrapped = np.angle(L)
    cross = np.where(np.sign(np.imag(L[:-1])) != np.sign(np.imag(L[1:])))[0]
    for i in cross:
        if np.real(L[i]) < 0 and f[i] > (fc if not np.isnan(fc) else 0):
            gm = min(gm, -20 * np.log10(mag[i]))
    return dict(fc=float(fc), pm=float(pm), gm=float(gm), Ms_dB=float(20 * np.log10(Ms)),
                stable_nyquist_proxy=bool(Ms < 1e3))
