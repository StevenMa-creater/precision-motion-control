"""Closed-loop servo simulation at the 10 kHz servo rate.

Timing model (what a real drive does):
  sample y[k] -> compute u[k] -> apply at k+1 (one-sample computation delay)
  plus `extra_delay` samples of fieldbus delay, optional packet loss (hold last),
  ZOH actuator, quantised encoder.
"""
import numpy as np
from .plant import StageParams, discretize, FS
from .control import Biquad


class DOB:
    """Disturbance observer on the nominal rigid-body model m_hat*s^2.

    d_hat = Q(z) * ( u_applied - m_hat * s^2 * y )
    Q is a 2nd-order low-pass so Q*s^2 is proper. Optional notches at the
    identified modes are placed in BOTH paths (keeps the estimate unbiased at
    low frequency while stopping the flexible modes, which m*s^2 does not
    describe, from entering the observer loop).
    """

    def __init__(self, m_hat, fq, fs=FS, zeta=0.7, delay=0, notches=()):
        from .control import lowpass2, tustin, notch
        self.m_hat = m_hat
        w = 2 * np.pi * fq
        b, a = lowpass2(fq, zeta)
        bb, aa = tustin([1, 0, 0], [1, 2 * zeta * w, w * w], fq)
        self.u_path = [Biquad(b, a)] + [Biquad(*notch(f0, 0.02, 0.3)) for f0 in notches]
        self.y_path = [Biquad(bb * w * w, aa)] + [Biquad(*notch(f0, 0.02, 0.3)) for f0 in notches]
        self.ubuf = [0.0] * (delay + 1)

    def step(self, y, u_applied):
        self.ubuf.append(u_applied)
        u_al = self.ubuf.pop(0)
        for s in self.u_path:
            u_al = s.step(u_al)
        for s in self.y_path:
            y = s.step(y)
        return u_al - self.m_hat * y


def simulate(p: StageParams, K, sections, r, ff=None, extra_delay=0, loss=0.0, seed=0,
             dob=None, dob_gain=1.0, comp=None, noise=True, x0=None, d_inj=None, ff_shift=2, ff_dist=None):
    """r: position setpoint array.
    ff:      model feedforward force (mass / snap) array or None.
    ff_dist: model-based disturbance feedforward (friction model) array or None.
    comp(y_meas, k) -> position-dependent disturbance compensation (cogging LUT).
    dob:     disturbance observer; it is fed the applied force MINUS the model-based
             disturbance compensation, so it only estimates what the models miss
             (otherwise friction would be compensated twice)."""
    rng = np.random.default_rng(seed)
    Ad, Bd = discretize(p)
    secs = [Biquad(b, a) for b, a in sections]
    n = len(r)
    x = np.zeros(6) if x0 is None else np.array(x0, float)
    y_log = np.zeros(n)
    u_log = np.zeros(n)
    x2_log = np.zeros(n)
    d_hat_log = np.zeros(n)
    pipe = [(0.0, 0.0)] * (1 + extra_delay)   # command pipeline (computation + bus)
    last_rx = (0.0, 0.0)

    def at(arr, k):
        kk = min(k + ff_shift + extra_delay, n - 1)
        return arr[kk]
    d_hat = 0.0
    for k in range(n):
        # measurement
        ym = x[2] + x[4] + (rng.normal(0, p.enc_noise) if noise else 0.0)
        ym = np.round(ym / p.enc_res) * p.enc_res
        e = r[k] - ym
        u = K * e
        for s in secs:
            u = s.step(u)
        # setpoint is known in advance: send the force the stage will need when this
        # command lands. ff_shift = 2 samples = 1 computation delay + ZOH + the
        # half-sample offset of sampled setpoint derivatives (tuned, see README)
        known = 0.0
        if ff is not None:
            u += at(ff, k)
        if ff_dist is not None:
            known += at(ff_dist, k)
        if comp is not None:
            known += comp(ym, k)
        u += known
        if dob is not None:
            u += dob_gain * d_hat             # d_hat estimates friction+cogging+load force
        if d_inj is not None:
            u += d_inj[k]
        u = float(np.clip(u, -p.f_max, p.f_max))
        u_log[k] = u
        # fieldbus: command computed now arrives after the pipeline
        pipe.append((u, known))
        rx = pipe.pop(0)
        if loss > 0 and rng.random() < loss:
            rx = last_rx                      # drive holds last valid setpoint
        last_rx = rx
        arrived = rx[0]
        if dob is not None:
            d_hat = dob.step(ym, arrived - rx[1])
        # plant
        F = arrived - p.friction(x[1]) - p.cogging(x[0])
        if noise:
            F += rng.normal(0, p.force_noise)
        x = Ad @ x + Bd * F
        y_log[k] = ym
        x2_log[k] = x[2] + x[4]
        d_hat_log[k] = d_hat
    return dict(y=y_log, u=u_log, x2=x2_log, e=r - y_log, d_hat=d_hat_log)
