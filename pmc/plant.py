"""Linear-motor wafer stage: two-mass flexible model with friction, cogging and sensor effects.

States: [x1, v1, x2, v2, q, qd]
  x1  motor / carriage side (force, friction and cogging act here)
  x2  chuck / load side (the linear encoder measures here -> non-collocated)
  q   local mode of the encoder-head / chuck mount, added by modal superposition
      (in-phase, collocated-type: anti-resonance followed by a resonance)
Measured position y = x2 + q.
"""
import numpy as np
from scipy.linalg import expm

FS = 10_000.0          # servo rate [Hz] (EtherCAT-class cycle 100 us)
TS = 1.0 / FS


class StageParams:
    def __init__(self, **kw):
        self.m1 = 3.0          # carriage + motor coil [kg]
        self.m2 = 2.0          # chuck + wafer [kg]
        self.f_res = 400.0     # first flexible mode [Hz]
        self.zeta = 0.02       # modal damping
        self.b = 8.0           # viscous friction of guides [N s/m]
        self.fc = 1.5          # Coulomb friction [N]
        self.cog_amp = 1.2     # cogging force amplitude [N]
        self.cog_pitch = 0.016 # cogging period = magnet pole pitch [m]
        self.f_max = 150.0     # amplifier force limit [N]
        self.enc_res = 1e-9    # encoder resolution [m]
        self.enc_noise = 0.5e-9  # sensor noise sigma [m]
        self.force_noise = 0.02  # amplifier current noise sigma [N]
        self.f2 = 900.0        # local mode [Hz]
        self.zeta2 = 0.008
        self.gamma2 = 0.8      # modal participation relative to rigid body
        for k, v in kw.items():
            setattr(self, k, v)

    @property
    def m(self):
        return self.m1 + self.m2

    @property
    def k(self):
        mu = self.m1 * self.m2 / self.m
        return (2 * np.pi * self.f_res) ** 2 * mu

    @property
    def c(self):
        mu = self.m1 * self.m2 / self.m
        return 2 * self.zeta * np.sqrt(self.k * mu)

    def AB(self):
        m1, m2, k, c, b = self.m1, self.m2, self.k, self.c, self.b
        w2 = 2 * np.pi * self.f2
        A = np.zeros((6, 6))
        A[:4, :4] = [[0, 1, 0, 0],
                     [-k / m1, -(c + b) / m1, k / m1, c / m1],
                     [0, 0, 0, 1],
                     [k / m2, c / m2, -k / m2, -c / m2]]
        A[4, 5] = 1
        A[5, 4:] = [-w2 * w2, -2 * self.zeta2 * w2]
        B = np.array([0, 1 / m1, 0, 0, 0, self.gamma2 / self.m])
        return A, B

    C = np.array([0, 0, 1, 0, 1, 0.0])

    def frf(self, f):
        """True continuous FRF from force to load position x2."""
        A, B = self.AB()
        s = 2j * np.pi * np.asarray(f)
        return np.array([self.C @ np.linalg.solve(si * np.eye(6) - A, B) for si in s])

    def friction(self, v):
        return self.fc * np.tanh(v / 1e-4)

    def cogging(self, x):
        return self.cog_amp * np.sin(2 * np.pi * x / self.cog_pitch)


def discretize(p, ts=TS):
    A, B = p.AB()
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A
    M[:n, n] = B
    E = expm(M * ts)
    return E[:n, :n], E[:n, n]
