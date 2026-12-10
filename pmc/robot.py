"""2-link SCARA wafer-transfer robot: kinematics, Lagrange dynamics, joint-space control.

Horizontal plane (gravity does not act on the joints). Links are uniform rods;
the end effector + wafer is a point mass at the tip.
"""
import numpy as np


class Scara:
    def __init__(self, l1=0.30, l2=0.25, m1=4.0, m2=2.5, m_tip=0.6, Jm=(0.02, 0.01), b=(0.5, 0.3)):
        self.l1, self.l2, self.m1, self.m2, self.m_tip = l1, l2, m1, m2, m_tip
        self.Jm = np.array(Jm)      # motor + gearbox reflected inertia per joint
        self.bj = np.array(b)       # joint viscous friction

    # ---------------- kinematics
    def fk(self, q):
        q1, q2 = q
        return np.array([self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2),
                         self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2)])

    def ik(self, p, elbow=+1):
        x, y = p
        c2 = (x * x + y * y - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        if abs(c2) > 1:
            raise ValueError('target out of workspace')
        q2 = elbow * np.arccos(c2)
        q1 = np.arctan2(y, x) - np.arctan2(self.l2 * np.sin(q2), self.l1 + self.l2 * np.cos(q2))
        return np.array([q1, q2])

    def jacobian(self, q):
        q1, q2 = q
        s1, c1, s12, c12 = np.sin(q1), np.cos(q1), np.sin(q1 + q2), np.cos(q1 + q2)
        return np.array([[-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                         [self.l1 * c1 + self.l2 * c12, self.l2 * c12]])

    # ---------------- dynamics  M(q) qdd + C(q, qd) qd + B qd = tau
    def _inertia_params(self, m_tip=None):
        mt = self.m_tip if m_tip is None else m_tip
        l1, l2, m1, m2 = self.l1, self.l2, self.m1, self.m2
        a = m1 * l1 ** 2 / 3 + m2 * l1 ** 2 + m2 * l2 ** 2 / 3 + mt * (l1 ** 2 + l2 ** 2)
        bb = m2 * l1 * l2 / 2 + mt * l1 * l2
        d = m2 * l2 ** 2 / 3 + mt * l2 ** 2
        return a, bb, d

    def M(self, q, m_tip=None):
        a, b, d = self._inertia_params(m_tip)
        c2 = np.cos(q[1])
        return np.array([[a + 2 * b * c2, d + b * c2], [d + b * c2, d]]) + np.diag(self.Jm)

    def Cqd(self, q, qd, m_tip=None):
        _, b, _ = self._inertia_params(m_tip)
        s2 = np.sin(q[1])
        return np.array([-b * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2), b * s2 * qd[0] ** 2])

    def qdd(self, q, qd, tau):
        return np.linalg.solve(self.M(q), tau - self.Cqd(q, qd) - self.bj * qd)

    def energy(self, q, qd):
        return 0.5 * qd @ self.M(q) @ qd


def cartesian_line(robot, p0, p1, prof):
    """Joint references for a straight Cartesian line following a scalar profile prof (0..1 * L)."""
    L = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / L
    s = prof['r'] / L
    P = p0[None, :] + np.outer(s * L, u)
    q = np.array([robot.ik(pp) for pp in P])
    return P, q


def simulate_robot(robot, q_ref, fs_ctrl, mode, kp=(2.0e4, 1.0e4), kd=(250.0, 120.0), m_tip_model=None,
                   tau_max=(80.0, 40.0), substeps=5):
    """mode: 'pd' (independent joint PD), 'pd_ff' (PD + diagonal inertia FF), 'ctc' (computed torque)."""
    dt = 1 / fs_ctrl
    qd_ref = np.gradient(q_ref, dt, axis=0)
    qdd_ref = np.gradient(qd_ref, dt, axis=0)
    q = q_ref[0].copy()
    qd = np.zeros(2)
    kp, kd, tau_max = np.array(kp), np.array(kd), np.array(tau_max)
    out = np.zeros_like(q_ref)
    taus = np.zeros_like(q_ref)
    for k in range(len(q_ref)):
        out[k] = q                       # joint angles measured at sample k
        e, ed = q_ref[k] - q, qd_ref[k] - qd
        if mode == 'pd':
            tau = kp * e + kd * ed
        elif mode == 'pd_ff':
            Mn = robot.M(q_ref[k], m_tip_model)
            tau = np.diag(Mn) * qdd_ref[k] + kp * e + kd * ed + robot.bj * qd_ref[k]
        elif mode == 'ctc':
            Mn = robot.M(q, m_tip_model)
            # gains expressed as accelerations (normalised by the nominal diagonal inertia)
            v = qdd_ref[k] + (kp * e + kd * ed) / np.diag(robot.M(q_ref[0], m_tip_model))
            tau = Mn @ v + robot.Cqd(q, qd, m_tip_model) + robot.bj * qd
        tau = np.clip(tau, -tau_max, tau_max)
        taus[k] = tau
        h = dt / substeps
        for _ in range(substeps):       # RK4 on the true dynamics
            f = lambda qq, vv: (vv, robot.qdd(qq, vv, tau))
            k1 = f(q, qd); k2 = f(q + h / 2 * k1[0], qd + h / 2 * k1[1])
            k3 = f(q + h / 2 * k2[0], qd + h / 2 * k2[1]); k4 = f(q + h * k3[0], qd + h * k3[1])
            q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            qd = qd + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return out, taus
