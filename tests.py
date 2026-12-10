"""Self-checks. Run: python -m pytest -q tests.py   (or python tests.py)"""
import os
import shutil
import subprocess
import numpy as np
from pmc.plant import StageParams, FS, discretize
from pmc import control as ctl
from pmc.sim import simulate, DOB
from pmc.trajectory import boxcar_profile
from pmc import ident
from pmc.robot import Scara, simulate_robot

p = StageParams()
P = lambda f: p.frf(f) * np.exp(-2j * np.pi * f / FS * 1.5)
KW = dict(lead_ratio=4, fi_ratio=5, flp_ratio=8)


def test_trajectory_limits_and_distance():
    tr = boxcar_profile(0.026, 0.5, 10.0, 2500.0, Ts=1 / 400)
    assert abs(tr['r'][-1] - 0.026) < 1e-12
    assert tr['v'].max() <= 0.5 + 1e-9
    # short stroke: peak velocity lowered so that the jerk limit still holds
    assert np.abs(tr['a']).max() <= 10.0 * 1.01
    assert np.abs(tr['j']).max() <= 2500.0 * 1.02


def test_prewarped_notch_centre():
    b, a = ctl.notch(900.0, 0.02, 0.3)
    f = np.linspace(800, 1000, 20001)
    H = np.abs(ctl.sections_frf([(b, a)], f))
    assert abs(f[np.argmin(H)] - 900.0) < 0.05
    assert abs(H.min() - 0.02 / 0.3) < 1e-3          # depth = zeta_num / zeta_den


def test_pole_analysis_matches_simulation():
    """Pole-based verdicts (notch: stable, no notch: unstable) must agree with a time simulation."""
    Ad, Bd = discretize(p)
    quiet = StageParams(fc=0, cog_amp=0, force_noise=0, enc_noise=0, enc_res=1e-15)
    for f_notch, expect_stable in [(p.f2, True), (None, False)]:
        K, s = ctl.design(P, 100, p.m, f_notch, notch_width=0.3, notch_depth=0.02, **KW)
        stable = np.max(np.abs(ctl.closed_loop_poles(Ad, Bd, p.C, K, s, 1))) < 1
        assert stable == expect_stable
        r = np.full(int(3 * FS), 1e-6)
        o = simulate(quiet, K, s, r, noise=False)
        early = np.std(o['e'][int(0.5 * FS):int(0.7 * FS)])
        late = np.std(o['e'][-int(0.2 * FS):])
        growing = late > 10 * early or np.abs(o['u']).max() >= quiet.f_max
        assert growing == (not expect_stable)


def test_identification_and_snap_coefficient():
    K0, s0 = ctl.design(P, 30, p.m, None, **KW)
    n = int(6 * FS)
    d = np.random.default_rng(1).normal(0, 8, n)
    v = 0.05
    o = simulate(p, K0, s0, v * np.arange(n) / FS, ff=np.full(n, p.b * v + p.fc), d_inj=d, seed=2,
                 x0=[0, v, 0, v, 0, 0])
    f, Pm, coh = ident.frf_closed_loop(d, o['u'], o['y'])
    th, _ = ident.fit_parametric(f, Pm, coh)
    assert abs(th['m'] / p.m - 1) < 0.01
    assert abs(th['f_res'] / p.f_res - 1) < 0.005
    assert abs(th['f2'] / p.f2 - 1) < 0.005
    c4 = ident.snap_coefficient(ident.model_params(list(th.values())))
    assert abs(c4 / ident.snap_coefficient(p) - 1) < 0.02


def test_snap_coefficient_is_low_frequency_inverse():
    """1/P(s) = m s^2 + c4 s^4 + O(s^6): check numerically on the true continuous FRF (no delay)."""
    f = np.array([2.0, 4.0])
    s = 2j * np.pi * f
    resid = (1 / p.frf(f) - p.m * s ** 2) / s ** 4
    # viscous friction adds a b*s term; remove it before comparing
    resid = (1 / p.frf(f) - p.m * s ** 2 - p.b * s) / s ** 4
    assert np.allclose(resid.real, ident.snap_coefficient(p), rtol=0.05)


def test_dob_estimates_constant_force():
    m = 5.0
    ob = DOB(m, 120)
    x = v = 0.0
    T = 1 / FS
    est = []
    for k in range(4000):
        u = 20 * np.sin(2 * np.pi * 5 * k * T)
        dist = 1.0 if k > 1000 else 0.0
        est.append(ob.step(x, u))
        a = (u - dist) / m
        x += v * T + 0.5 * a * T * T
        v += a * T
    assert abs(np.mean(est[2500:]) - 1.0) < 0.02


def test_robot_kinematics_and_energy():
    rb = Scara(b=(0.0, 0.0))
    for q in np.random.default_rng(0).uniform([-2.5, 0.2], [2.5, 2.8], (200, 2)):
        assert np.max(np.abs(np.angle(np.exp(1j * (rb.ik(rb.fk(q)) - q))))) < 1e-9
        # Jacobian vs finite differences
        J = rb.jacobian(q)
        h = 1e-7
        Jn = np.column_stack([(rb.fk(q + h * e) - rb.fk(q - h * e)) / (2 * h) for e in np.eye(2)])
        assert np.allclose(J, Jn, atol=1e-6)
    # free motion without friction conserves kinetic energy (checks M and C consistency)
    q, qd = np.array([0.3, 1.0]), np.array([2.0, -3.0])
    E0 = rb.energy(q, qd)
    h = 1e-4
    for _ in range(5000):
        f = lambda qq, vv: (vv, rb.qdd(qq, vv, np.zeros(2)))
        k1 = f(q, qd); k2 = f(q + h / 2 * k1[0], qd + h / 2 * k1[1])
        k3 = f(q + h / 2 * k2[0], qd + h / 2 * k2[1]); k4 = f(q + h * k3[0], qd + h * k3[1])
        q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        qd = qd + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    assert abs(rb.energy(q, qd) / E0 - 1) < 1e-6


def test_computed_torque_beats_pd():
    from pmc.robot import cartesian_line
    rb = Scara()
    p0, p1 = np.array([0.40, -0.15]), np.array([0.15, 0.38])
    prof = boxcar_profile(float(np.linalg.norm(p1 - p0)), 1.0, 6.0, 150.0, fs=2000, tail=0.05)
    Pr, qr = cartesian_line(rb, p0, p1, prof)
    errs = {}
    for mode in ['pd', 'ctc']:
        q, _ = simulate_robot(rb, qr, 2000, mode)
        errs[mode] = np.max(np.linalg.norm(np.array([rb.fk(x) for x in q]) - Pr, axis=1))
    assert errs['ctc'] < 2e-6 and errs['pd'] > 50 * errs['ctc']


def test_cpp_matches_python():
    if shutil.which('g++') is None:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(['python3', 'make_vectors.py'], cwd=here, check=True, capture_output=True)
    subprocess.run(['g++', '-std=c++17', '-O2', '-o', 'test_motion', 'test_motion.cpp'],
                   cwd=os.path.join(here, 'cpp'), check=True)
    out = subprocess.run(['./test_motion'], cwd=os.path.join(here, 'cpp'), capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


if __name__ == '__main__':
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name)
            except AssertionError as ex:
                fails += 1
                print('FAIL', name, ex)
    sys.exit(1 if fails else 0)
