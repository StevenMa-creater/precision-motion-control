"""Full workflow: identify -> design -> feedforward -> disturbance compensation -> robustness.
Writes results.json and figures/*.png. Runtime ~1-2 min.
"""
import json
import numpy as np
from pmc.plant import StageParams, FS, discretize
from pmc import control as ctl
from pmc.sim import simulate, DOB
from pmc import ident
from pmc.trajectory import boxcar_profile

R = {}
p = StageParams()
Ad, Bd = discretize(p)
f_eval = np.logspace(0, np.log10(4990), 6000)


def P_true_d(f, extra=0):
    return p.frf(f) * np.exp(-2j * np.pi * f / FS * (1.5 + extra))


# ---------------------------------------------------------------- 1. identification
K0, s0 = ctl.design(lambda f: P_true_d(f), 30, p.m, None, lead_ratio=4, fi_ratio=8, flp_ratio=8)
n_id = int(8 * FS)
rng = np.random.default_rng(1)
d = rng.normal(0, 8, n_id)
v_id = 0.05
r_id = v_id * np.arange(n_id) / FS
out_id = simulate(p, K0, s0, r_id, ff=np.full(n_id, p.b * v_id + p.fc), d_inj=d, seed=2,
                  x0=[0, v_id, 0, v_id, 0, 0])
f_id, P_id, coh = ident.frf_closed_loop(d, out_id['u'], out_id['y'])
th, sol = ident.fit_parametric(f_id, P_id, coh)
pm_hat = ident.model_params(list(th.values()))
true = dict(m=p.m, f_res=p.f_res, zeta=p.zeta, b=p.b, f2=p.f2, zeta2=p.zeta2, gamma2=p.gamma2)
R['ident'] = {k: dict(fit=float(v), true=float(true[k]), err_pct=float(100 * (v / true[k] - 1))) for k, v in th.items()}
sel = (f_id > 5) & (f_id < 2500)
R['ident']['coherence_min_5_2500Hz'] = float(np.min(coh[sel]))
R['ident']['coherence_median_5_2500Hz'] = float(np.median(coh[sel]))
np.savez('figures/ident.npz', f=f_id, P=P_id, coh=coh)

# friction: constant-velocity runs with the identification controller, average force
v_levels = np.array([-0.2, -0.1, -0.05, 0.05, 0.1, 0.2])
f_means = []
for v in v_levels:
    n = int(0.6 * FS)
    r = v * np.arange(n) / FS
    o = simulate(p, K0, s0, r, seed=3, x0=[0, v, 0, v, 0, 0])
    # average over whole cogging periods to remove cogging
    per = int(round(p.cog_pitch / abs(v) * FS))
    seg = o['u'][int(0.2 * FS):]
    seg = seg[: (len(seg) // per) * per] if per <= len(seg) else seg
    f_means.append(seg.mean())
fc_hat, b_hat = ident.fit_friction(v_levels, np.array(f_means))
R['friction'] = dict(fc_fit=float(fc_hat), fc_true=p.fc, b_fit=float(b_hat), b_true=p.b)

# cogging: constant-velocity scan, controller force minus friction vs measured position
v_c = 0.1
n = int(0.8 * FS)
o = simulate(p, K0, s0, v_c * np.arange(n) / FS, ff=np.full(n, fc_hat + b_hat * v_c), seed=4,
             x0=[0, v_c, 0, v_c, 0, 0])
k0 = int(0.2 * FS)
cog_coef = ident.fit_cogging(o['y'][k0:], o['u'][k0:] - (fc_hat + b_hat * v_c), p.cog_pitch)
xx = np.linspace(0, p.cog_pitch, 200)
R['cogging'] = dict(amp_true=p.cog_amp, lut_max_error_N_iter=[])
# iterative refinement: run with the current LUT, fit what the controller still has to push, add it
for it in range(3):
    err = float(np.max(np.abs(ident.cogging_eval(cog_coef, xx, p.cog_pitch) - p.cogging(xx))))
    R['cogging']['lut_max_error_N_iter'].append(err)
    lut = lambda y, k, c=cog_coef.copy(): ident.cogging_eval(c, y, p.cog_pitch)
    o = simulate(p, K0, s0, v_c * np.arange(n) / FS, ff=np.full(n, fc_hat + b_hat * v_c), comp=lut, seed=4 + it,
                 x0=[0, v_c, 0, v_c, 0, 0])
    lut_now = ident.cogging_eval(cog_coef, o['y'][k0:], p.cog_pitch)
    cog_coef = cog_coef + ident.fit_cogging(o['y'][k0:], o['u'][k0:] - lut_now - (fc_hat + b_hat * v_c), p.cog_pitch)

# ---------------------------------------------------------------- 2. feedback design on the identified model
def P_hat_d(f, extra=0):
    return pm_hat.frf(f) * np.exp(-2j * np.pi * f / FS * (1.5 + extra))


FC = 100.0
design_kw = dict(lead_ratio=4, fi_ratio=5, flp_ratio=8)
K_nn, s_nn = ctl.design(P_hat_d, FC, pm_hat.m, None, **design_kw)
K, secs = ctl.design(P_hat_d, FC, pm_hat.m, pm_hat.f2, notch_width=0.3, notch_depth=0.02, **design_kw)


def loop_report(Kx, sx, extra=0, pp=None):
    pp = pp or p
    Adx, Bdx = discretize(pp)
    L = pp.frf(f_eval) * np.exp(-2j * np.pi * f_eval / FS * (1.5 + extra)) * Kx * ctl.sections_frf(sx, f_eval)
    mg = ctl.margins(L, f_eval)
    poles = ctl.closed_loop_poles(Adx, Bdx, pp.C, Kx, sx, 1 + extra)
    mg['max_pole'] = float(np.max(np.abs(poles)))
    mg['stable'] = bool(mg['max_pole'] < 1)
    # loop gain at the local mode (gain-stabilisation check)
    band = (f_eval > 0.8 * pp.f2) & (f_eval < 1.2 * pp.f2)
    mg['loop_gain_at_local_mode_dB'] = float(20 * np.log10(np.max(np.abs(L[band]))))
    return mg, L


R['feedback'] = {}
for name, (Kx, sx) in {'no_notch': (K_nn, s_nn), 'with_notch': (K, secs)}.items():
    mg, _ = loop_report(Kx, sx)
    R['feedback'][name] = mg
# robustness of the notched design: mode frequencies +/-10 %, extra bus delay
rob = []
for df1 in [0.9, 1.0, 1.1]:
    for df2 in [0.9, 1.0, 1.1]:
        pp = StageParams(f_res=p.f_res * df1, f2=p.f2 * df2)
        mg, _ = loop_report(K, secs, pp=pp)
        rob.append(dict(f_res=pp.f_res, f2=pp.f2, stable=mg['stable'], Ms_dB=mg['Ms_dB']))
R['feedback']['robustness_modes_pm10pct'] = rob
# no-notch design under the same +/-10 % shifts
R['feedback']['no_notch_unstable_cases'] = int(sum(
    not loop_report(K_nn, s_nn, pp=StageParams(f_res=p.f_res * a, f2=p.f2 * b))[0]['stable']
    for a in [0.9, 1.0, 1.1] for b in [0.9, 1.0, 1.1]))
R['feedback']['K'] = float(K)
_, L_nn = loop_report(K_nn, s_nn)
_, L_n = loop_report(K, secs)
np.savez('figures/loop.npz', f=f_eval, L_nn=L_nn, L=L_n, P_true=P_true_d(f_eval), P_fit=P_hat_d(f_eval))

# ---------------------------------------------------------------- 3. trajectory + feedforward
D = 0.026          # one die-step [m]
traj_kw = dict(D=D, vmax=0.5, amax=10.0, jmax=2500.0)
c4 = ident.snap_coefficient(pm_hat)
R['snap_coeff'] = dict(fit=float(c4), true=float(ident.snap_coefficient(p)))
WIN = 20e-9        # settling window [m]


def metrics(tr, out, win=WIN):
    e = out['e']
    n_move = int(tr['t_move'] * FS)
    after = np.abs(e[n_move:])
    bad = np.where(after > win)[0]
    settle = (bad[-1] + 1) / FS if len(bad) else 0.0
    return dict(peak_err_um=float(np.max(np.abs(e[:n_move])) * 1e6),
                settle_ms=float(settle * 1e3),
                peak_force_N=float(np.max(np.abs(out['u']))),
                rms_50ms_after_move_nm=float(np.sqrt(np.mean(e[n_move + int(0.05 * FS):] ** 2)) * 1e9))


def ff_model(tr, snap=True):
    F = pm_hat.m * tr['a']
    if snap:
        F = F + c4 * tr['s']
    return F


def ff_fric(tr):
    return fc_hat * np.tanh(tr['v'] / 1e-4) + b_hat * tr['v']


cog_lut = lambda y, k: ident.cogging_eval(cog_coef, y, p.cog_pitch)

# trajectory order comparison. Coulomb friction is switched off here so that the
# comparison isolates what the profile excites (vibration); with friction the stop-phase
# creep dominates settling (reported in the ladder below).
R['trajectory'] = {}
p_nf = StageParams(fc=0.0)
tr2 = boxcar_profile(D, 0.5, 10.0)
tr3 = boxcar_profile(**traj_kw)
tr4 = boxcar_profile(**traj_kw, Ts=1 / pm_hat.f_res)
tr4b = boxcar_profile(**traj_kw, Ts=0.6 / pm_hat.f_res)
for name, trx, snap in [('2nd_order', tr2, False), ('3rd_order', tr3, False),
                        ('4th_order_Ts_1_over_fres', tr4, True), ('4th_order_Ts_0.6_over_fres', tr4b, True)]:
    o = simulate(p_nf, K, secs, trx['r'], ff=ff_model(trx, snap=snap), ff_dist=b_hat * trx['v'], comp=cog_lut, seed=5)
    m = metrics(trx, o)
    m['t_move_ms'] = trx['t_move'] * 1e3
    m['move_plus_settle_ms'] = m['t_move_ms'] + m['settle_ms']
    R['trajectory'][name] = m

# feedforward / compensation ladder on the 4th-order profile
tr = tr4
ladder = [
    ('FB only', dict()),
    ('+ mass FF', dict(ff=ff_model(tr, snap=False))),
    ('+ snap FF', dict(ff=ff_model(tr))),
    ('+ friction FF', dict(ff=ff_model(tr), ff_dist=ff_fric(tr))),
    ('+ cogging LUT', dict(ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut)),
    ('mass+snap FF + DOB (model-free)', dict(ff=ff_model(tr), dob=DOB(pm_hat.m, 100.0))),
    ('full FF + DOB on residual', dict(ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut, dob=DOB(pm_hat.m, 100.0))),
]
R['ff_ladder'] = {}
logs = {}
for name, kw in ladder:
    o = simulate(p, K, secs, tr['r'], seed=5, **kw)
    R['ff_ladder'][name] = metrics(tr, o)
    logs[name] = o['e']
np.savez('figures/ladder.npz', t=tr['t'], r=tr['r'], **{k.replace(' ', '_'): v for k, v in logs.items()})

# ---------------------------------------------------------------- 4. scanning (constant velocity): MA / MSD
def scan_case(kw_fn, v=0.25, L=0.06, win_m=0.008):
    tr = boxcar_profile(L, v, 10.0, 2500.0, Ts=1 / pm_hat.f_res, tail=0.05)
    o = simulate(p, K, secs, tr['r'], seed=6, **kw_fn(tr))
    n_win = int(round(win_m / v * FS))
    vel = tr['v']
    cv = np.where(np.abs(vel - v) < 1e-6)[0]
    e = o['e'][cv]
    ma = np.convolve(e, np.ones(n_win) / n_win, mode='valid')
    e2 = np.convolve(e ** 2, np.ones(n_win) / n_win, mode='valid')
    msd = np.sqrt(np.maximum(e2 - ma ** 2, 0))
    return dict(MA_max_nm=float(np.max(np.abs(ma)) * 1e9), MSD_max_nm=float(np.max(msd) * 1e9)), o['e'][cv]


R['scan'] = {}
scan_logs = {}
for name, fn in [('mass+snap+friction FF', lambda tr: dict(ff=ff_model(tr), ff_dist=ff_fric(tr))),
                 ('+ cogging LUT', lambda tr: dict(ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut)),
                 ('mass+snap FF + DOB', lambda tr: dict(ff=ff_model(tr), dob=DOB(pm_hat.m, 100.0)))]:
    R['scan'][name], scan_logs[name] = scan_case(fn)
np.savez('figures/scan.npz', **{k.replace(' ', '_').replace('+', 'p'): v for k, v in scan_logs.items()})

# error spectrum (time / frequency analysis): where does the residual come from?
from scipy import signal as sg
fpsd, Pe = sg.welch(scan_logs['mass+snap+friction FF'], fs=FS, nperseg=2048)
cum = np.sqrt(np.cumsum(Pe) * (fpsd[1] - fpsd[0]))
f_cog = 0.25 / p.cog_pitch
R['scan']['cpsd_total_nm'] = float(cum[-1] * 1e9)
R['scan']['cogging_freq_Hz'] = float(f_cog)
np.savez('figures/psd.npz', f=fpsd, P=Pe)

# DOB bandwidth limit (closed-loop poles are not available in closed form with the DOB,
# so check by simulation: bounded, small error = OK)
R['dob_bandwidth'] = []
for fq in [50, 100, 150, 200]:
    o = simulate(p, K, secs, tr['r'], ff=ff_model(tr), dob=DOB(pm_hat.m, fq), seed=5)
    mm = metrics(tr, o)
    mm['fq_Hz'] = fq
    mm['diverged'] = bool(np.max(np.abs(o['e'][-500:])) > 1e-5)
    R['dob_bandwidth'].append(mm)

# feedforward timing alignment
R['ff_timing'] = []
for sh in [0, 1, 2, 3]:
    o = simulate(p, K, secs, tr['r'], ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut, seed=5, ff_shift=sh)
    mm = metrics(tr, o)
    mm['shift_samples'] = sh
    R['ff_timing'].append(mm)

# ---------------------------------------------------------------- 5. fieldbus delay / packet loss
R['comm'] = {'delay': [], 'loss': []}
for extra in [0, 1, 2, 3, 4]:
    mg, _ = loop_report(K, secs, extra=extra)
    entry = dict(extra_delay_samples=extra, extra_delay_us=extra * 1e6 / FS, pm=mg['pm'],
                 Ms_dB=mg['Ms_dB'], stable=mg['stable'])
    if mg['stable']:
        o = simulate(p, K, secs, tr['r'], ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut, seed=5,
                     extra_delay=extra)
        entry.update(metrics(tr, o))
    R['comm']['delay'].append(entry)
for loss in [0.0, 0.01, 0.05]:
    ms = [metrics(tr, simulate(p, K, secs, tr['r'], ff=ff_model(tr), ff_dist=ff_fric(tr), comp=cog_lut,
                               seed=sd, loss=loss))
          for sd in range(5)]
    R['comm']['loss'].append(dict(loss=loss, settle_ms=float(np.mean([m['settle_ms'] for m in ms])),
                                  peak_err_um=float(np.mean([m['peak_err_um'] for m in ms])),
                                  rms_50ms_after_move_nm=float(np.mean([m['rms_50ms_after_move_nm'] for m in ms]))))

# max stable extra bus delay with the nominal controller
max_ok = 0
for extra in range(0, 30):
    if loop_report(K, secs, extra=extra)[0]['stable']:
        max_ok = extra
    else:
        break
R['comm']['max_stable_extra_delay_samples'] = max_ok
R['comm']['max_stable_extra_delay_us'] = max_ok * 1e6 / FS

# fault localisation: identify the loop delay from the FRF phase slope.
# A drive/bus fault that adds 2 samples of latency shows up in the identified delay.
R['delay_diagnosis'] = []
for extra in [0, 2]:
    o = simulate(p, K0, s0, r_id, ff=np.full(n_id, p.b * v_id + p.fc), d_inj=d, seed=2,
                 x0=[0, v_id, 0, v_id, 0, 0], extra_delay=extra)
    ff_, Pm, ch = ident.frf_closed_loop(d, o['u'], o['y'])
    thd, _ = ident.fit_parametric(ff_, Pm, ch, fit_delay=True)
    R['delay_diagnosis'].append(dict(injected_extra_samples=extra, true_total_samples=1.5 + extra,
                                     identified_total_samples=float(thd['delay'])))

# ---------------------------------------------------------------- 6. SCARA wafer-transfer robot
from pmc.robot import Scara, cartesian_line, simulate_robot
rb = Scara()
fs_r = 2000
p0, p1 = np.array([0.40, -0.15]), np.array([0.15, 0.38])
Lr = float(np.linalg.norm(p1 - p0))
prof = boxcar_profile(Lr, 1.0, 6.0, 150.0, fs=fs_r, tail=0.2)
Pr, qr = cartesian_line(rb, p0, p1, prof)
sig_min = min(np.linalg.svd(rb.jacobian(q))[1][-1] for q in qr)
R['robot'] = dict(path_length_m=Lr, move_time_s=prof['t_move'], min_singular_value_J=float(sig_min), cases={})
n_r = int(prof['t_move'] * fs_r)
robot_logs = {}
for name, mode, mt in [('independent joint PD', 'pd', None), ('PD + inertia FF', 'pd_ff', None),
                       ('computed torque', 'ctc', None), ('computed torque, payload model -33%', 'ctc', 0.4)]:
    q, tau = simulate_robot(rb, qr, fs_r, mode, m_tip_model=mt)
    Pc = np.array([rb.fk(x) for x in q])
    err = np.linalg.norm(Pc - Pr, axis=1)
    R['robot']['cases'][name] = dict(max_path_err_um=float(err[:n_r].max() * 1e6),
                                     end_err_um=float(err[n_r]) * 1e6,
                                     peak_torque_Nm=[float(x) for x in np.abs(tau).max(0)])
    robot_logs[name] = err
# kinematics self-check: IK(FK(q)) round trip
qs = np.random.default_rng(0).uniform([-2.5, 0.2], [2.5, 2.8], (1000, 2))
R['robot']['ik_fk_roundtrip_max_err_rad'] = float(max(np.max(np.abs(np.angle(np.exp(1j * (rb.ik(rb.fk(q)) - q)))))
                                                       for q in qs))
np.savez('figures/robot.npz', t=prof['t'], P=Pr, **{k.replace(' ', '_').replace(',', '').replace('%', 'pct'): v
                                                     for k, v in robot_logs.items()})

json.dump(R, open('results.json', 'w'), indent=2, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
