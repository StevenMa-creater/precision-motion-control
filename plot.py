"""Figures for the README (run after run_all.py)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 130})
R = json.load(open('results.json'))
C = ['#1f4e79', '#c0504d', '#4f9d69', '#e39b2d', '#7f6aa8', '#777777']

# ---------- 1. identification + loop shaping
idd, lp = np.load('figures/ident.npz'), np.load('figures/loop.npz')
fig, ax = plt.subplots(2, 2, figsize=(10, 6.2))
f, P, coh = idd['f'], idd['P'], idd['coh']
sel = (f > 3) & (f < 3000)
ax[0, 0].loglog(f[sel], np.abs(P[sel]), '.', ms=2, color='#999', label='measured FRF (closed loop)')
ax[0, 0].loglog(lp['f'], np.abs(lp['P_fit']), color=C[1], label='parametric fit')
ax[0, 0].loglog(lp['f'], np.abs(lp['P_true']), '--', color=C[0], lw=0.8, label='true plant')
ax[0, 0].set(title='Plant FRF: force -> position', ylabel='|P| [m/N]', xlim=(3, 3000))
ax[0, 0].legend(fontsize=7)
ax[1, 0].semilogx(f[sel], np.degrees(np.unwrap(np.angle(P[sel]))), '.', ms=2, color='#999')
ax[1, 0].semilogx(lp['f'], np.degrees(np.unwrap(np.angle(lp['P_fit']))), color=C[1])
ax[1, 0].set(xlabel='Frequency [Hz]', ylabel='phase [deg]', xlim=(3, 3000))
for L, lab, c in [(lp['L_nn'], 'no notch (unstable)', C[3]), (lp['L'], 'with notch @ f2', C[0])]:
    ax[0, 1].loglog(lp['f'], np.abs(L), color=c, label=lab)
    ax[1, 1].semilogx(lp['f'], 20 * np.log10(np.abs(1 / (1 + L))), color=c, label=lab)
ax[0, 1].axhline(1, color='k', lw=0.6)
ax[0, 1].set(title='Open loop |L|', xlim=(3, 4000))
ax[0, 1].legend(fontsize=7)
ax[1, 1].axhline(6, color='k', ls=':', lw=0.8)
ax[1, 1].set(title='Sensitivity |S| [dB] (dotted: 6 dB)', xlabel='Frequency [Hz]', xlim=(3, 4000), ylim=(-60, 30))
fig.tight_layout()
fig.savefig('figures/ident_loop.png')

# ---------- 2. feedforward ladder + scan
ld = np.load('figures/ladder.npz')
t = ld['t'] * 1e3
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
keys = [('FB_only', 'FB only'), ('+_mass_FF', '+ mass FF'), ('+_friction_FF', '+ friction FF'),
        ('+_cogging_LUT', '+ snap + cogging LUT (final)')]
for (k, lab), c in zip(keys, C):
    ax[0].plot(t, np.abs(ld[k]) * 1e6, color=c, label=lab, lw=0.9)
ax[0].set_yscale('log'); ax[0].set(ylim=(1e-3, 300), xlabel='t [ms]', ylabel='|e| [um]',
                                   title='26 mm step: servo error')
ax[0].legend(fontsize=7)
sc = np.load('figures/scan.npz')
for (k, lab), c in zip([('masspsnappfriction_FF', 'model FF'), ('p_cogging_LUT', '+ cogging LUT'),
                        ('masspsnap_FF_p_DOB', 'mass/snap FF + DOB')], C):
    e = sc[k]
    ax[1].plot(np.arange(len(e)) / 10, e * 1e9, color=c, lw=0.7, label=lab)
ax[1].set(xlabel='t in constant-velocity scan [ms]', ylabel='e [nm]', title='0.25 m/s scan error')
ax[1].legend(fontsize=7)
ps = np.load('figures/psd.npz')
cum = np.sqrt(np.cumsum(ps['P']) * (ps['f'][1] - ps['f'][0])) * 1e9
ax[2].semilogx(ps['f'][1:], cum[1:], color=C[0])
ax[2].axvline(R['scan']['cogging_freq_Hz'], color=C[1], ls='--', lw=0.8)
ax[2].text(R['scan']['cogging_freq_Hz'] * 1.1, cum[-1] * 0.3, 'cogging\n%.1f Hz' % R['scan']['cogging_freq_Hz'],
           color=C[1], fontsize=7)
ax[2].set(xlabel='Frequency [Hz]', ylabel='cumulative RMS [nm]', title='Cumulative PSD (model FF only)')
fig.tight_layout()
fig.savefig('figures/ff_scan.png')

# ---------- 3. robot
rbd = np.load('figures/robot.npz')
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(rbd['P'][:, 0], rbd['P'][:, 1], color=C[0])
ax[0].set(aspect='equal', title='SCARA straight-line wafer transfer', xlabel='x [m]', ylabel='y [m]')
ax[0].plot(0, 0, 'ks')
for k, c in zip(['independent_joint_PD', 'PD_+_inertia_FF', 'computed_torque', 'computed_torque_payload_model_-33pct'], C):
    ax[1].semilogy(rbd['t'] * 1e3, np.maximum(rbd[k], 1e-9) * 1e6, color=c, lw=0.9, label=k.replace('_', ' '))
ax[1].set(xlabel='t [ms]', ylabel='Cartesian path error [um]', ylim=(1e-2, 500))
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig('figures/robot.png')
print('ok')
