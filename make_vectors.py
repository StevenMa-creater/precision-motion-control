"""Reference vectors for the C++ cross-check (cpp/test_motion.cpp)."""
import numpy as np
from pmc.plant import StageParams, FS
from pmc import control as ctl
from pmc.control import Biquad
from pmc.trajectory import boxcar_profile

p = StageParams()
P = lambda f: p.frf(f) * np.exp(-2j * np.pi * f / FS * 1.5)
K, secs = ctl.design(P, 100.0, p.m, p.f2, notch_width=0.3, notch_depth=0.02, lead_ratio=4, fi_ratio=5, flp_ratio=8)
rng = np.random.default_rng(7)
n = 20000
e = rng.normal(0, 1e-6, n) + 2e-6 * np.sin(2 * np.pi * 37 * np.arange(n) / FS)
ff = rng.normal(0, 5, n)
bqs = [Biquad(b, a) for b, a in secs]
lines = ['CTRL %.17g %d' % (K, len(secs))]
for b, a in secs:
    lines.append(' '.join('%.17g' % x for x in list(b) + list(a)))
lines.append('SIG %d' % n)
for k in range(n):
    u = K * e[k]
    for s in bqs:
        u = s.step(u)
    lines.append('%.17g %.17g %.17g' % (e[k], ff[k], u + ff[k]))
tr = boxcar_profile(0.026, 0.5, 10.0, 2500.0, Ts=1 / 400.0, tail=0.05)
Nv, Na, Nj, Ns = tr['N']
lines.append('TRAJ %.17g %d %d %d %d %d' % (0.026, Nv, Na, Nj, Ns, len(tr['r'])))
lines += ['%.17g' % r for r in tr['r']]
open('cpp/vectors.txt', 'w').write('\n'.join(lines) + '\n')
print('wrote cpp/vectors.txt')
