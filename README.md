# precision-motion-control · Precision wafer-stage motion control: identification, feedforward / feedback and disturbance compensation

English | [中文](README.zh-CN.md)

A linear-motor **wafer stage** taken through a motion-control engineer's workflow:
**closed-loop system identification → loop shaping (PID + lead + notch) → trajectory planning → mass / snap / friction feedforward → cogging compensation → fieldbus delay and packet-loss analysis → C++ port**,
plus a **SCARA wafer-transfer robot** module (kinematics, Lagrange dynamics, computed-torque control).

Every number below is produced by `run_all.py` (written to `results.json`); `tests.py` holds 9 self-checks, all passing.

```bash
pip install -r requirements.txt
python run_all.py        # full workflow, ~1 min -> results.json
python plot.py           # figures/*.png
python tests.py          # 9 self-checks (C++ cross-check needs g++)
python make_vectors.py && cd cpp && g++ -std=c++17 -O2 -o test_motion test_motion.cpp && ./test_motion
```

## Plant (`pmc/plant.py`)
| Item | Value |
|---|---|
| Rigid body | 3 kg mover + 2 kg chuck, ±150 N force limit |
| Mode 1 | 400 Hz, ζ 0.02, **non-collocated** (force on mover, encoder on chuck) |
| Mode 2 | 900 Hz, ζ 0.008, encoder-mount local mode (modal superposition, collocated-type) |
| Disturbances | Coulomb 1.5 N + viscous 8 N·s/m; cogging 1.2 N with 16 mm pitch |
| Sensing | 1 nm encoder + 0.5 nm noise; 0.02 N amplifier noise |
| Timing | 100 µs servo cycle; 1-sample computation delay + ZOH; optional bus delay and random packet loss (drive holds last frame) |

## Results
| Topic | Result |
|---|---|
| Closed-loop FRF + parametric fit | mass −0.33 %, mode frequencies +0.02 % / +0.005 %, loop delay 1.499 samples (true 1.5) |
| Identification at standstill | friction distorts the low-frequency FRF (mass +9 %) → identify while scanning at constant velocity |
| Cogging LUT, iterative | error 0.16 N → 0.004 N in 3 iterations |
| Loop shaping, fc = 100 Hz | without notch: **unstable** (+2.3 dB loop gain at 900 Hz); with notch: PM 32°, GM 6.2 dB, Ms 6.5 dB; stable for all ±10 % mode shifts (Ms ≤ 8.8 dB) |
| 26 mm step, 10 m/s², feedforward ladder | peak error 91.7 µm (FB only) → **0.30 µm** (mass + snap + friction FF + cogging LUT) |
| Trajectory order (friction off) | 2nd order 6.29 µm / 166.5 ms move+settle → 4th order + snap FF 0.30 µm / 133.4 ms (−20 %) |
| 0.25 m/s scan, 8 mm window | MA 995 → **82 nm**, MSD 1034 → **60 nm**; cumulative PSD pins the error at 15.6 Hz = speed / pole pitch |
| Feedforward timing | advance 0/1/2/3 samples → 2.61 / 1.38 / **0.30** / 1.12 µm |
| Disturbance observer | model-free: 1.03 µm, scan MA 312 nm; diverges at Q = 200 Hz; adds noise when models already exist |
| Fieldbus | −3.6° PM per 100 µs; unstable beyond 800 µs; 5 % packet loss: settle 84.5 → 99.0 ms; injected +2-sample latency identified as 3.499 samples |
| C++17 core | bit-identical controller output vs Python (20,000 samples), trajectory diff 2.7e-16 m, ~14 ns per servo step |
| SCARA robot, 0.59 m line | independent PD 174.5 µm → computed torque **1.09 µm**; payload model −33 %: 8.8 µm |

![loop](figures/ident_loop.png)
![ff](figures/ff_scan.png)
![robot](figures/robot.png)

## Limitations
Single axis; standstill Coulomb creep dominates the full-plant settle time (~85 ms) — next: LuGre model or integrator reset; no ILC yet; parameters are typical magnitudes, not a specific machine.
