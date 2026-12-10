// Embedded-style servo core: no heap allocation in the control path, fixed-size state.
// Mirrors pmc/control.py (Biquad, cascade) and pmc/trajectory.py (boxcar FIR chain).
#pragma once
#include <array>
#include <cstddef>
#include <cmath>
#include <algorithm>

namespace pmc {

struct Biquad {                     // direct form II transposed
    double b0{1}, b1{0}, b2{0}, a1{0}, a2{0};
    double z1{0}, z2{0};
    double step(double x) {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
    void reset() { z1 = z2 = 0; }
};

template <std::size_t N>
struct ServoController {            // u = K * cascade(e) + feedforward, with saturation
    double K{1};
    double u_max{150};
    std::array<Biquad, N> sec{};
    double step(double e, double ff) {
        double u = K * e;
        for (auto& s : sec) u = s.step(u);
        return std::clamp(u + ff, -u_max, u_max);
    }
};

// Moving-average (boxcar) filter with an integer-length ring buffer and running sum.
template <std::size_t MAXN>
struct Boxcar {
    std::array<double, MAXN> buf{};
    std::size_t n{1}, idx{0};
    double sum{0};
    double step(double x) {
        sum += x - buf[idx];
        buf[idx] = x;
        idx = (idx + 1) % n;
        return sum / static_cast<double>(n);
    }
};

// Setpoint generator: velocity rectangle -> boxcar(Ta) -> boxcar(Tj) -> boxcar(Ts) -> integrate.
template <std::size_t MAXN>
struct BoxcarTrajectory {
    std::array<Boxcar<MAXN>, 3> stage{};
    std::size_t nv{1}, k{0}, n_stages{3};
    double v_rect{0}, pos{0}, ts{1e-4};
    void init(double D, std::size_t Nv, std::size_t Na, std::size_t Nj, std::size_t Ns, double Ts) {
        ts = Ts; nv = Nv; k = 0; pos = 0;
        v_rect = D / (static_cast<double>(Nv) * Ts);
        std::size_t lens[3] = {Na, Nj, Ns};
        for (int i = 0; i < 3; ++i) { stage[i] = Boxcar<MAXN>{}; stage[i].n = lens[i]; }
    }
    double step() {                 // returns position setpoint for this sample
        double v = (k < nv) ? v_rect : 0.0;
        for (auto& s : stage) v = s.step(v);
        ++k;
        pos += v * ts;
        return pos;
    }
};

}  // namespace pmc
