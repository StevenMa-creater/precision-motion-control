#include "motion.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>
#include <string>

int main() {
    std::ifstream f("vectors.txt");
    std::string tag; std::size_t nsec;
    double K; f >> tag >> K >> nsec;
    pmc::ServoController<5> c; c.K = K; c.u_max = 1e300;
    for (std::size_t i = 0; i < nsec; ++i) {
        double b0, b1, b2, a0, a1, a2; f >> b0 >> b1 >> b2 >> a0 >> a1 >> a2;
        c.sec[i] = pmc::Biquad{b0, b1, b2, a1, a2};
    }
    for (std::size_t i = nsec; i < 5; ++i) c.sec[i] = pmc::Biquad{};
    std::size_t n; f >> tag >> n;
    double maxd = 0, maxu = 0;
    std::vector<double> es(n);
    for (std::size_t k = 0; k < n; ++k) {
        double e, ff, u_ref; f >> e >> ff >> u_ref; es[k] = e;
        double u = c.step(e, ff);
        maxd = std::max(maxd, std::fabs(u - u_ref));
        maxu = std::max(maxu, std::fabs(u_ref));
    }
    std::printf("controller: %zu samples, max |C++ - Python| = %.3e N (max |u| %.1f N)\n", n, maxd, maxu);

    double D; std::size_t Nv, Na, Nj, Ns, nt; f >> tag >> D >> Nv >> Na >> Nj >> Ns >> nt;
    pmc::BoxcarTrajectory<512> tr; tr.init(D, Nv, Na, Nj, Ns, 1e-4);
    double maxr = 0;
    for (std::size_t k = 0; k < nt; ++k) { double r; f >> r; maxr = std::max(maxr, std::fabs(tr.step() - r)); }
    std::printf("trajectory: %zu samples, max |C++ - Python| = %.3e m\n", nt, maxr);

    // timing of one servo cycle (controller only)
    pmc::ServoController<5> c2 = c; volatile double sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    const int reps = 2000000;
    for (int i = 0; i < reps; ++i) sink = sink + c2.step(es[i % n], 0.0);
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
    std::printf("controller step: %.1f ns per cycle (budget 100000 ns at 10 kHz)\n", ns);
    bool ok = maxd < 1e-9 && maxr < 1e-12;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
