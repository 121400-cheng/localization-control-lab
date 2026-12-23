#include "ekf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Compares C++17/Eigen 8-state EKF against Python golden trace.
// Usage: ekf_check [inputs_csv] [golden_trace_csv]
int main(int argc, char** argv) {
    const std::string inputs_path = (argc >= 2) ? argv[1] : "out/E08/python_golden_inputs.csv";
    const std::string golden_path = (argc >= 3) ? argv[2] : "out/E08/python_golden_trace.csv";

    std::ifstream fin(inputs_path);
    std::ifstream fref(golden_path);
    if (!fin.is_open() || !fref.is_open()) {
        std::cerr << "Error: cannot open input/golden CSVs:\n"
                  << "  inputs: " << inputs_path << "\n"
                  << "  golden: " << golden_path << "\n"
                  << "Run: python run.py --stage E08\n";
        return 1;
    }

    lcl::GNSSIMUEKF ekf;
    ekf.initialize(0.0, Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.5, 0.7), std::atan2(0.7, 1.5));

    std::string line_in, line_ref;
    std::getline(fin, line_in);
    std::getline(fref, line_ref);

    double max_state_err = 0.0;
    double max_cov_trace_err = 0.0;
    int first_diff_idx = -1;
    int count = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    while (std::getline(fin, line_in) && std::getline(fref, line_ref)) {
        std::stringstream si(line_in), sr(line_ref);
        std::string tok;
        std::vector<double> vi, vr;
        while (std::getline(si, tok, ',')) vi.push_back(std::stod(tok));
        while (std::getline(sr, tok, ',')) vr.push_back(std::stod(tok));
        if (vi.size() < 8 || vr.size() < 10) continue;

        const double dt = vi[1];
        const Eigen::Vector3d u(vi[2], vi[3], vi[4]);
        const bool has_gnss = (vi[5] > 0.5);
        if (count > 0) ekf.predict(u, dt, false);
        if (has_gnss) ekf.update(Eigen::Vector2d(vi[6], vi[7]));

        double err = 0.0;
        for (int k = 0; k < 8; ++k) {
            const double diff = (k == 4)
                ? std::abs(lcl::wrap_angle(ekf.state()(k) - vr[k + 1]))
                : std::abs(ekf.state()(k) - vr[k + 1]);
            err = std::max(err, diff);
        }
        const double cov_err = std::abs(ekf.cov().trace() - vr[9]);
        if (err > 1e-9 && first_diff_idx < 0) first_diff_idx = count;
        max_state_err = std::max(max_state_err, err);
        max_cov_trace_err = std::max(max_cov_trace_err, cov_err);
        ++count;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << std::setprecision(12)
              << "C++17/Eigen EKF check steps: " << count << "\n"
              << "Max state abs err: " << max_state_err << "\n"
              << "Max cov trace abs err: " << max_cov_trace_err << "\n"
              << "First diff > 1e-9 idx: " << first_diff_idx << "\n"
              << "Total runtime [ms]: " << ms << "\n"
              << "Mean step time [us]: " << (count > 0 ? (ms * 1000.0 / count) : 0.0) << "\n";
    return (count > 0 && max_state_err < 1e-9 && max_cov_trace_err < 1e-10) ? 0 : 2;
}
