#include "ekf.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Reads ../out/E08/python_golden_inputs.csv and compares against ../out/E08/python_golden_trace.csv
int main() {
    std::ifstream fin("../out/E08/python_golden_inputs.csv");
    std::ifstream fref("../out/E08/python_golden_trace.csv");
    if (!fin.is_open() || !fref.is_open()) {
        std::cerr << "Error: run Python golden trace generator first: python experiments/E08/check_consistency.py\n";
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

        double dt = vi[1];
        Eigen::Vector3d u(vi[2], vi[3], vi[4]);
        bool has_gnss = (vi[5] > 0.5);
        if (count > 0) ekf.predict(u, dt);
        if (has_gnss) ekf.update(Eigen::Vector2d(vi[6], vi[7]));

        double err = 0.0;
        for (int k = 0; k < 8; ++k) {
            err = std::max(err, std::abs(ekf.state()(k) - vr[k + 1]));
        }
        double cov_err = std::abs(ekf.cov().trace() - vr[9]);
        if (err > 1e-9 && first_diff_idx < 0) first_diff_idx = count;
        max_state_err = std::max(max_state_err, err);
        max_cov_trace_err = std::max(max_cov_trace_err, cov_err);
        ++count;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << std::setprecision(12)
              << "C++17/Eigen EKF check steps: " << count << "\n"
              << "Max state abs err: " << max_state_err << "\n"
              << "Max cov trace abs err: " << max_cov_trace_err << "\n"
              << "First diff > 1e-9 idx: " << first_diff_idx << "\n"
              << "Total runtime [ms]: " << ms << "\n";
    return (max_state_err < 1e-9) ? 0 : 2;
}
