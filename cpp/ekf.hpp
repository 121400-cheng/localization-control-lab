#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <deque>

namespace lcl {

inline constexpr double kPi = 3.14159265358979323846264338327950288;

inline double wrap_angle(double angle) {
    const double two_pi = 2.0 * kPi;
    double w = std::fmod(angle + kPi, two_pi);
    if (w < 0.0) w += two_pi;
    return w - kPi;
}

struct EKFConfig {
    double accel_noise_std = 0.05;
    double gyro_noise_std = 0.004;
    double accel_bias_rw_std = 0.001;
    double gyro_bias_rw_std = 0.0002;
    double gnss_pos_std = 0.5;
    double init_pos_std = 1.0;
    double init_vel_std = 1.0;
    double init_yaw_std = 0.15;
    double init_bax_std = 0.05;
    double init_bay_std = 0.05;
    double init_bgz_std = 0.01;
    double gate_chi2 = 13.816;
    double min_eig_eps = 1e-12;
    double history_buffer_s = 2.0;
    bool use_joseph_form = true;
    bool enable_gating = false;
    int max_consecutive_rejects = 0;      // 0 = disabled (match baseline)
    double cov_inflate_factor = 10.0;     // covariance inflation on gating lockout
};

struct UpdateInfo {
    bool accepted = true;
    bool lockout_reset = false;
    Eigen::Vector2d innovation = Eigen::Vector2d::Zero();
    double nis = 0.0;
    double min_eig = 0.0;
};

struct HistoryEntry {
    double t = 0.0;
    Eigen::Matrix<double, 8, 1> x = Eigen::Matrix<double, 8, 1>::Zero();
    Eigen::Matrix<double, 8, 8> P = Eigen::Matrix<double, 8, 8>::Zero();
    Eigen::Vector3d u = Eigen::Vector3d::Zero();
    double dt = 0.0;
    bool has_u = false;
};

// 8-state GNSS/IMU Loosely Coupled EKF matching src/estimation/ekf.py
// State X = [px, py, vx, vy, yaw, bax, bay, bgz]^T
class GNSSIMUEKF {
public:
    using Vec8 = Eigen::Matrix<double, 8, 1>;
    using Mat8 = Eigen::Matrix<double, 8, 8>;
    using Mat28 = Eigen::Matrix<double, 2, 8>;
    using Mat86 = Eigen::Matrix<double, 8, 6>;
    using Mat6 = Eigen::Matrix<double, 6, 6>;

    explicit GNSSIMUEKF(const EKFConfig& cfg = EKFConfig{});

    void initialize(
        double t0,
        const Eigen::Vector2d& p0,
        const Eigen::Vector2d& v0,
        double yaw0,
        double bax0 = 0.0,
        double bay0 = 0.0,
        double bgz0 = 0.0);

    static Vec8 state_transition(const Vec8& x, const Eigen::Vector3d& u, double dt);
    static Mat8 jacobian_F(const Vec8& x, const Eigen::Vector3d& u, double dt);
    Mat86 noise_mapping_G(const Vec8& x, double dt) const;
    Mat8 process_noise_Q(const Vec8& x, double dt) const;

    void predict(const Eigen::Vector3d& u, double dt, bool record_history = true);
    UpdateInfo update(const Eigen::Vector2d& z);
    UpdateInfo update_with_delay_compensation(const Eigen::Vector2d& z, double sample_time);

    const Vec8& state() const { return x_; }
    const Mat8& cov() const { return P_; }

private:
    double ensure_psd(Mat8& P) const;
    void predict_pair(Vec8& x, Mat8& P, const Eigen::Vector3d& u, double dt) const;
    UpdateInfo update_pair(Vec8& x, Mat8& P, const Eigen::Vector2d& z);

    EKFConfig cfg_;
    Vec8 x_;
    Mat8 P_;
    Mat28 H_;
    Eigen::Matrix2d R_;
    std::deque<HistoryEntry> history_;
    double current_time_ = 0.0;
    int consecutive_rejects_ = 0;
};

}  // namespace lcl
