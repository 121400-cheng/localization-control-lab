#include "ekf.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <vector>

namespace lcl {

GNSSIMUEKF::GNSSIMUEKF(const EKFConfig& cfg) : cfg_(cfg) {
    x_.setZero();
    P_.setZero();
    P_.diagonal() << cfg_.init_pos_std * cfg_.init_pos_std,
                     cfg_.init_pos_std * cfg_.init_pos_std,
                     cfg_.init_vel_std * cfg_.init_vel_std,
                     cfg_.init_vel_std * cfg_.init_vel_std,
                     cfg_.init_yaw_std * cfg_.init_yaw_std,
                     cfg_.init_bax_std * cfg_.init_bax_std,
                     cfg_.init_bay_std * cfg_.init_bay_std,
                     cfg_.init_bgz_std * cfg_.init_bgz_std;

    H_.setZero();
    H_(0, 0) = 1.0;
    H_(1, 1) = 1.0;
    R_.setZero();
    R_(0, 0) = cfg_.gnss_pos_std * cfg_.gnss_pos_std;
    R_(1, 1) = cfg_.gnss_pos_std * cfg_.gnss_pos_std;
}

void GNSSIMUEKF::initialize(
    double t0,
    const Eigen::Vector2d& p0,
    const Eigen::Vector2d& v0,
    double yaw0,
    double bax0,
    double bay0,
    double bgz0) {
    x_ << p0.x(), p0.y(), v0.x(), v0.y(), wrap_angle(yaw0), bax0, bay0, bgz0;
    current_time_ = t0;
    consecutive_rejects_ = 0;
    history_.clear();
    history_.push_back(HistoryEntry{current_time_, x_, P_, Eigen::Vector3d::Zero(), 0.0, false});
}

GNSSIMUEKF::Vec8 GNSSIMUEKF::state_transition(const Vec8& x, const Eigen::Vector3d& u, double dt) {
    const double yaw = x(4);
    const double ax_u = u(0) - x(5);
    const double ay_u = u(1) - x(6);
    const double wz_u = u(2) - x(7);
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double ax_w = c * ax_u - s * ay_u;
    const double ay_w = s * ax_u + c * ay_u;
    const double dt2 = 0.5 * dt * dt;

    Vec8 x_next;
    x_next(0) = x(0) + x(2) * dt + dt2 * ax_w;
    x_next(1) = x(1) + x(3) * dt + dt2 * ay_w;
    x_next(2) = x(2) + dt * ax_w;
    x_next(3) = x(3) + dt * ay_w;
    x_next(4) = wrap_angle(yaw + wz_u * dt);
    x_next(5) = x(5);
    x_next(6) = x(6);
    x_next(7) = x(7);
    return x_next;
}

GNSSIMUEKF::Mat8 GNSSIMUEKF::jacobian_F(const Vec8& x, const Eigen::Vector3d& u, double dt) {
    const double yaw = x(4);
    const double ax_u = u(0) - x(5);
    const double ay_u = u(1) - x(6);
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double ax_w = c * ax_u - s * ay_u;
    const double ay_w = s * ax_u + c * ay_u;
    const double dt2 = 0.5 * dt * dt;

    Mat8 F = Mat8::Identity();
    F(0, 2) = dt;
    F(1, 3) = dt;
    F(0, 4) = -dt2 * ay_w;
    F(1, 4) = dt2 * ax_w;
    F(0, 5) = -dt2 * c;
    F(0, 6) = dt2 * s;
    F(1, 5) = -dt2 * s;
    F(1, 6) = -dt2 * c;
    F(2, 4) = -dt * ay_w;
    F(3, 4) = dt * ax_w;
    F(2, 5) = -dt * c;
    F(2, 6) = dt * s;
    F(3, 5) = -dt * s;
    F(3, 6) = -dt * c;
    F(4, 7) = -dt;
    return F;
}

GNSSIMUEKF::Mat86 GNSSIMUEKF::noise_mapping_G(const Vec8& x, double dt) const {
    const double c = std::cos(x(4));
    const double s = std::sin(x(4));
    const double dt2 = 0.5 * dt * dt;
    Mat86 G = Mat86::Zero();
    G(0, 0) = dt2 * c;
    G(0, 1) = -dt2 * s;
    G(1, 0) = dt2 * s;
    G(1, 1) = dt2 * c;
    G(2, 0) = dt * c;
    G(2, 1) = -dt * s;
    G(3, 0) = dt * s;
    G(3, 1) = dt * c;
    G(4, 2) = dt;
    G(5, 3) = 1.0;
    G(6, 4) = 1.0;
    G(7, 5) = 1.0;
    return G;
}

GNSSIMUEKF::Mat8 GNSSIMUEKF::process_noise_Q(const Vec8& x, double dt) const {
    const Mat86 G = noise_mapping_G(x, dt);
    Mat6 Qw = Mat6::Zero();
    Qw(0, 0) = cfg_.accel_noise_std * cfg_.accel_noise_std;
    Qw(1, 1) = cfg_.accel_noise_std * cfg_.accel_noise_std;
    Qw(2, 2) = cfg_.gyro_noise_std * cfg_.gyro_noise_std;
    Qw(3, 3) = cfg_.accel_bias_rw_std * cfg_.accel_bias_rw_std * dt;
    Qw(4, 4) = cfg_.accel_bias_rw_std * cfg_.accel_bias_rw_std * dt;
    Qw(5, 5) = cfg_.gyro_bias_rw_std * cfg_.gyro_bias_rw_std * dt;
    Mat8 Q = G * Qw * G.transpose();
    return 0.5 * (Q + Q.transpose());
}

double GNSSIMUEKF::ensure_psd(Mat8& P) const {
    P = 0.5 * (P + P.transpose());
    Eigen::SelfAdjointEigenSolver<Mat8> es(P);
    Eigen::Matrix<double, 8, 1> evals = es.eigenvalues();
    double min_eig = evals.minCoeff();
    if (min_eig < cfg_.min_eig_eps) {
        for (int i = 0; i < 8; ++i) {
            if (evals(i) < cfg_.min_eig_eps) evals(i) = cfg_.min_eig_eps;
        }
        P = es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
        P = 0.5 * (P + P.transpose());
    }
    return min_eig;
}

void GNSSIMUEKF::predict_pair(Vec8& x, Mat8& P, const Eigen::Vector3d& u, double dt) const {
    const Mat8 F = jacobian_F(x, u, dt);
    const Mat8 Q = process_noise_Q(x, dt);
    x = state_transition(x, u, dt);
    P = F * P * F.transpose() + Q;
    ensure_psd(P);
}

void GNSSIMUEKF::predict(const Eigen::Vector3d& u, double dt, bool record_history) {
    predict_pair(x_, P_, u, dt);
    current_time_ += dt;
    if (record_history) {
        history_.push_back(HistoryEntry{current_time_, x_, P_, u, dt, true});
        const double cutoff = current_time_ - cfg_.history_buffer_s;
        while (history_.size() > 2 && history_.front().t < cutoff) {
            history_.pop_front();
        }
    }
}

UpdateInfo GNSSIMUEKF::update_pair(Vec8& x, Mat8& P, const Eigen::Vector2d& z) {
    UpdateInfo info;
    info.innovation = z - H_ * x;
    const Eigen::Matrix2d S = H_ * P * H_.transpose() + R_;
    const Eigen::Matrix2d S_inv = S.inverse();
    info.nis = (info.innovation.transpose() * S_inv * info.innovation)(0, 0);

    if (cfg_.enable_gating && info.nis > cfg_.gate_chi2) {
        ++consecutive_rejects_;
        if (cfg_.max_consecutive_rejects > 0 && consecutive_rejects_ >= cfg_.max_consecutive_rejects) {
            // Anti-lockout soft reset: inflate position/velocity covariance & accept frame
            P.block<2, 2>(0, 0) *= cfg_.cov_inflate_factor;
            P(0, 0) = std::max(P(0, 0), R_(0, 0) * cfg_.cov_inflate_factor);
            P(1, 1) = std::max(P(1, 1), R_(1, 1) * cfg_.cov_inflate_factor);
            P.block<2, 2>(2, 2) *= 2.0;
            ensure_psd(P);
            x(0) = z(0);
            x(1) = z(1);
            consecutive_rejects_ = 0;
            info.accepted = true;
            info.lockout_reset = true;
            info.min_eig = ensure_psd(P);
            return info;
        }
        info.accepted = false;
        info.min_eig = ensure_psd(P);
        return info;
    }

    consecutive_rejects_ = 0;
    const Eigen::Matrix<double, 8, 2> K = P * H_.transpose() * S_inv;
    x += K * info.innovation;
    x(4) = wrap_angle(x(4));

    const Mat8 I8 = Mat8::Identity();
    if (cfg_.use_joseph_form) {
        const Mat8 IKH = I8 - K * H_;
        P = IKH * P * IKH.transpose() + K * R_ * K.transpose();
    } else {
        P = (I8 - K * H_) * P;
    }
    info.min_eig = ensure_psd(P);
    info.accepted = true;
    return info;
}

UpdateInfo GNSSIMUEKF::update(const Eigen::Vector2d& z) {
    UpdateInfo info = update_pair(x_, P_, z);
    if (!history_.empty()) {
        history_.back().x = x_;
        history_.back().P = P_;
    }
    return info;
}

UpdateInfo GNSSIMUEKF::update_with_delay_compensation(const Eigen::Vector2d& z, double sample_time) {
    if (history_.empty()) {
        return update(z);
    }
    std::vector<HistoryEntry> entries(history_.begin(), history_.end());
    size_t best_idx = 0;
    double best_dt = std::abs(entries[0].t - sample_time);
    for (size_t i = 1; i < entries.size(); ++i) {
        const double d = std::abs(entries[i].t - sample_time);
        if (d < best_dt) {
            best_dt = d;
            best_idx = i;
        }
    }
    if (best_idx == entries.size() - 1) {
        return update(z);
    }

    UpdateInfo info = update_pair(entries[best_idx].x, entries[best_idx].P, z);
    if (!info.accepted) {
        return info;
    }

    Vec8 x_cur = entries[best_idx].x;
    Mat8 P_cur = entries[best_idx].P;
    for (size_t i = best_idx + 1; i < entries.size(); ++i) {
        if (entries[i].has_u && entries[i].dt > 0.0) {
            predict_pair(x_cur, P_cur, entries[i].u, entries[i].dt);
            entries[i].x = x_cur;
            entries[i].P = P_cur;
        }
    }
    x_ = x_cur;
    P_ = P_cur;
    history_ = std::deque<HistoryEntry>(entries.begin(), entries.end());
    return info;
}

}  // namespace lcl
