"""E05: 定位系统动态特性与延迟辨识实验。

数据严格隔离：
- 训练集：多正弦运动 (multisine)
- 验证集：扫频运动 (chirp)
- 独立测试集：变速随机运动 (random_vel) 与 往复运动 (reciprocating)
- 附加激励分析：平滑阶跃 (smooth_step)

步骤：
1. 纯延迟对象自检（0 / 50 / 100 / 200 ms）验证延迟辨识算法正确性
2. 在融合定位仿真链路（GNSS Only / CV-KF / EKF-ignore / EKF-compensate）上注入 0/50/100/200 ms 延迟
3. 对比纯延迟、FOPDT、ARX、FIR 四种模型（一步预测 vs 自由滚动预测、阶次选择 BIC）
4. 残差自相关与输入-残差互相关检验
5. 明确拆分四类延迟：传感器测量延迟、通信传输延迟、滤波等效动态滞后、算法计算耗时
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.simulation.trajectories import TrajectoryData
from src.sensors.gnss import generate_gnss_stream
from src.sensors.imu import generate_imu_stream
from src.estimation.runners import run_method
from src.identification.sysid import (
    estimate_delay_xcorr,
    simulate_pure_delay,
    fit_pure_delay,
    fit_fopdt,
    fit_arx,
    fit_fir,
    simulate_arx_freerun,
    residual_diagnostics,
    fit_percent,
    rmse,
)
from src.utils import PROJECT_ROOT, load_yaml, ensure_dir, setup_matplotlib_style


def build_1d_excitation_traj(name: str, duration_s: float = 40.0, rate_hz: float = 100.0) -> TrajectoryData:
    """构建局部直线方向 (x 轴) 的 SISO 激励轨迹，y=0, yaw=0。"""
    n = int(round(duration_s * rate_hz))
    dt = 1.0 / rate_hz
    t = np.arange(n, dtype=float) * dt

    if name == "smooth_step":
        # 平滑阶跃型速度变化：0 -> 2.0 -> 0.5 -> 2.5 m/s
        v = (
            1.0 * (1.0 + np.tanh((t - 5.0) / 0.4))
            - 0.75 * (1.0 + np.tanh((t - 15.0) / 0.4))
            + 1.0 * (1.0 + np.tanh((t - 25.0) / 0.4))
        )
    elif name == "multisine":
        # 多正弦运动（训练集）
        freqs = [0.06, 0.14, 0.27, 0.43, 0.68, 0.95, 1.25]
        amps = [0.9, 0.7, 0.55, 0.4, 0.3, 0.2, 0.15]
        phases = [0.0, 1.1, 2.3, 0.7, 1.9, 2.8, 0.4]
        v = 1.5 + sum(a * np.sin(2.0 * np.pi * f * t + p) for f, a, p in zip(freqs, amps, phases))
    elif name == "chirp":
        # 线性扫频运动（验证集）：0.05 Hz -> 1.8 Hz
        f0, f1 = 0.05, 1.8
        k = (f1 - f0) / duration_s
        phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t**2)
        v = 1.5 + 1.1 * np.sin(phase)
    elif name == "random_vel":
        # 随机平滑速度变化（独立测试集 1）
        rng = np.random.default_rng(2025)
        raw = rng.normal(0.0, 1.0, size=n)
        # 一阶低通滤波得到有界平滑随机速度激励
        v = np.zeros(n)
        alpha = dt / 0.6
        for i in range(1, n):
            v[i] = (1.0 - alpha) * v[i - 1] + alpha * raw[i]
        v = 1.5 + 1.2 * (v / max(np.std(v), 1e-6)) * 0.6
    elif name == "reciprocating":
        # 不同速度的往复运动（独立测试集 2）
        v = 1.2 * np.sin(2.0 * np.pi * 0.12 * t) + 0.8 * np.sin(2.0 * np.pi * 0.31 * t + 0.5)
    else:
        raise ValueError(f"未知激励轨迹: {name}")

    a = np.gradient(v, dt)
    x = np.cumsum(v) * dt
    zeros = np.zeros(n, dtype=float)
    return TrajectoryData(
        name=name, t=t, px=x, py=zeros, vx=v, vy=zeros,
        ax_world=a, ay_world=zeros, yaw=zeros, wz=zeros,
        ax_body=a, ay_body=zeros,
    )


def _velocity_from_position(px: np.ndarray, dt: float) -> np.ndarray:
    """对位置序列差分并轻微平滑，便于在平稳速度域辨识动态滞后。"""
    return np.gradient(px, dt)


def run_e05() -> dict:
    setup_matplotlib_style()
    sen_cfg = load_yaml("configs/sensor.yaml")
    kf_cfg = load_yaml("configs/kalman.yaml")["cv_kf"]
    ekf_cfg = load_yaml("configs/kalman.yaml")["ekf"]

    out_dir = ensure_dir(PROJECT_ROOT / "out" / "E05")
    rep_dir = ensure_dir(PROJECT_ROOT / "reports" / "figures" / "E05")

    rate_hz = 100.0
    dt = 1.0 / rate_hz
    duration = 40.0

    # 1. 纯延迟对象自检（验证辨识程序正确性）
    t_test = build_1d_excitation_traj("multisine", duration_s=duration, rate_hz=rate_hz)
    selfcheck_rows = []
    for d_ms in [0, 50, 100, 200]:
        d_samp = int(round((d_ms / 1000.0) / dt))
        y_syn = simulate_pure_delay(t_test.vx, d_samp, gain=1.0)
        lag_xc, _, _, _ = estimate_delay_xcorr(t_test.vx, y_syn, dt, max_lag_s=0.4)
        pd_res = fit_pure_delay(t_test.vx, y_syn, dt, max_delay_s=0.4)
        fopdt_res = fit_fopdt(t_test.vx, y_syn, dt, init_delay_s=lag_xc)
        selfcheck_rows.append({
            "injected_delay_ms": d_ms,
            "xcorr_delay_ms": round(lag_xc * 1000.0, 2),
            "pure_delay_est_ms": round(pd_res["delay_s"] * 1000.0, 2),
            "fopdt_delay_ms": round(fopdt_res["delay_s"] * 1000.0, 2),
            "fopdt_tau_p_ms": round(fopdt_res["tau_p_s"] * 1000.0, 2),
            "fopdt_fit_pct": round(fopdt_res["fit_pct"], 2),
        })
    df_self = pd.DataFrame(selfcheck_rows)
    df_self.to_csv(out_dir / "e05_pure_delay_selfcheck.csv", index=False, encoding="utf-8-sig")

    # 2. 生成训练 / 验证 / 独立测试 / 阶跃 轨迹
    traj_train = build_1d_excitation_traj("multisine", duration_s=duration, rate_hz=rate_hz)
    traj_val = build_1d_excitation_traj("chirp", duration_s=duration, rate_hz=rate_hz)
    traj_test1 = build_1d_excitation_traj("random_vel", duration_s=duration, rate_hz=rate_hz)
    traj_test2 = build_1d_excitation_traj("reciprocating", duration_s=duration, rate_hz=rate_hz)
    traj_step = build_1d_excitation_traj("smooth_step", duration_s=duration, rate_hz=rate_hz)

    def run_chain(traj: TrajectoryData, method_tag: str, delay_ms: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
        imu = generate_imu_stream(
            traj, seed=seed + 1000,
            accel_noise_std=sen_cfg["imu"]["accel_noise_std_mps2"],
            gyro_noise_std=sen_cfg["imu"]["gyro_noise_std_radps"],
            accel_bias=tuple(sen_cfg["imu"]["accel_bias_mps2"]),
            gyro_bias=sen_cfg["imu"]["gyro_bias_radps"],
            enable_bias_rw=True,
        )
        gnss = generate_gnss_stream(
            traj, seed=seed, gnss_rate_hz=sen_cfg["gnss"]["rate_hz"],
            pos_noise_std_m=sen_cfg["gnss"]["pos_noise_std_m"],
            delay_s=delay_ms / 1000.0,
        )
        if method_tag == "gnss_only":
            res = run_method("gnss_only", traj, imu, gnss, kf_cfg, ekf_cfg)
        elif method_tag == "cv_kf":
            res = run_method("cv_kf", traj, imu, gnss, kf_cfg, ekf_cfg)
        elif method_tag == "cv_kf_smooth":
            kf_smooth = dict(kf_cfg)
            kf_smooth["accel_process_std_mps2"] = 0.15  # 强滤波（小Q）观察等效滞后增加
            res = run_method("cv_kf", traj, imu, gnss, kf_smooth, ekf_cfg)
        elif method_tag == "ekf_ignore":
            res = run_method("ekf", traj, imu, gnss, kf_cfg, ekf_cfg, delay_mode="ignore")
        elif method_tag == "ekf_compensate":
            res = run_method("ekf", traj, imu, gnss, kf_cfg, ekf_cfg, delay_mode="compensate")
        else:
            raise ValueError(method_tag)
        # 返回位置域、速度域与单步平均计算耗时(ms)
        return res["px"], (res["vx"] if np.any(np.isfinite(res["vx"])) else _velocity_from_position(res["px"], dt)), float(np.mean(res["step_times_ms"]))

    # 3. 不同定位链路与不同注入延迟 (0 / 50 / 100 / 200 ms) 的等效动态滞后辨识
    delay_rows = []
    chains = ["gnss_only", "cv_kf", "cv_kf_smooth", "ekf_ignore", "ekf_compensate"]
    for chain in chains:
        for d_ms in [0, 50, 100, 200]:
            px_est, v_est, step_ms = run_chain(traj_train, chain, d_ms, seed=0)
            # 避开启动瞬态 [3, 39) s
            sl = slice(300, 3900)
            u_v = traj_train.vx[sl]
            y_v = v_est[sl]
            lag_xc_s, _, _, _ = estimate_delay_xcorr(u_v, y_v, dt, max_lag_s=0.5)
            fopdt = fit_fopdt(u_v, y_v, dt, init_delay_s=lag_xc_s)
            delay_rows.append({
                "chain": chain,
                "injected_comm_delay_ms": d_ms,
                "compute_time_ms": round(step_ms, 5),
                "xcorr_equiv_lag_ms": round(lag_xc_s * 1000.0, 1),
                "fopdt_deadtime_ms": round(fopdt["delay_s"] * 1000.0, 1),
                "fopdt_tau_p_ms": round(fopdt["tau_p_s"] * 1000.0, 1),
                "fopdt_total_lag_ms": round(fopdt["equiv_lag_s"] * 1000.0, 1),
                "fopdt_fit_pct": round(fopdt["fit_pct"], 2),
                "pos_rmse_m": round(rmse(traj_train.px[sl], px_est[sl]), 4),
            })
    df_delay = pd.DataFrame(delay_rows)
    df_delay.to_csv(out_dir / "e05_delay_identification.csv", index=False, encoding="utf-8-sig")

    # 4. 在典型链路 (cv_kf_smooth, 100ms延迟) 上完成四类模型对比、ARX阶次选择、残差诊断与泛化测试
    sl = slice(300, 3900)
    _, y_tr, _ = run_chain(traj_train, "cv_kf", 100, seed=0)
    _, y_va, _ = run_chain(traj_val, "cv_kf", 100, seed=1)
    _, y_te1, _ = run_chain(traj_test1, "cv_kf", 100, seed=2)
    _, y_te2, _ = run_chain(traj_test2, "cv_kf", 100, seed=3)
    _, y_step, _ = run_chain(traj_step, "cv_kf", 100, seed=4)

    u_tr, y_tr = traj_train.vx[sl], y_tr[sl]
    u_va, y_va = traj_val.vx[sl], y_va[sl]
    u_te1, y_te1 = traj_test1.vx[sl], y_te1[sl]
    u_te2, y_te2 = traj_test2.vx[sl], y_te2[sl]
    u_st, y_st = traj_step.vx[sl], y_step[sl]

    # ARX 阶次选择（BIC + 验证集自由滚动 RMSE）
    order_rows = []
    best_arx = None
    for na in [1, 2, 3]:
        for nb in [1, 2, 3, 4]:
            for nk in [0, 5, 10, 15]:
                m = fit_arx(u_tr, y_tr, na=na, nb=nb, nk=nk)
                y_va_fr = simulate_arx_freerun(u_va, y_va[: m["start"]], np.array(m["a"]), np.array(m["b"]), nk)
                va_rmse_fr = rmse(y_va[m["start"] :], y_va_fr[m["start"] :])
                order_rows.append({
                    "na": na, "nb": nb, "nk": nk,
                    "bic": m["bic"],
                    "train_rmse_1step": m["rmse_1step"],
                    "train_rmse_freerun": m["rmse_freerun"],
                    "val_rmse_freerun": va_rmse_fr,
                })
                if best_arx is None or va_rmse_fr < best_arx["val_rmse_freerun"]:
                    best_arx = {**m, "val_rmse_freerun": va_rmse_fr}
    df_orders = pd.DataFrame(order_rows).sort_values("val_rmse_freerun")
    df_orders.to_csv(out_dir / "e05_arx_order_selection.csv", index=False, encoding="utf-8-sig")

    # 四种模型对比与跨工况泛化
    m_pd = fit_pure_delay(u_tr, y_tr, dt, max_delay_s=0.4)
    m_fopdt = fit_fopdt(u_tr, y_tr, dt, init_delay_s=0.1)
    m_fir = fit_fir(u_tr, y_tr, nb=25, nk=0)

    def eval_model_on_set(model_name: str, u: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        if model_name == "pure_delay":
            yh = simulate_pure_delay(u, m_pd["delay_samples"], m_pd["gain"])
            return rmse(y, yh), fit_percent(y, yh)
        if model_name == "fopdt":
            from src.identification.sysid import simulate_fopdt
            yh = simulate_fopdt(u, dt, m_fopdt["K"], m_fopdt["tau_p_s"], m_fopdt["delay_s"])
            return rmse(y, yh), fit_percent(y, yh)
        if model_name == "arx_freerun":
            st = best_arx["start"]
            yh = simulate_arx_freerun(u, y[:st], np.array(best_arx["a"]), np.array(best_arx["b"]), best_arx["nk"])
            return rmse(y[st:], yh[st:]), fit_percent(y[st:], yh[st:])
        if model_name == "fir_freerun":
            st = m_fir["start"]
            yh = simulate_arx_freerun(u, y[:st], np.array([]), np.array(m_fir["b"]), m_fir["nk"])
            return rmse(y[st:], yh[st:]), fit_percent(y[st:], yh[st:])
        raise ValueError(model_name)

    gen_rows = []
    for mname in ["pure_delay", "fopdt", "arx_freerun", "fir_freerun"]:
        for ds_name, uu, yy in [
            ("train_multisine", u_tr, y_tr),
            ("val_chirp", u_va, y_va),
            ("test_random_vel", u_te1, y_te1),
            ("test_reciprocating", u_te2, y_te2),
            ("test_smooth_step", u_st, y_st),
        ]:
            r_val, f_val = eval_model_on_set(mname, uu, yy)
            gen_rows.append({"model": mname, "dataset": ds_name, "rmse_mps": round(r_val, 4), "fit_pct": round(f_val, 2)})
    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(out_dir / "e05_model_generalization.csv", index=False, encoding="utf-8-sig")

    # 残差自相关与输入-残差互相关（基于最优 ARX 一步预测残差）
    st = best_arx["start"]
    res_1step = y_tr[st:] - best_arx["y_hat_1step"][st:]
    diag = residual_diagnostics(u_tr[st:], res_1step, max_lag=20)

    # 绘图 1: 注入延迟 vs 辨识等效滞后
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for ch, lbl, marker in [
        ("gnss_only", "GNSS Only (ZOH)", "o"),
        ("cv_kf", "CV-KF (标称Q)", "s"),
        ("cv_kf_smooth", "CV-KF (强滤波小Q)", "^"),
        ("ekf_ignore", "EKF (忽略延迟)", "D"),
        ("ekf_compensate", "EKF (回滚重放补偿)", "*"),
    ]:
        sub = df_delay[df_delay["chain"] == ch]
        ax.plot(sub["injected_comm_delay_ms"], sub["xcorr_equiv_lag_ms"], f"{marker}-", lw=1.5, label=lbl)
    ax.plot([0, 200], [0, 200], "k--", lw=1.0, alpha=0.6, label="y=x (无额外滞后参考)")
    ax.set_xlabel("注入通信延迟 [ms]")
    ax.set_ylabel("辨识等效动态滞后 [ms]")
    ax.set_title("E05 不同定位链路的注入延迟与等效动态滞后对比")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(rep_dir / "e05_delay_vs_equiv_lag.png")
    plt.close(fig)

    # 绘图 2: 验证集 (扫频 chirp) 自由滚动预测对比
    t_va = traj_val.t[sl]
    y_va_arx = simulate_arx_freerun(u_va, y_va[:st], np.array(best_arx["a"]), np.array(best_arx["b"]), best_arx["nk"])
    from src.identification.sysid import simulate_fopdt
    y_va_fopdt = simulate_fopdt(u_va, dt, m_fopdt["K"], m_fopdt["tau_p_s"], m_fopdt["delay_s"])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(t_va, u_va, "k:", lw=1.0, alpha=0.7, label="参考速度输入")
    ax.plot(t_va, y_va, "gray", lw=1.2, alpha=0.8, label="CV-KF 实际估计输出")
    ax.plot(t_va, y_va_fopdt, lw=1.3, label="FOPDT 模型预测")
    ax.plot(t_va, y_va_arx, "--", lw=1.2, label=f"ARX({best_arx['na']},{best_arx['nb']},{best_arx['nk']}) 自由滚动")
    ax.set_xlim(10, 22)
    ax.set_xlabel("时间 t [s]")
    ax.set_ylabel("速度 [m/s]")
    ax.set_title("E05 扫频验证集上的动态模型预测对比（局部放大）")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(rep_dir / "e05_chirp_validation.png")
    plt.close(fig)

    # 绘图 3: 残差自相关与输入-残差互相关
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    axes[0].stem(diag["lags"], diag["acf"])
    axes[0].axhline(diag["bound_95"], color="crimson", ls="--", lw=1.0)
    axes[0].axhline(-diag["bound_95"], color="crimson", ls="--", lw=1.0)
    axes[0].set_title(f"残差自相关 (95%内占比={diag['acf_within_95_ratio']*100:.1f}%)")
    axes[0].set_xlabel("滞后阶数 Lag")
    axes[1].stem(diag["lags"], diag["ccf"])
    axes[1].axhline(diag["bound_95"], color="crimson", ls="--", lw=1.0)
    axes[1].axhline(-diag["bound_95"], color="crimson", ls="--", lw=1.0)
    axes[1].set_title(f"输入-残差互相关 (95%内占比={diag['ccf_within_95_ratio']*100:.1f}%)")
    axes[1].set_xlabel("滞后阶数 Lag")
    fig.tight_layout()
    fig.savefig(rep_dir / "e05_residual_diagnostics.png")
    plt.close(fig)

    result = {
        "stage": "E05",
        "pure_delay_selfcheck": selfcheck_rows,
        "best_arx_order": {"na": best_arx["na"], "nb": best_arx["nb"], "nk": best_arx["nk"], "fit_1step_pct": best_arx["fit_1step_pct"], "fit_freerun_pct": best_arx["fit_freerun_pct"], "val_rmse_freerun": best_arx["val_rmse_freerun"]},
        "fopdt_fit": {k: v for k, v in m_fopdt.items() if k != "y_hat"},
        "residual_diagnostics": {"acf_within_95_ratio": diag["acf_within_95_ratio"], "ccf_within_95_ratio": diag["ccf_within_95_ratio"]},
        "generalization_summary": gen_rows,
    }
    with open(out_dir / "e05_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=== E05 纯延迟自检 ===")
    print(df_self.to_string(index=False))
    print("=== E05 链路延迟辨识结果 ===")
    print(df_delay.to_string(index=False))
    print(f"=== 最优 ARX 阶次: ({best_arx['na']}, {best_arx['nb']}, {best_arx['nk']}), 1步FIT={best_arx['fit_1step_pct']:.2f}%, 自由滚动FIT={best_arx['fit_freerun_pct']:.2f}% ===")
    return result


if __name__ == "__main__":
    run_e05()
