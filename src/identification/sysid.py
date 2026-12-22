"""定位系统动态特性辨识模块 (E05)。

实现四种单输入单输出 (SISO) 辨识模型：
1. 纯延迟模型 (Pure Delay)
2. 一阶惯性加纯延迟模型 (FOPDT: G(s) = K / (tau_p*s + 1) * exp(-L*s))
3. 离散 ARX 模型 (最小二乘 + 阶次选择 + 一步预测与自由滚动预测)
4. 离散 FIR 模型 (最小二乘)

包含：
- 基于互相关的等效动态滞后估计
- 残差自相关与输入-残差互相关检验
- FIT% / RMSE / R^2 / BIC 评价指标
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def fit_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NRMSE Fit percentage: 100 * (1 - ||y - y_hat|| / ||y - mean(y)||)."""
    denom = np.linalg.norm(y_true - np.mean(y_true))
    if denom < 1e-12:
        return 0.0
    return float(100.0 * (1.0 - np.linalg.norm(y_true - y_pred) / denom))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def estimate_delay_xcorr(
    u: np.ndarray,
    y: np.ndarray,
    dt: float,
    max_lag_s: float = 0.5,
) -> tuple[float, int, np.ndarray, np.ndarray]:
    """基于去均值归一化互相关估计 y 相对 u 的等效动态滞后（秒）。

    返回：(lag_s, lag_samples, lags_s_array, xcorr_values)
    """
    u0 = u - np.mean(u)
    y0 = y - np.mean(y)
    max_lag = int(round(max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1)
    corr = np.zeros(len(lags), dtype=float)
    nu = np.linalg.norm(u0)
    ny = np.linalg.norm(y0)
    denom = nu * ny if (nu > 1e-12 and ny > 1e-12) else 1.0

    for i, lag in enumerate(lags):
        if lag >= 0:
            # y[k] 与 u[k - lag] 对齐
            us = u0[: len(u0) - lag] if lag > 0 else u0
            ys = y0[lag:] if lag > 0 else y0
        else:
            k = -lag
            us = u0[k:]
            ys = y0[: len(y0) - k]
        corr[i] = float(np.dot(us, ys) / denom)

    # 仅在非负物理延迟区间内取峰值（因果滞后）
    nonneg = lags >= 0
    best_rel = int(np.argmax(corr[nonneg]))
    best_lag_samples = int(lags[nonneg][best_rel])
    best_lag_s = best_lag_samples * dt
    return best_lag_s, best_lag_samples, lags * dt, corr


def simulate_pure_delay(u: np.ndarray, delay_samples: int, gain: float = 1.0) -> np.ndarray:
    """离散纯延迟对象仿真。"""
    y = np.zeros_like(u, dtype=float)
    if delay_samples <= 0:
        return gain * u.copy()
    y[:delay_samples] = gain * u[0]
    y[delay_samples:] = gain * u[:-delay_samples]
    return y


def fit_pure_delay(u: np.ndarray, y: np.ndarray, dt: float, max_delay_s: float = 0.5) -> dict:
    """通过网格搜索最小 MSE 辨识纯延迟模型参数 (gain, delay_s)。"""
    max_lag = int(round(max_delay_s / dt))
    best = {"mse": np.inf, "delay_samples": 0, "gain": 1.0}
    for d in range(max_lag + 1):
        u_del = simulate_pure_delay(u, d, gain=1.0)
        denom = float(np.dot(u_del, u_del))
        gain = float(np.dot(u_del, y) / denom) if denom > 1e-12 else 1.0
        err = y - gain * u_del
        mse_val = float(np.mean(err**2))
        if mse_val < best["mse"]:
            best = {"mse": mse_val, "delay_samples": d, "gain": gain}
    y_hat = simulate_pure_delay(u, best["delay_samples"], best["gain"])
    return {
        "model": "pure_delay",
        "delay_samples": int(best["delay_samples"]),
        "delay_s": float(best["delay_samples"] * dt),
        "gain": float(best["gain"]),
        "rmse": rmse(y, y_hat),
        "fit_pct": fit_percent(y, y_hat),
        "r2": r2_score(y, y_hat),
        "y_hat": y_hat,
    }


def simulate_fopdt(u: np.ndarray, dt: float, K: float, tau_p: float, delay_s: float) -> np.ndarray:
    """离散一阶惯性加纯延迟 (FOPDT) 仿真（含分数延迟线性插值）。"""
    n = len(u)
    t = np.arange(n, dtype=float) * dt
    t_del = np.clip(t - max(delay_s, 0.0), t[0], t[-1])
    u_del = np.interp(t_del, t, u)
    y = np.zeros(n, dtype=float)
    y[0] = K * u_del[0]
    if tau_p <= 1e-6:
        return K * u_del
    alpha = float(np.exp(-dt / tau_p))
    for k in range(1, n):
        y[k] = alpha * y[k - 1] + (1.0 - alpha) * K * u_del[k - 1]
    return y


def fit_fopdt(u: np.ndarray, y: np.ndarray, dt: float, init_delay_s: float = 0.05) -> dict:
    """使用非线性最小二乘辨识 FOPDT 参数 (K, tau_p, delay_s)。"""
    def residuals(params: np.ndarray) -> np.ndarray:
        K, tau_p, delay_s = params
        return simulate_fopdt(u, dt, K, tau_p, delay_s) - y

    x0 = np.array([1.0, 0.05, max(init_delay_s, 0.0)], dtype=float)
    lb = np.array([0.2, 0.001, 0.0], dtype=float)
    ub = np.array([2.0, 2.0, 0.5], dtype=float)
    res = least_squares(residuals, x0=x0, bounds=(lb, ub), max_nfev=250)
    K, tau_p, delay_s = [float(v) for v in res.x]
    y_hat = simulate_fopdt(u, dt, K, tau_p, delay_s)
    return {
        "model": "fopdt",
        "K": K,
        "tau_p_s": tau_p,
        "delay_s": delay_s,
        "equiv_lag_s": delay_s + tau_p,
        "rmse": rmse(y, y_hat),
        "fit_pct": fit_percent(y, y_hat),
        "r2": r2_score(y, y_hat),
        "y_hat": y_hat,
    }


def _build_arx_regressor(u: np.ndarray, y: np.ndarray, na: int, nb: int, nk: int) -> tuple[np.ndarray, np.ndarray, int]:
    start = max(na, nk + nb - 1)
    n_rows = len(y) - start
    phi = np.zeros((n_rows, na + nb), dtype=float)
    for r in range(n_rows):
        k = start + r
        for i in range(na):
            phi[r, i] = -y[k - 1 - i]
        for j in range(nb):
            phi[r, na + j] = u[k - nk - j]
    target = y[start:]
    return phi, target, start


def fit_arx(u: np.ndarray, y: np.ndarray, na: int, nb: int, nk: int) -> dict:
    """最小二乘辨识离散 ARX(na, nb, nk) 模型。"""
    phi, target, start = _build_arx_regressor(u, y, na, nb, nk)
    theta, _, _, _ = np.linalg.lstsq(phi, target, rcond=None)
    y_pred_1step = np.full_like(y, np.nan, dtype=float)
    y_pred_1step[:start] = y[:start]
    y_pred_1step[start:] = phi @ theta

    a = theta[:na]
    b = theta[na:]
    y_sim = simulate_arx_freerun(u, y[:start], a, b, nk)

    res = y[start:] - y_pred_1step[start:]
    n = len(res)
    p = na + nb
    mse_val = float(np.mean(res**2))
    bic = float(n * np.log(max(mse_val, 1e-18)) + p * np.log(max(n, 2)))

    return {
        "model": "arx",
        "na": int(na),
        "nb": int(nb),
        "nk": int(nk),
        "a": a.tolist(),
        "b": b.tolist(),
        "start": int(start),
        "bic": bic,
        "rmse_1step": rmse(y[start:], y_pred_1step[start:]),
        "fit_1step_pct": fit_percent(y[start:], y_pred_1step[start:]),
        "rmse_freerun": rmse(y[start:], y_sim[start:]),
        "fit_freerun_pct": fit_percent(y[start:], y_sim[start:]),
        "y_hat_1step": y_pred_1step,
        "y_hat_freerun": y_sim,
    }


def simulate_arx_freerun(u: np.ndarray, y_init: np.ndarray, a: np.ndarray, b: np.ndarray, nk: int) -> np.ndarray:
    """ARX 自由滚动（开环多步）仿真。"""
    na = len(a)
    nb = len(b)
    start = max(na, nk + nb - 1)
    y_sim = np.zeros(len(u), dtype=float)
    y_sim[:start] = y_init[:start]
    for k in range(start, len(u)):
        val = 0.0
        for i in range(na):
            val -= a[i] * y_sim[k - 1 - i]
        for j in range(nb):
            val += b[j] * u[k - nk - j]
        y_sim[k] = val
    return y_sim


def fit_fir(u: np.ndarray, y: np.ndarray, nb: int, nk: int = 0) -> dict:
    """最小二乘辨识离散 FIR(nb, nk) 模型（即 ARX 的 na=0 特例）。"""
    res = fit_arx(u, y, na=0, nb=nb, nk=nk)
    res["model"] = "fir"
    return res


def residual_diagnostics(u: np.ndarray, residuals: np.ndarray, max_lag: int = 20) -> dict:
    """计算残差自相关与输入-残差互相关（95%白噪声置信界 ±1.96/sqrt(N)）。"""
    r = residuals - np.mean(residuals)
    u0 = u - np.mean(u)
    n = len(r)
    bound = float(1.96 / np.sqrt(max(n, 1)))

    r_var = float(np.dot(r, r))
    u_norm = float(np.linalg.norm(u0))
    r_norm = float(np.linalg.norm(r))

    acf = np.zeros(max_lag, dtype=float)
    ccf = np.zeros(max_lag, dtype=float)
    for lag in range(1, max_lag + 1):
        acf[lag - 1] = float(np.dot(r[lag:], r[:-lag]) / r_var) if r_var > 1e-12 else 0.0
        denom = u_norm * r_norm
        ccf[lag - 1] = float(np.dot(r[lag:], u0[:-lag]) / denom) if denom > 1e-12 else 0.0

    return {
        "lags": np.arange(1, max_lag + 1),
        "acf": acf,
        "ccf": ccf,
        "bound_95": bound,
        "acf_within_95_ratio": float(np.mean(np.abs(acf) <= bound)),
        "ccf_within_95_ratio": float(np.mean(np.abs(ccf) <= bound)),
    }
