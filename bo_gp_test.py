"""
===========================================================================
Bayesian Optimization with Gaussian Process (1D Test Version)
===========================================================================
입력 (X) : 단일 변수 1개 (기본: Ti)
목적 (Y) : 단일 타깃 1개 (기본: Thermal conductivity (exp), 최대화)

수행 내용
  1. 데이터 로드 및 전처리
  2. GP 서로게이트 모델 학습
  3. 단일 목표 최적화 (GP mean 최대화)
  4. BO 반복 시뮬레이션 (EI acquisition)
  5. 결과 시각화 및 CSV 저장
===========================================================================
"""

import argparse
import os
from datetime import datetime
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.optimize import differential_evolution
from scipy.stats import norm

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.family"] = "AppleGothic"
matplotlib.rcParams["axes.unicode_minus"] = False

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV_PATH = os.path.join(SCRIPT_DIR, "test.csv")
DEFAULT_X_COL = "Ti"
DEFAULT_Y_COL = "Thermal conductivity (exp)"


def ei_single(mu: float, sigma: float, y_best: float, xi: float = 0.01) -> float:
    sigma = max(sigma, 1e-9)
    z = (mu - y_best - xi) / sigma
    return max((mu - y_best - xi) * norm.cdf(z) + sigma * norm.pdf(z), 0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1D GP + BO 테스트 스크립트")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="입력 CSV 경로")
    parser.add_argument("--x-col", type=str, default=DEFAULT_X_COL, help="입력 컬럼명")
    parser.add_argument("--y-col", type=str, default=DEFAULT_Y_COL, help="출력 컬럼명")
    parser.add_argument("--iters", type=int, default=10, help="BO 반복 횟수")
    parser.add_argument("--xi", type=float, default=0.01, help="EI 탐색 파라미터")
    return parser.parse_args()


def resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(SCRIPT_DIR, path_str)


def build_bounds(x_values: np.ndarray) -> tuple[float, float]:
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    span = max(x_max - x_min, 1e-6)
    center = 0.5 * (x_min + x_max)
    half = span
    return center - half, center + half


def main() -> None:
    args = parse_args()
    csv_path = resolve_path(args.csv)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    if args.x_col not in df.columns or args.y_col not in df.columns:
        raise ValueError(
            f"필수 컬럼이 없습니다. x_col={args.x_col}, y_col={args.y_col}, "
            f"현재 컬럼={list(df.columns)}"
        )

    df_train = df[[args.x_col, args.y_col]].dropna().reset_index(drop=True)
    if len(df_train) < 5:
        raise ValueError(f"유효 데이터가 너무 적습니다: {len(df_train)} (최소 5개 필요)")

    X_raw = df_train[[args.x_col]].values
    y_raw = df_train[args.y_col].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_raw)

    bounds_1d = build_bounds(X_raw[:, 0])
    bounds = [bounds_1d]
    experiment_root = os.path.join(SCRIPT_DIR, "experiments")
    run_name = datetime.now().strftime("%y%m%d_%H%M%S")
    run_dir = os.path.join(experiment_root, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print("=" * 70)
    print("    1D GP + Bayesian Optimization 테스트")
    print("=" * 70)
    print(f"입력 CSV      : {csv_path}")
    print(f"사용 컬럼     : X={args.x_col}, Y={args.y_col}")
    print(f"학습 데이터   : {len(df_train)} 행")
    print(f"탐색 범위     : [{bounds_1d[0]:.6f}, {bounds_1d[1]:.6f}]")
    print(f"실험 폴더     : {run_dir}")

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 1.0))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        normalize_y=True,
        random_state=RANDOM_SEED,
    )
    gp.fit(X_sc, y_raw)

    y_fit = gp.predict(X_sc)
    r2 = r2_score(y_raw, y_fit)
    print(f"GP 적합도 R²  : {r2:.4f}")
    print(f"최적 커널     : {gp.kernel_}")

    def predict_at(x_scalar: float) -> tuple[float, float]:
        x_input = np.array([[x_scalar]], dtype=float)
        x_scaled = scaler.transform(x_input)
        mu, sigma = gp.predict(x_scaled, return_std=True)
        return float(mu[0]), float(sigma[0])

    def neg_gp_mean(x: np.ndarray) -> float:
        mu, _ = predict_at(float(x[0]))
        return -mu

    res_opt = differential_evolution(
        neg_gp_mean,
        bounds=bounds,
        seed=RANDOM_SEED,
        maxiter=300,
        tol=1e-8,
        mutation=(0.5, 1.5),
        recombination=0.9,
        popsize=15,
    )
    x_opt = float(res_opt.x[0])
    y_opt, y_opt_std = predict_at(x_opt)

    print("\n[단일 목표 최적화 결과]")
    print(f"  최적 X       : {x_opt:.6f}")
    print(f"  예측 Y       : {y_opt:.6f} ± {y_opt_std:.6f}")

    X_iter = X_raw.copy()
    y_iter = y_raw.copy()
    bo_log = []

    print("\n[BO 반복 시뮬레이션 시작]")
    for it in range(args.iters):
        sc_it = StandardScaler().fit(X_iter)
        X_sc_it = sc_it.transform(X_iter)

        gp_it = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=3,
            normalize_y=True,
            random_state=RANDOM_SEED + it + 1,
        )
        gp_it.fit(X_sc_it, y_iter)

        y_best = float(np.max(y_iter))
        x_iter_plot = np.linspace(bounds_1d[0], bounds_1d[1], 500).reshape(-1, 1)
        x_iter_plot_sc = sc_it.transform(x_iter_plot)
        y_iter_mean, y_iter_std = gp_it.predict(x_iter_plot_sc, return_std=True)
        ei_curve = np.array(
            [ei_single(float(m), float(s), y_best, xi=args.xi) for m, s in zip(y_iter_mean, y_iter_std)]
        )

        def obj_ei(x: np.ndarray) -> float:
            xs = sc_it.transform(np.array([[float(x[0])]]))
            mu, sigma = gp_it.predict(xs, return_std=True)
            ei = ei_single(float(mu[0]), float(sigma[0]), y_best, xi=args.xi)
            return -ei

        res_next = differential_evolution(
            obj_ei,
            bounds=bounds,
            seed=RANDOM_SEED + it,
            maxiter=150,
            tol=1e-7,
            popsize=12,
        )

        x_new = float(res_next.x[0])
        xs_new_it = sc_it.transform(np.array([[x_new]], dtype=float))
        mu_new_it, sigma_new_it = gp_it.predict(xs_new_it, return_std=True)
        mu_new = float(mu_new_it[0])
        sigma_new = float(sigma_new_it[0])
        y_new = mu_new
        ei_new = ei_single(mu_new, sigma_new, y_best, xi=args.xi)

        fig_iter, ax_iter = plt.subplots(figsize=(10, 5))
        ax_iter.scatter(
            X_iter[:, 0], y_iter, s=28, color="tab:blue", alpha=0.75, label="Current data"
        )
        ax_iter.plot(x_iter_plot[:, 0], y_iter_mean, color="tab:red", lw=2.0, label="GP mean")
        ax_iter.fill_between(
            x_iter_plot[:, 0],
            y_iter_mean - 1.96 * y_iter_std,
            y_iter_mean + 1.96 * y_iter_std,
            color="tab:red",
            alpha=0.18,
            label="95% CI",
        )
        ax_iter.scatter(
            [x_new], [mu_new], s=90, color="gold", edgecolors="black",
            marker="*", label="Proposed"
        )
        ax_iter.set_xlabel(args.x_col)
        ax_iter.set_ylabel(args.y_col)
        ax_iter.set_title(f"Iteration {it + 1:02d} GP Mean")
        ax_iter.grid(alpha=0.25, linestyle=":")
        ax_iter.legend(fontsize=8)
        iter_plot_path = os.path.join(run_dir, f"iter_{it + 1:02d}_gp_mean.png")
        fig_iter.savefig(iter_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig_iter)

        fig_ei, ax_ei = plt.subplots(figsize=(10, 4))
        ax_ei.plot(x_iter_plot[:, 0], ei_curve, color="tab:green", lw=2.0, label="EI")
        ax_ei.scatter(
            [x_new], [ei_new], s=70, color="orange", edgecolors="black",
            marker="o", label="Proposed"
        )
        ax_ei.set_xlabel(args.x_col)
        ax_ei.set_ylabel("Expected Improvement")
        ax_ei.set_title(f"Iteration {it + 1:02d} EI Curve")
        ax_ei.grid(alpha=0.25, linestyle=":")
        ax_ei.legend(fontsize=8)
        iter_ei_path = os.path.join(run_dir, f"iter_{it + 1:02d}_ei.png")
        fig_ei.savefig(iter_ei_path, dpi=150, bbox_inches="tight")
        plt.close(fig_ei)

        X_iter = np.vstack([X_iter, [[x_new]]])
        y_iter = np.append(y_iter, y_new)

        bo_log.append(
            {
                "iteration": it + 1,
                "x_proposed": round(x_new, 6),
                "y_pred_mean": round(mu_new, 6),
                "y_pred_std": round(sigma_new, 6),
                "best_y_so_far": round(float(np.max(y_iter)), 6),
            }
        )

        print(
            f"  Iter {it + 1:2d}: x={x_new:.6f}, y={y_new:.6f}, "
            f"best={np.max(y_iter):.6f}"
        )

    df_bo = pd.DataFrame(bo_log)
    bo_csv_path = os.path.join(run_dir, "bo_gp_test_iteration_log.csv")
    df_bo.to_csv(bo_csv_path, index=False, encoding="utf-8-sig")

    x_plot = np.linspace(bounds_1d[0], bounds_1d[1], 500)
    x_plot_sc = scaler.transform(x_plot.reshape(-1, 1))
    y_plot, y_plot_std = gp.predict(x_plot_sc, return_std=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax1 = axes[0]
    ax1.scatter(X_raw[:, 0], y_raw, s=30, color="tab:blue", alpha=0.8, label="Train")
    ax1.plot(x_plot, y_plot, color="tab:red", lw=2, label="GP mean")
    ax1.fill_between(
        x_plot,
        y_plot - 1.96 * y_plot_std,
        y_plot + 1.96 * y_plot_std,
        color="tab:red",
        alpha=0.18,
        label="95% CI",
    )
    ax1.scatter([x_opt], [y_opt], s=130, c="gold", edgecolors="black", marker="*", label="Opt")
    ax1.set_xlabel(args.x_col)
    ax1.set_ylabel(args.y_col)
    ax1.set_title(f"GP Fit (R²={r2:.3f})")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25, linestyle=":")

    ax2 = axes[1]
    ax2.plot(df_bo["iteration"], df_bo["best_y_so_far"], "o-", color="tab:green")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Best Y so far")
    ax2.set_title("BO Convergence")
    ax2.grid(alpha=0.25, linestyle=":")

    ax3 = axes[2]
    ax3.plot(df_bo["iteration"], df_bo["x_proposed"], "s-", color="tab:purple", label="x_proposed")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel(args.x_col)
    ax3.set_title("Proposed X per Iteration")
    ax3.grid(alpha=0.25, linestyle=":")

    fig.suptitle("1D Bayesian Optimization Test Flow", fontsize=14, fontweight="bold")
    fig.tight_layout()

    fig_path = os.path.join(run_dir, "bo_gp_test_results.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(
        [
            {
                "csv_path": csv_path,
                "x_col": args.x_col,
                "y_col": args.y_col,
                "n_train": len(df_train),
                "r2": round(float(r2), 6),
                "x_opt": round(float(x_opt), 6),
                "y_opt_mean": round(float(y_opt), 6),
                "y_opt_std": round(float(y_opt_std), 6),
                "bo_iters": int(args.iters),
                "best_y_after_bo": round(float(np.max(y_iter)), 6),
            }
        ]
    )
    summary_csv_path = os.path.join(run_dir, "bo_gp_test_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("저장된 파일")
    print("=" * 70)
    print(f"실험 폴더: {run_dir}")
    print("1) bo_gp_test_summary.csv")
    print("2) bo_gp_test_iteration_log.csv")
    print("3) bo_gp_test_results.png")
    print("4) iter_XX_gp_mean.png  (각 iteration별 GP mean plot)")
    print("5) iter_XX_ei.png       (각 iteration별 EI plot)")
    print("=" * 70)


if __name__ == "__main__":
    main()
