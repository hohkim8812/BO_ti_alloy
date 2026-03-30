"""
===========================================================================
Bayesian Optimization with Gaussian Process  ─  Ti 합금 공정 최적화
===========================================================================
입력 (X) : 합금 조성 (Ti, O, Al, Sn, Zr, Nb) + Reduction ratio + heat treatment temp + tensile test temp
목적 (Y) : Predicted Thermal Conductivity (최대화)  &  Elongation (최대화)

수행 내용
  1. GP 서로게이트 모델 학습 (목적 함수별 독립 GP)
  2. 다목적 최적화  ─  가중합 스칼라화 + Pareto Front 탐색
  3. 파레토 탐색 과정 시각화
  4. 결과 시각화 및 저장
===========================================================================
"""

import os
import argparse
import sys
import time
import warnings
import glob as _glob
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.optimize import differential_evolution, NonlinearConstraint
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ── 한글 폰트 (macOS: AppleGothic) ──────────────────────────────────────
matplotlib.rcParams["font.family"] = "AppleGothic"
matplotlib.rcParams["axes.unicode_minus"] = False

# ===========================================================================
# 0. 전역 설정
# ===========================================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LEGACY_CSV_PATH = os.path.join(SCRIPT_DIR, "공정데이터_열전도도예측결과,연신율.csv")
TEST_CSV_PATH   = os.path.join(SCRIPT_DIR, "test.csv")

# ── 실험 결과 출력 디렉토리: experiments/YYYY_MM_DD_expNN ──────────────
def _next_exp_num() -> int:
    """오늘 날짜의 다음 실험 번호를 반환"""
    exp_root = os.path.join(SCRIPT_DIR, "experiments")
    os.makedirs(exp_root, exist_ok=True)
    today = datetime.now().strftime("%Y_%m_%d")
    next_num = 1
    while True:
        # in_range, out_range 모두 확인
        exists = any(
            os.path.exists(os.path.join(exp_root, f"{today}_exp{next_num:02d}{sfx}"))
            for sfx in ["", "_in_range", "_out_range"]
        )
        if not exists:
            break
        next_num += 1
    return next_num

def _make_output_dir(suffix: str = "") -> str:
    exp_root = os.path.join(SCRIPT_DIR, "experiments")
    today = datetime.now().strftime("%Y_%m_%d")
    num = _EXP_NUM
    out_dir = os.path.join(exp_root, f"{today}_exp{num:02d}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

_EXP_NUM = _next_exp_num()

OUTPUT_DIR = _make_output_dir()  # 공통 출력 (로그, 설정, GP 시각화)
_T_START = time.time()

# ── stdout을 콘솔 + 로그 파일에 동시 출력 ────────────────────────────
class _TeeWriter:
    """stdout을 파일과 콘솔에 동시에 출력"""
    def __init__(self, log_path, stream):
        self._file = open(log_path, "w", encoding="utf-8")
        self._stream = stream
    def write(self, msg):
        self._stream.write(msg)
        self._file.write(msg)
    def flush(self):
        self._stream.flush()
        self._file.flush()
    def close(self):
        self._file.close()

_log_path = os.path.join(OUTPUT_DIR, "run_log.txt")
sys.stdout = _TeeWriter(_log_path, sys.__stdout__)

print(f"[실행 시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
print(f"[출력 디렉토리: {OUTPUT_DIR}]")

X_COLS    = ["Ti", "O", "Al", "Sn", "Zr", "Nb",
             "Reduction ratio", "heat treatment temp", "tensile test temp"]
COMP_COLS = ["Ti", "O", "Al", "Sn", "Zr", "Nb"]   # 조성 합 = 100 제약 대상
Y1_COL    = "Thermal Conductivity (W/m·K)"
Y2_COL    = "Elongation"
Y3_COL    = "YS"
Y4_COL    = "UTS"

TEST_X_COL = "Ti"
TEST_Y_COL = "Thermal conductivity (exp)"


def resolve_csv_path() -> str:
    """명시적 인자 > test.csv > 기존 데이터 순서로 입력 CSV를 결정."""
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--csv", type=str, default=None, help="입력 CSV 경로")
    args = parser.parse_args()

    if args.csv:
        csv_arg = args.csv
        if not os.path.isabs(csv_arg):
            csv_arg = os.path.join(SCRIPT_DIR, csv_arg)
        return csv_arg

    if os.path.exists(TEST_CSV_PATH):
        return TEST_CSV_PATH
    return LEGACY_CSV_PATH


def run_test_csv_mode(df_in: pd.DataFrame, csv_path: str) -> None:
    """test.csv(Ti, Thermal conductivity) 형태 전용 경량 GP 실행 모드."""
    df_test = df_in[[TEST_X_COL, TEST_Y_COL]].dropna().reset_index(drop=True)
    df_test = df_test.sort_values(TEST_X_COL).reset_index(drop=True)

    X_test = df_test[[TEST_X_COL]].values
    y_test = df_test[TEST_Y_COL].values

    kernel_1d = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6, 1.0))
    )
    gp_1d = GaussianProcessRegressor(
        kernel=kernel_1d,
        n_restarts_optimizer=5,
        normalize_y=True,
        random_state=RANDOM_SEED,
    )
    gp_1d.fit(X_test, y_test)

    y_pred = gp_1d.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    x_grid = np.linspace(float(X_test.min()), float(X_test.max()), 300).reshape(-1, 1)
    y_grid, y_std = gp_1d.predict(x_grid, return_std=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(X_test[:, 0], y_test, s=28, color="tab:blue", alpha=0.75, label="Data")
    ax.plot(x_grid[:, 0], y_grid, color="tab:red", lw=2.0, label="GP mean")
    ax.fill_between(
        x_grid[:, 0],
        y_grid - 1.96 * y_std,
        y_grid + 1.96 * y_std,
        color="tab:red",
        alpha=0.18,
        label="95% CI",
    )
    ax.set_xlabel(TEST_X_COL)
    ax.set_ylabel(TEST_Y_COL)
    ax.set_title(f"GP Fit for test.csv (R²={r2:.4f})")
    ax.legend()
    ax.grid(alpha=0.25, linestyle=":")

    out_png = os.path.join(OUTPUT_DIR, "test_csv_gp_fit.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("=" * 70)
    print("test.csv 전용 실행 모드")
    print("=" * 70)
    print(f"입력 파일      : {csv_path}")
    print(f"학습 데이터 수 : {len(df_test)}")
    print(f"적합도 (R²)    : {r2:.4f}")
    print(f"저장 파일      : test_csv_gp_fit.png")
    print("=" * 70)

# ===========================================================================
# 1. 데이터 로드 및 전처리
# ===========================================================================
CSV_PATH = resolve_csv_path()
df = pd.read_csv(CSV_PATH)

print("=" * 70)
print("    Ti 합금 공정 최적화  ─  Bayesian Optimization  +  GP")
print("=" * 70)
print(f"입력 CSV      : {CSV_PATH}")
print(f"\n원본 데이터   : {len(df)} 행 × {len(df.columns)} 열")
print(f"컬럼         : {list(df.columns)}")

required_full_cols = set(X_COLS + [Y1_COL, Y2_COL, Y3_COL, Y4_COL])
test_mode_cols = {TEST_X_COL, TEST_Y_COL}

if not required_full_cols.issubset(df.columns):
    if test_mode_cols.issubset(df.columns):
        run_test_csv_mode(df, CSV_PATH)
        sys.exit(0)
    missing = sorted(required_full_cols - set(df.columns))
    raise ValueError(
        "입력 CSV 컬럼이 부족합니다. "
        f"누락 컬럼: {missing}. "
        f"현재 컬럼: {list(df.columns)}"
    )

# 결측 입력 변수 기본값 채우기
df["heat treatment temp"] = df["heat treatment temp"].fillna(25)    # 결측 → 25
df["Reduction ratio"]     = df["Reduction ratio"].fillna(0)         # 미가공 → 0
df["tensile test temp"]   = df["tensile test temp"].fillna(25)      # 상온 → 25

# ── GP별 독립 데이터셋: 각 목적변수가 있는 행만 사용 ──────────────────
Y_COLS_ALL = [Y1_COL, Y2_COL, Y3_COL, Y4_COL]

def _make_gp_dataset(target_col):
    """X_COLS + target_col이 모두 존재하는 행만 추출"""
    cols = X_COLS + [target_col]
    sub = df[cols].dropna().reset_index(drop=True)
    return sub[X_COLS].values, sub[target_col].values

X_tc, y_tc = _make_gp_dataset(Y1_COL)
X_el, y_el = _make_gp_dataset(Y2_COL)
X_ys, y_ys = _make_gp_dataset(Y3_COL)
X_uts, y_uts = _make_gp_dataset(Y4_COL)

# 공통 학습 데이터 (모든 목적변수가 있는 행 = 시각화용)
df_train = df[X_COLS + Y_COLS_ALL].dropna().reset_index(drop=True)

print(f"학습 데이터 (GP별 독립)")
print(f"  TC (열전도도) : {len(y_tc)} 행")
print(f"  EL (연신율)   : {len(y_el)} 행")
print(f"  YS (항복강도) : {len(y_ys)} 행")
print(f"  UTS (인장강도): {len(y_uts)} 행")
print(f"  공통 (전체)   : {len(df_train)} 행")

# 조성 합 검증 (TC 데이터 기준 ─ 가장 많은 행)
comp_sum = pd.DataFrame(X_tc, columns=X_COLS)[COMP_COLS].sum(axis=1)
print(f"조성 합 범위  : {comp_sum.min():.3f} ~ {comp_sum.max():.3f}  (목표: 100)")

# 입력 변수 표준화 (TC 데이터 기준 ─ 가장 많은 데이터로 scaler 학습)
scaler = StandardScaler()
scaler.fit(X_tc)

X_tc_sc  = scaler.transform(X_tc)
X_el_sc  = scaler.transform(X_el)
X_ys_sc  = scaler.transform(X_ys)
X_uts_sc = scaler.transform(X_uts)

# 시각화용 공통 데이터 (모든 목적변수가 있는 행)
X_raw = df_train[X_COLS].values
X_sc  = scaler.transform(X_raw)
y_tc_common = df_train[Y1_COL].values
y_el_common = df_train[Y2_COL].values

# ===========================================================================
# 설계 변수 및 공통 설정
# ===========================================================================
# Ti = 100 - (O + Al + Sn + Zr + Nb),  O = 0.1 고정
O_FIXED = 0.18
DE_COLS = ["Al", "Sn", "Zr", "Nb",
           "Reduction ratio", "heat treatment temp", "tensile test temp"]

# 이산화 단위
DE_ROUND = {
    0: 0.5,   # Al   → 0.5 단위
    1: 0.5,   # Sn   → 0.5 단위
    2: 0.5,   # Zr   → 0.5 단위
    3: 0.5,   # Nb   → 0.5 단위
    4: 5,     # Reduction ratio     → 5 단위
    5: 5,     # heat treatment temp → 5 단위
    # tensile test temp: bounds=(25,25)로 고정이므로 반올림 불필요
}

import math as _math

def _round_half_up(val, unit):
    """사사오입 반올림 (0.5는 항상 올림, Python banker's rounding 회피)"""
    return _math.floor(val / unit + 0.5) * unit

def _round_de(x_de: np.ndarray) -> np.ndarray:
    """DE 변수를 지정 단위로 반올림 (사사오입)"""
    x = x_de.copy()
    for idx, unit in DE_ROUND.items():
        x[idx] = _round_half_up(x[idx], unit)
    return x

def de_to_full(x_de: np.ndarray) -> np.ndarray:
    """DE 탐색 변수 (7차원) → 단위 반올림 → GP 입력 (9차원, X_COLS 순서)"""
    x = _round_de(x_de)
    al, sn, zr, nb = x[0], x[1], x[2], x[3]
    ti = 100.0 - (O_FIXED + al + sn + zr + nb)  # Ti = 잔량 (합 = 정확히 100%)
    return np.array([ti, O_FIXED, al, sn, zr, nb,
                     x[4], x[5], x[6]])

# ── 2가지 탐색 범위 정의 ─────────────────────────────────────────────
BOUNDS_NARROW = [(float(X_tc[:, X_COLS.index(c)].min()),
                  float(X_tc[:, X_COLS.index(c)].max())) for c in DE_COLS]

# BOUNDS_WIDE: BOUNDS_NARROW를 완전히 포함하면서 추가 확장
BOUNDS_WIDE = [
    (min(0.0, BOUNDS_NARROW[0][0]),  max(6.0, BOUNDS_NARROW[0][1])),   # Al
    (min(0.0, BOUNDS_NARROW[1][0]),  max(3.0, BOUNDS_NARROW[1][1])),   # Sn
    (min(0.0, BOUNDS_NARROW[2][0]),  max(6.0, BOUNDS_NARROW[2][1])),   # Zr
    (min(0.0, BOUNDS_NARROW[3][0]),  max(2.0, BOUNDS_NARROW[3][1])),   # Nb
    (min(0.0, BOUNDS_NARROW[4][0]),  max(90.0, BOUNDS_NARROW[4][1])),  # Reduction ratio
    (min(0.0, BOUNDS_NARROW[5][0]),  max(850.0, BOUNDS_NARROW[5][1])), # heat treatment temp
    (25.0, 25.0),    # tensile test temp  (고정)
]

# 전역 변수: 현재 태스크의 bounds (태스크 실행 시 교체)
bounds = None

# ── 공정 제약 조건: UTS/YS 비율 및 UTS 하한 ────────────────────────────
# (a) 1.2 <= UTS/YS <= 1.5
# (b) tensile test temp = 25 일 때 UTS >= 500 MPa
def _predict_ys_uts(x_de):
    """DE 변수 (7차원) → GP 예측을 통해 YS, UTS 반환"""
    x_full = de_to_full(x_de)
    xs = scaler.transform(x_full.reshape(1, -1))
    ys_m  = float(gp_ys.predict(xs)[0])
    uts_m = float(gp_uts.predict(xs)[0])
    return ys_m, uts_m

uts_ys_ratio_constraint = NonlinearConstraint(
    fun=lambda x_de: _predict_ys_uts(x_de)[1] / max(_predict_ys_uts(x_de)[0], 1e-8),
    lb=1.2,
    ub=1.5,
)

# (b) tensile test temp 별 UTS 하한 제약
#     - 25°C  : UTS ≥ 500 MPa
#     - 300°C+: UTS ≥ 350 MPa
def _uts_lower_bound(x_de):
    """tensile test temp에 따른 UTS 하한 초과량 (≥ 0 이면 제약 충족)"""
    _, uts_m = _predict_ys_uts(x_de)
    test_temp = x_de[DE_COLS.index("tensile test temp")]
    if test_temp >= 300.0:
        return uts_m - 350.0   # UTS ≥ 350
    else:
        return uts_m - 500.0   # UTS ≥ 500 (25°C 등 상온)

uts_min_constraint = NonlinearConstraint(
    fun=_uts_lower_bound,
    lb=0.0,
    ub=np.inf,
)

# (c) 합금 원소 (Al, Sn, Zr, Nb) 중 적어도 1개는 포함
#     반올림 후 Al+Sn+Zr+Nb > 0 이어야 함
alloy_min_constraint = NonlinearConstraint(
    fun=lambda x_de: _round_half_up(x_de[0], 0.5) + _round_half_up(x_de[1], 0.5)
                    + _round_half_up(x_de[2], 0.5) + _round_half_up(x_de[3], 0.5),
    lb=0.5,       # 최소 0.5 wt% 이상
    ub=np.inf,
)

all_constraints = [uts_ys_ratio_constraint, uts_min_constraint, alloy_min_constraint]

# ===========================================================================
# 2. GP 서로게이트 모델 학습
# ===========================================================================
print("\n[GP 서로게이트 모델 학습 중...]")

KERNEL = (ConstantKernel(1.0, (1e-3, 1e3))
          * Matern(nu=2.5, length_scale_bounds=(1e-2, 1e2))
          + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1.0)))

gp_tc = GaussianProcessRegressor(
    kernel=KERNEL, n_restarts_optimizer=10,
    normalize_y=True, random_state=RANDOM_SEED)
gp_el = GaussianProcessRegressor(
    kernel=KERNEL, n_restarts_optimizer=10,
    normalize_y=True, random_state=RANDOM_SEED + 7)
gp_ys = GaussianProcessRegressor(
    kernel=KERNEL, n_restarts_optimizer=10,
    normalize_y=True, random_state=RANDOM_SEED + 13)
gp_uts = GaussianProcessRegressor(
    kernel=KERNEL, n_restarts_optimizer=10,
    normalize_y=True, random_state=RANDOM_SEED + 19)

gp_tc.fit(X_tc_sc, y_tc)
gp_el.fit(X_el_sc, y_el)
gp_ys.fit(X_ys_sc, y_ys)
gp_uts.fit(X_uts_sc, y_uts)

yp_tc  = gp_tc.predict(X_tc_sc)
yp_el  = gp_el.predict(X_el_sc)
yp_ys  = gp_ys.predict(X_ys_sc)
yp_uts = gp_uts.predict(X_uts_sc)
r2_tc  = r2_score(y_tc, yp_tc)
r2_el  = r2_score(y_el, yp_el)
r2_ys  = r2_score(y_ys, yp_ys)
r2_uts = r2_score(y_uts, yp_uts)

print(f"  열전도도 GP  R² = {r2_tc:.4f}  ({len(y_tc)} 행)")
print(f"  연신율   GP  R² = {r2_el:.4f}  ({len(y_el)} 행)")
print(f"  항복강도 GP  R² = {r2_ys:.4f}  ({len(y_ys)} 행)")
print(f"  인장강도 GP  R² = {r2_uts:.4f}  ({len(y_uts)} 행)")
print(f"  TC  최적 커널 : {gp_tc.kernel_}")
print(f"  EL  최적 커널 : {gp_el.kernel_}")
print(f"  YS  최적 커널 : {gp_ys.kernel_}")
print(f"  UTS 최적 커널 : {gp_uts.kernel_}")

# ===========================================================================
# 3. 유틸리티 함수
# ===========================================================================

def predict_at(x_full: np.ndarray):
    """입력 x_full (shape: 9, X_COLS 순서) → (tc_mean, tc_std, el_mean, el_std, ys_mean, ys_std, uts_mean, uts_std)"""
    xs = scaler.transform(x_full.reshape(1, -1))
    tc_m, tc_s   = gp_tc.predict(xs, return_std=True)
    el_m, el_s   = gp_el.predict(xs, return_std=True)
    ys_m, ys_s   = gp_ys.predict(xs, return_std=True)
    uts_m, uts_s  = gp_uts.predict(xs, return_std=True)
    return (float(tc_m), float(tc_s), float(el_m), float(el_s),
            float(ys_m), float(ys_s), float(uts_m), float(uts_s))


def ei_single(mu: float, sigma: float, y_best: float, xi: float = 0.01) -> float:
    """단일 목적 Expected Improvement"""
    sigma = max(sigma, 1e-9)
    z = (mu - y_best - xi) / sigma
    return max((mu - y_best - xi) * norm.cdf(z) + sigma * norm.pdf(z), 0.0)


# ── 목적 함수 (DE는 최솟값을 찾으므로 음수 반환) ──────────────────────────
# DE 변수 (7차원) → de_to_full → GP 예측

def neg_gp_mean(x_de: np.ndarray, w_tc: float = 0.5, w_el: float = 0.5) -> float:
    """GP 평균 가중합 최대화 (설계 최적화용 – 순수 활용)"""
    x_full = de_to_full(x_de)
    tc_m, _, el_m, _, _, _, _, _ = predict_at(x_full)
    tc_n = (tc_m - y_tc.min()) / (y_tc.max() - y_tc.min() + 1e-8)
    el_n = (el_m - y_el.min()) / (y_el.max() - y_el.min() + 1e-8)
    return -(w_tc * tc_n + w_el * el_n)


def neg_ucb(x_de: np.ndarray, w_tc: float = 0.5, w_el: float = 0.5,
            kappa: float = 2.576) -> float:
    """UCB acquisition 가중합 최대화 (탐색-활용 균형)"""
    x_full = de_to_full(x_de)
    tc_m, tc_s, el_m, el_s, _, _, _, _ = predict_at(x_full)
    tc_n = (tc_m + kappa * tc_s - y_tc.min()) / (y_tc.max() - y_tc.min() + 1e-8)
    el_n = (el_m + kappa * el_s - y_el.min()) / (y_el.max() - y_el.min() + 1e-8)
    return -(w_tc * tc_n + w_el * el_n)


def neg_ei(x_de: np.ndarray, w_tc: float = 0.5, w_el: float = 0.5,
           xi: float = 0.01) -> float:
    """EI acquisition 가중합 최대화 (다음 실험 제안용)"""
    x_full = de_to_full(x_de)
    tc_m, tc_s, el_m, el_s, _, _, _, _ = predict_at(x_full)
    ei_tc = ei_single(tc_m, tc_s, y_tc.max(), xi)
    ei_el = ei_single(el_m, el_s, y_el.max(), xi)
    ei_tc_n = ei_tc / (y_tc.max() - y_tc.min() + 1e-8)
    ei_el_n = ei_el / (y_el.max() - y_el.min() + 1e-8)
    return -(w_tc * ei_tc_n + w_el * ei_el_n)


def run_de(obj_func, w_tc: float, w_el: float,
           seed: int = 0, n_seeds: int = 8,
           collect_history: bool = False) -> tuple:
    """Differential Evolution 다중 시작점 전역 최적화 → (최적 x, 수렴 이력) 반환"""
    best_x, best_val = None, np.inf
    all_histories = []  # seed별 수렴 이력
    for s in range(n_seeds):
        history = []
        def _callback(xk, convergence):
            history.append(-obj_func(xk, w_tc, w_el))  # 목적함수 부호 반전 → 실제 score
        res = differential_evolution(
            obj_func,
            bounds=bounds,
            args=(w_tc, w_el),
            constraints=all_constraints,
            seed=seed + s,
            maxiter=500, tol=1e-8,
            mutation=(0.5, 1.5), recombination=0.9,
            popsize=25,
            callback=_callback if collect_history else None,
        )
        if collect_history:
            all_histories.append(history)
        if res.fun < best_val:
            best_val = res.fun
            best_x   = res.x
    return best_x, all_histories


def print_solution(label: str, x: np.ndarray):
    """최적해 출력"""
    tc_m, tc_s, el_m, el_s, ys_m, ys_s, uts_m, uts_s = predict_at(x)
    print(f"\n  {label}")
    for c, v in zip(X_COLS, x):
        print(f"    {c:22s} = {v:.4f}")
    print(f"    {'열전도도 예측':22s} = {tc_m:.4f} ± {tc_s:.4f}  W/m·K")
    print(f"    {'연신율   예측':22s} = {el_m:.4f} ± {el_s:.4f}  %")
    print(f"    {'YS 예측':22s} = {ys_m:.4f} ± {ys_s:.4f}  MPa")
    print(f"    {'UTS 예측':22s} = {uts_m:.4f} ± {uts_s:.4f}  MPa")
    uts_ys_r = uts_m / max(ys_m, 1e-8)
    print(f"    {'UTS/YS 비율':22s} = {uts_ys_r:.4f}")
    return tc_m, tc_s, el_m, el_s, ys_m, ys_s, uts_m, uts_s


N_W = 11

# ===========================================================================
# 4. 태스크 실행 함수  ─  파레토 탐색 + Batch EHVI
# ===========================================================================
def run_task(task_name: str, task_bounds: list, task_dir: str):
    """하나의 탐색 범위에 대해 파레토 탐색 + Batch EHVI를 실행하고 결과 저장"""
    global bounds
    bounds = task_bounds
    os.makedirs(task_dir, exist_ok=True)

    def _is_non_dominated(points):
        """points (n, 2): 두 목적 모두 최대화. 비지배 마스크 반환"""
        n = len(points)
        is_nd = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_nd[i]:
                continue
            for j in range(n):
                if i == j or not is_nd[j]:
                    continue
                if (points[j, 0] >= points[i, 0] and points[j, 1] >= points[i, 1] and
                    (points[j, 0] > points[i, 0] or points[j, 1] > points[i, 1])):
                    is_nd[i] = False
                    break
        return is_nd

    def _hv_2d(pareto_sorted, ref):
        """2D hypervolume. pareto_sorted: TC 오름차순, 두 목적 최대화."""
        if len(pareto_sorted) == 0:
            return 0.0
        hv = 0.0
        prev_tc = ref[0]
        for tc_i, el_i in pareto_sorted:
            if tc_i > prev_tc and el_i > ref[1]:
                hv += (tc_i - prev_tc) * (el_i - ref[1])
                prev_tc = tc_i
        return hv

    print("\n" + "=" * 70)
    print(f"  태스크: {task_name}")
    print("=" * 70)
    print(f"  탐색 범위:")
    print(f"    {'Ti':22s}:  100 - (O + Al + Sn + Zr + Nb)  (자동 계산)")
    print(f"    {'O':22s}:  {O_FIXED}  (고정)")
    for c, b in zip(DE_COLS, bounds):
        print(f"    {c:22s}: [{b[0]:7.2f}, {b[1]:7.2f}]")

    # ── 관측 데이터 파레토 프론트 ─────────────────────────────────────────
    print(f"\n  [관측 데이터 파레토 프론트]")

    obs_all = np.column_stack([y_tc_common, y_el_common])
    nd_mask_all = _is_non_dominated(obs_all)
    obs_pareto_pts = obs_all[nd_mask_all]
    obs_pareto_pts = obs_pareto_pts[obs_pareto_pts[:, 0].argsort()]

    # 파레토 프론트 데이터를 원본 df_train에서 추출
    pareto_idx = np.where(nd_mask_all)[0]
    df_pareto = df_train.iloc[pareto_idx].copy().reset_index(drop=True)
    df_pareto = df_pareto.sort_values(Y1_COL).reset_index(drop=True)

    print(f"  관측 데이터: {len(y_tc_common)}개 → 파레토 프론트: {len(df_pareto)}개")
    for i, (_, row) in enumerate(df_pareto.iterrows()):
        print(f"  [{i+1:2d}]  TC={row[Y1_COL]:.4f}  EL={row[Y2_COL]:.2f}"
              f"  조성: Ti={row['Ti']:.2f} O={row['O']:.2f} Al={row['Al']:.1f}"
              f" Sn={row['Sn']:.1f} Zr={row['Zr']:.1f} Nb={row['Nb']:.1f}"
              f"  공정: RR={row['Reduction ratio']:.0f} HT={row['heat treatment temp']:.0f}")

    # 파레토 프론트 시각화
    fig_pf, ax_pf = plt.subplots(figsize=(9, 6))
    ax_pf.scatter(y_tc_common, y_el_common, c="lightgray", s=20, alpha=0.4,
                  zorder=1, label="관측 데이터")
    ax_pf.scatter(obs_pareto_pts[:, 0], obs_pareto_pts[:, 1],
                  c="orange", s=100, zorder=3, edgecolors="k", linewidths=0.8,
                  marker="D", label=f"파레토 프론트 ({len(obs_pareto_pts)}개)")
    ax_pf.plot(obs_pareto_pts[:, 0], obs_pareto_pts[:, 1],
               "k-", lw=0.8, alpha=0.35, zorder=2)
    ax_pf.set_xlabel("열전도도  TC  (W/m·K)", fontsize=11)
    ax_pf.set_ylabel("연신율  EL  (%)", fontsize=11)
    ax_pf.set_title("관측 데이터 파레토 프론트", fontsize=12, fontweight="bold")
    ax_pf.legend(fontsize=9)
    ax_pf.grid(True, alpha=0.25, linestyle=":")
    fig_pf.tight_layout()
    out_pf = os.path.join(task_dir, "observed_pareto_front.png")
    fig_pf.savefig(out_pf, dpi=150, bbox_inches="tight")
    plt.close(fig_pf)
    print(f"  ✓ 관측 파레토 프론트 시각화 저장 → observed_pareto_front.png")

    # 파레토 프론트 CSV 저장
    pareto_csv = os.path.join(task_dir, "observed_pareto_front.csv")
    df_pareto.to_csv(pareto_csv, index=False, encoding="utf-8-sig")
    print(f"  ✓ 관측 파레토 프론트 저장 → observed_pareto_front.csv")

    # ===========================================================================
    # 5. 다음 실험점 제안  ─  EHVI (Expected Hypervolume Improvement)
    # ===========================================================================
    print("\n" + "─" * 70)
    print("[다음 실험점 제안  ─  EHVI (Expected Hypervolume Improvement)]")
    print("  가중합 불필요 ─ TC, EL 파레토 프론트의 hypervolume 개선을 직접 최대화")

    obs_points = np.column_stack([y_tc_common, y_el_common])
    obs_nd_mask = _is_non_dominated(obs_points)
    obs_pareto = obs_points[obs_nd_mask]
    obs_pareto = obs_pareto[obs_pareto[:, 0].argsort()]  # TC 오름차순 정렬
    ref_point = np.array([y_tc.min() - 1.0, y_el.min() - 1.0])
    current_hv = _hv_2d(obs_pareto, ref_point)

    print(f"  관측 파레토 프론트: {len(obs_pareto)}개 점")
    print(f"  현재 Hypervolume:  {current_hv:.4f}")
    print(f"  Reference point:   ({ref_point[0]:.2f}, {ref_point[1]:.2f})")

    N_MC_EHVI = 256

    def neg_ehvi(x_de, _w_tc=0.0, _w_el=0.0):
        """Negative EHVI via Monte Carlo (가중치 미사용 ─ 다목적 직접 처리)"""
        x_full = de_to_full(x_de)
        tc_m, tc_s, el_m, el_s, _, _, _, _ = predict_at(x_full)
        tc_s = max(tc_s, 1e-9)
        el_s = max(el_s, 1e-9)

        tc_samples = np.random.normal(tc_m, tc_s, N_MC_EHVI)
        el_samples = np.random.normal(el_m, el_s, N_MC_EHVI)

        hvi_total = 0.0
        for k in range(N_MC_EHVI):
            tc_new, el_new = tc_samples[k], el_samples[k]
            # reference point 아래면 기여 없음
            if tc_new <= ref_point[0] or el_new <= ref_point[1]:
                continue
            # 기존 파레토에 지배당하면 기여 없음
            if np.any((obs_pareto[:, 0] >= tc_new) & (obs_pareto[:, 1] >= el_new)):
                continue
            # 새 점 추가 후 hypervolume 계산
            new_pts = np.vstack([obs_pareto, [[tc_new, el_new]]])
            nd_mask = _is_non_dominated(new_pts)
            new_pareto = new_pts[nd_mask]
            new_pareto = new_pareto[new_pareto[:, 0].argsort()]
            new_hv = _hv_2d(new_pareto, ref_point)
            hvi_total += max(new_hv - current_hv, 0.0)

        return -hvi_total / N_MC_EHVI

    # Batch EHVI: 제안 후 가상으로 파레토에 추가 → 다음 제안은 다른 영역을 탐색
    N_SUGGEST = 5  # noqa: global에서도 참조
    print(f"\n  Batch EHVI 최적화 중... ({N_SUGGEST}개 실험점 순차 제안, MC={N_MC_EHVI})")

    # 가상 파레토 프론트 (매 제안마다 업데이트)
    virtual_pareto = obs_pareto.copy()
    virtual_hv = current_hv
    _already_suggested = []  # 이미 제안한 점들 (반올림된 full 벡터)

    ehvi_rows = []
    for s_idx in range(N_SUGGEST):
        # 현재 가상 파레토 기준으로 EHVI 함수 정의
        _vp = virtual_pareto.copy()
        _vh = virtual_hv
        _suggested = list(_already_suggested)  # 현재까지 제안된 점들 복사

        def _make_neg_ehvi(vp, vh, suggested, batch_idx):
            """클로저 변수를 확실히 캡처하기 위한 팩토리"""
            def _neg_ehvi_batch(x_de, _w_tc=0.0, _w_el=0.0):
                x_full = de_to_full(x_de)
                # 이미 제안한 점과 동일하면 EHVI=0
                for prev in suggested:
                    if np.allclose(x_full, prev, atol=1e-6):
                        return 0.0
                tc_m, tc_s, el_m, el_s, _, _, _, _ = predict_at(x_full)
                tc_s = max(tc_s, 1e-9)
                el_s = max(el_s, 1e-9)
                _seed = (hash(x_full.tobytes()) + batch_idx * 99991) % (2**31)
                _rng = np.random.RandomState(_seed)
                tc_samples = _rng.normal(tc_m, tc_s, N_MC_EHVI)
                el_samples = _rng.normal(el_m, el_s, N_MC_EHVI)
                hvi_total = 0.0
                for k in range(N_MC_EHVI):
                    tc_new, el_new = tc_samples[k], el_samples[k]
                    if tc_new <= ref_point[0] or el_new <= ref_point[1]:
                        continue
                    if np.any((vp[:, 0] >= tc_new) & (vp[:, 1] >= el_new)):
                        continue
                    new_pts = np.vstack([vp, [[tc_new, el_new]]])
                    nd_mask = _is_non_dominated(new_pts)
                    new_pareto = new_pts[nd_mask]
                    new_pareto = new_pareto[new_pareto[:, 0].argsort()]
                    new_hv = _hv_2d(new_pareto, ref_point)
                    hvi_total += max(new_hv - vh, 0.0)
                return -hvi_total / N_MC_EHVI
            return _neg_ehvi_batch

        _neg_ehvi_batch = _make_neg_ehvi(_vp, _vh, _suggested, s_idx)

        xopt_de, _ = run_de(_neg_ehvi_batch, w_tc=0.0, w_el=0.0,
                             seed=s_idx * 11, n_seeds=4)
        xopt = de_to_full(xopt_de)
        tc_m_i, tc_s_i, el_m_i, el_s_i, ys_m_i, ys_s_i, uts_m_i, uts_s_i = predict_at(xopt)
        ehvi_val = -_neg_ehvi_batch(xopt_de)

        row = {}
        for c, v in zip(X_COLS, xopt):
            row[c] = round(float(v), 4)
        row.update({
            "batch_order": s_idx + 1,
            "EHVI": round(ehvi_val, 6),
            "TC_pred": round(tc_m_i, 4), "TC_std": round(tc_s_i, 4),
            "EL_pred": round(el_m_i, 4), "EL_std": round(el_s_i, 4),
            "YS_pred": round(ys_m_i, 4), "YS_std": round(ys_s_i, 4),
            "UTS_pred": round(uts_m_i, 4), "UTS_std": round(uts_s_i, 4),
            "UTS_YS_ratio": round(uts_m_i / max(ys_m_i, 1e-8), 4),
        })
        ehvi_rows.append(row)

        print(f"\n  ── 제안 {s_idx+1}/{N_SUGGEST} ──  (EHVI={ehvi_val:.6f})")
        print(f"    조성 : Ti={xopt[0]:.2f}  O={xopt[1]:.2f}  Al={xopt[2]:.1f}"
              f"  Sn={xopt[3]:.1f}  Zr={xopt[4]:.1f}  Nb={xopt[5]:.1f}")
        print(f"    공정 : Reduction ratio={xopt[6]:.0f}  "
              f"heat treatment temp={xopt[7]:.0f}")
        print(f"    예측 : TC={tc_m_i:.4f} ± {tc_s_i:.4f} W/m·K")
        print(f"           EL={el_m_i:.2f} ± {el_s_i:.2f} %")

        # ── 가상 파레토 업데이트 + 제안 목록에 추가 ──
        _already_suggested.append(xopt.copy())
        virtual_pareto = np.vstack([virtual_pareto, [[tc_m_i, el_m_i]]])
        nd_mask = _is_non_dominated(virtual_pareto)
        virtual_pareto = virtual_pareto[nd_mask]
        virtual_pareto = virtual_pareto[virtual_pareto[:, 0].argsort()]
        virtual_hv = _hv_2d(virtual_pareto, ref_point)
        print(f"    가상 HV: {_vh:.1f} → {virtual_hv:.1f}  (+{virtual_hv - _vh:.1f})")

    df_ehvi_unique = pd.DataFrame(ehvi_rows)

    print(f"\n  Batch EHVI 제안 완료: {len(df_ehvi_unique)}개")
    print(f"  HV 변화: {current_hv:.1f} → {virtual_hv:.1f}  "
          f"(+{virtual_hv - current_hv:.1f}, +{(virtual_hv - current_hv) / current_hv * 100:.1f}%)")

    # EHVI 1순위 요약
    best_ehvi = df_ehvi_unique.iloc[0]
    print(f"\n  ── Batch EHVI 1순위 요약 ──")
    print(f"  {'EHVI':20s}  {float(best_ehvi['EHVI']):>12.4f}")
    print(f"  {'TC_pred':20s}  {float(best_ehvi['TC_pred']):>12.4f} ± {float(best_ehvi['TC_std']):.4f}")
    print(f"  {'EL_pred':20s}  {float(best_ehvi['EL_pred']):>12.4f} ± {float(best_ehvi['EL_std']):.4f}")

    # 저장
    ehvi_csv = os.path.join(task_dir, "next_experiments_ehvi.csv")
    df_ehvi_unique.to_csv(ehvi_csv, index=False, encoding="utf-8-sig")
    print(f"\n  ✓ 다음 실험 제안 (Batch EHVI) 저장 → next_experiments_ehvi.csv")

    # ── EHVI 시각화: 파레토 프론트 + Hypervolume + 제안점 ─────────────────
    fig_ehvi, ax_ehvi = plt.subplots(figsize=(9, 7))

    # (1) 관측 데이터 (전체)
    ax_ehvi.scatter(y_tc_common, y_el_common, c="k", s=20, alpha=0.4, zorder=2, label="관측 데이터")

    # (2) 현재 Hypervolume 영역 (계단형 채우기)
    # obs_pareto: TC 오름차순, EL 내림차순 (비지배)
    pf = obs_pareto[obs_pareto[:, 0].argsort()]
    # 계단형 다각형 좌표 생성
    stair_x = [ref_point[0]]
    stair_y = [ref_point[1]]
    for i in range(len(pf)):
        stair_x.append(pf[i, 0])
        stair_y.append(stair_y[-1])   # 수평선
        stair_x.append(pf[i, 0])
        stair_y.append(pf[i, 1])     # 수직선
    stair_x.append(ref_point[0])
    stair_y.append(pf[-1, 1])
    # 닫기: ref_point로 돌아감
    stair_x.append(ref_point[0])
    stair_y.append(ref_point[1])
    ax_ehvi.fill(stair_x, stair_y, color="orange", alpha=0.2, zorder=1,
                 label=f"현재 Hypervolume ({current_hv:.1f})")

    # (3) 파레토 프론트 점 + 계단 라인
    ax_ehvi.plot(stair_x, stair_y, color="orange", lw=2.0, zorder=3)
    ax_ehvi.scatter(pf[:, 0], pf[:, 1], c="orange", s=120, zorder=5,
                    edgecolors="k", linewidths=0.8, marker="D",
                    label=f"파레토 프론트 ({len(pf)}개 점)")

    # (4) EHVI 제안점 + Hypervolume 개선 영역
    for rank_i, row_i in df_ehvi_unique.iterrows():
        tc_new = float(row_i["TC_pred"])
        el_new = float(row_i["EL_pred"])
        tc_std = float(row_i["TC_std"])
        el_std = float(row_i["EL_std"])

        # 이 점이 추가될 때의 HV 개선 영역 계산
        new_pts = np.vstack([pf, [[tc_new, el_new]]])
        nd_mask = _is_non_dominated(new_pts)
        new_pareto = new_pts[nd_mask]
        new_pareto = new_pareto[new_pareto[:, 0].argsort()]
        new_hv = _hv_2d(new_pareto, ref_point)
        hv_gain = new_hv - current_hv

        # 개선 영역 시각화 (새 파레토의 계단 - 기존 파레토의 계단)
        if hv_gain > 0:
            new_stair_x = [ref_point[0]]
            new_stair_y = [ref_point[1]]
            for j in range(len(new_pareto)):
                new_stair_x.append(new_pareto[j, 0])
                new_stair_y.append(new_stair_y[-1])
                new_stair_x.append(new_pareto[j, 0])
                new_stair_y.append(new_pareto[j, 1])
            new_stair_x.append(ref_point[0])
            new_stair_y.append(new_pareto[-1, 1])
            new_stair_x.append(ref_point[0])
            new_stair_y.append(ref_point[1])
            ax_ehvi.fill(new_stair_x, new_stair_y, color="steelblue",
                         alpha=0.12, zorder=1)

        # 제안점 마커
        label_str = f"제안 {rank_i+1} (EHVI={float(row_i['EHVI']):.4f})" if rank_i == 0 else None
        ax_ehvi.scatter(tc_new, el_new, c="steelblue", s=200, zorder=6,
                        edgecolors="k", linewidths=1.0, marker="*",
                        label=label_str)
        # 불확실성 타원
        ell = matplotlib.patches.Ellipse(
            (tc_new, el_new), width=2 * tc_std, height=2 * el_std,
            color="steelblue", alpha=0.15, zorder=4)
        ax_ehvi.add_patch(ell)
        # 순위 텍스트
        ax_ehvi.annotate(f"{rank_i+1}", (tc_new, el_new),
                         textcoords="offset points", xytext=(8, 8),
                         fontsize=10, fontweight="bold", color="steelblue")

    # 범례에 HV 개선 영역 추가
    from matplotlib.patches import Patch
    _hv_patch = Patch(facecolor="steelblue", alpha=0.2,
                      label="Hypervolume Improvement")
    handles, labels = ax_ehvi.get_legend_handles_labels()
    handles.append(_hv_patch)

    ax_ehvi.set_xlabel("예측 열전도도  TC  (W/m·K)", fontsize=12)
    ax_ehvi.set_ylabel("예측 연신율  EL  (%)", fontsize=12)
    ax_ehvi.set_title(
        "EHVI  ─  파레토 프론트  &  다음 실험 제안\n"
        f"현재 HV = {current_hv:.1f}  |  제안점 {len(df_ehvi_unique)}개",
        fontsize=13, fontweight="bold")
    ax_ehvi.legend(handles=handles, fontsize=9, loc="lower right", framealpha=0.9)
    ax_ehvi.grid(True, alpha=0.25, linestyle=":")
    fig_ehvi.tight_layout()

    out_ehvi_png = os.path.join(task_dir, "ehvi_pareto_improvement.png")
    fig_ehvi.savefig(out_ehvi_png, dpi=150, bbox_inches="tight")
    plt.close(fig_ehvi)

    return df_pareto, df_ehvi_unique

# ===========================================================================
# 태스크 A: 데이터 범위 내 탐색  /  태스크 B: 확장 범위 탐색
# ===========================================================================
task_a_dir = _make_output_dir("_in_range")
task_b_dir = _make_output_dir("_out_range")

df_pareto_a, df_ehvi_a = run_task(
    "A. 데이터 범위 내 탐색 (보간, 높은 신뢰도)",
    BOUNDS_NARROW, task_a_dir)

df_pareto_b, df_ehvi_b = run_task(
    "B. 확장 범위 탐색 (외삽 포함, 탐색적)",
    BOUNDS_WIDE, task_b_dir)

# ── out_range 결과가 in_range보다 나쁘면 in_range 해를 병합 ──────────
# out_range ⊃ in_range이므로, in_range에서 찾은 해는 out_range에서도 유효
if len(df_ehvi_a) > 0 and len(df_ehvi_b) > 0:
    merged = pd.concat([df_ehvi_b, df_ehvi_a], ignore_index=True)
    merged = (merged
        .drop_duplicates(subset=list(X_COLS), keep="first")
        .sort_values("EHVI", ascending=False)
        .head(5)
        .reset_index(drop=True))
    merged["batch_order"] = range(1, len(merged) + 1)
    if float(merged["EHVI"].iloc[0]) > float(df_ehvi_b["EHVI"].iloc[0]):
        print("\n[out_range에 in_range 최적해 병합 ─ EHVI 개선]")
        df_ehvi_b = merged
        ehvi_merged_csv = os.path.join(task_b_dir, "next_experiments_ehvi.csv")
        df_ehvi_b.to_csv(ehvi_merged_csv, index=False, encoding="utf-8-sig")
        print(f"  ✓ 병합된 EHVI 제안 재저장 → next_experiments_ehvi.csv")

# 이후 시각화/요약에서 사용할 관측 파레토 (태스크 공통)
bounds = BOUNDS_NARROW
df_pareto = df_pareto_a
# 관측 파레토 중간점 (TC·EL 균형)
bal = df_pareto.iloc[len(df_pareto) // 2]
x_bal = np.array([float(bal[c]) for c in X_COLS])
tc_mb, tc_sb, el_mb, el_sb, ys_mb, ys_sb, uts_mb, uts_sb = predict_at(x_bal)

# ── 설정 파일 저장 ──────────────────────────────────────────────────────
config_lines = [
    "=" * 70,
    "실험 설정 (Experiment Configuration)",
    "=" * 70,
    f"실행 시각        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"입력 CSV         : {CSV_PATH}",
    f"학습 데이터 수   : {len(df_train)}",
    f"랜덤 시드        : {RANDOM_SEED}",
    "",
    "── GP 서로게이트 모델 ──",
    f"초기 커널         : {KERNEL}",
    f"n_restarts_optimizer : 10",
    f"normalize_y      : True",
    f"TC  최적 커널    : {gp_tc.kernel_}",
    f"EL  최적 커널    : {gp_el.kernel_}",
    f"YS  최적 커널    : {gp_ys.kernel_}",
    f"UTS 최적 커널    : {gp_uts.kernel_}",
    f"TC  R²           : {r2_tc:.4f}",
    f"EL  R²           : {r2_el:.4f}",
    f"YS  R²           : {r2_ys:.4f}",
    f"UTS R²           : {r2_uts:.4f}",
    f"TC  LML          : {gp_tc.log_marginal_likelihood_value_:.4f}",
    f"EL  LML          : {gp_el.log_marginal_likelihood_value_:.4f}",
    f"YS  LML          : {gp_ys.log_marginal_likelihood_value_:.4f}",
    f"UTS LML          : {gp_uts.log_marginal_likelihood_value_:.4f}",
    "",
    "── DE 최적화 설정 ──",
    f"n_seeds          : 8",
    f"maxiter          : 500",
    f"tol              : 1e-8",
    f"mutation         : (0.5, 1.5)",
    f"recombination    : 0.9",
    f"popsize          : 25",
    "",
    "── 탐색 변수 ──",
    f"O (고정)         : {O_FIXED}",
    f"Ti               : 100 - (O + Al + Sn + Zr + Nb)",
    "",
    "  [A] 데이터 범위 내:",
]
for c, b in zip(DE_COLS, BOUNDS_NARROW):
    config_lines.append(f"    {c:22s}: [{b[0]:.4f}, {b[1]:.4f}]")
config_lines.append("")
config_lines.append("  [B] 확장 범위:")
for c, b in zip(DE_COLS, BOUNDS_WIDE):
    config_lines.append(f"    {c:22s}: [{b[0]:.4f}, {b[1]:.4f}]")
config_lines += [
    "",
    "── 파레토 프론트 ──",
    f"가중치 수 (N_W)  : {N_W}",
    f"가중치 범위      : w_TC = 0.0 ~ 1.0 (간격 {1.0/(N_W-1):.2f})",
    "",
    "── 제약 조건 ──",
    "UTS/YS 비율      : 1.2 ~ 1.5",
    "UTS 하한 (25°C)  : >= 500 MPa",
    "UTS 하한 (300°C+): >= 350 MPa",
    "=" * 70,
]
config_path = os.path.join(OUTPUT_DIR, "experiment_config.txt")
with open(config_path, "w", encoding="utf-8") as f:
    f.write("\n".join(config_lines) + "\n")
print(f"  ✓ 설정 파일 저장 → experiment_config.txt")

# ===========================================================================
# 6. 시각화  ─  5-panel figure
# ===========================================================================
print("\n[결과 시각화 중...]")

fig = plt.figure(figsize=(17, 12))
gs  = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)  # 5 panels (1,2 빈칸)

# ── (1) GP 예측 vs 실제: 열전도도 ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
mn1, mx1 = float(y_tc.min()) - 0.05, float(y_tc.max()) + 0.05
ax1.scatter(y_tc, yp_tc, c="steelblue", alpha=0.75, s=45,
            edgecolors="w", linewidths=0.3, zorder=3)
ax1.plot([mn1, mx1], [mn1, mx1], "r--", lw=1.5, label="이상 직선")
ax1.set_xlabel("실제 열전도도  (W/m·K)", fontsize=10)
ax1.set_ylabel("GP 예측값", fontsize=10)
ax1.set_title(f"GP 적합도 : 열전도도  (R²={r2_tc:.3f})", fontsize=11, fontweight="bold")
ax1.legend(fontsize=8)

# ── (2) GP 예측 vs 실제: 연신율 ────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
mn2, mx2 = y_el.min() - 1, y_el.max() + 1
ax2.scatter(y_el, yp_el, c="darkorange", alpha=0.75, s=45,
            edgecolors="w", linewidths=0.3, zorder=3)
ax2.plot([mn2, mx2], [mn2, mx2], "r--", lw=1.5, label="이상 직선")
ax2.set_xlabel("실제 연신율  (%)", fontsize=10)
ax2.set_ylabel("GP 예측값", fontsize=10)
ax2.set_title(f"GP 적합도 : 연신율  (R²={r2_el:.3f})", fontsize=11, fontweight="bold")
ax2.legend(fontsize=8)

# ── (3) 관측 데이터 파레토 프론트 ─────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.scatter(y_tc_common, y_el_common, c="lightgray", s=18, alpha=0.5,
            zorder=1, label="관측 데이터")
_pf_tc = df_pareto[Y1_COL].values
_pf_el = df_pareto[Y2_COL].values
ax3.scatter(_pf_tc, _pf_el, c="orange", s=100, zorder=3,
            edgecolors="k", linewidths=0.8, marker="D",
            label=f"파레토 프론트 ({len(df_pareto)}개)")
ax3.plot(_pf_tc, _pf_el, "k-", lw=0.8, alpha=0.35)
ax3.set_xlabel("열전도도  TC  (W/m·K)", fontsize=10)
ax3.set_ylabel("연신율  EL  (%)", fontsize=10)
ax3.set_title("관측 데이터 파레토 프론트", fontsize=11, fontweight="bold")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.25, linestyle=":")

# ── (4) 균형 최적 설계 조건 막대그래프 ────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
plot_vars = ["Sn", "Zr", "Nb", "Reduction ratio", "heat treatment temp"]
xi4 = np.arange(len(plot_vars))
ax4.bar(xi4, [float(bal[c]) for c in plot_vars],
        width=0.5, label="균형 (w=0.5)", color="mediumseagreen", alpha=0.85)
ax4.set_xticks(xi4)
ax4.set_xticklabels(plot_vars, rotation=15, fontsize=9)
ax4.set_ylabel("최적 설계값", fontsize=10)
ax4.set_title("균형 최적 설계 조건", fontsize=11, fontweight="bold")
ax4.legend(fontsize=8)

# ── (5) GP 예측 불확실성 분포 ──────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 1])
_, tc_std_all = gp_tc.predict(X_tc_sc, return_std=True)
_, el_std_all = gp_el.predict(X_el_sc, return_std=True)
# 길이가 다를 수 있으므로 공통 데이터에서 예측
_tc_std_common = gp_tc.predict(X_sc, return_std=True)[1]
_el_std_common = gp_el.predict(X_sc, return_std=True)[1]
sc6 = ax6.scatter(_tc_std_common, _el_std_common,
                  c=df_train[Y2_COL].values, cmap="viridis", alpha=0.65, s=40,
                  edgecolors="w", linewidths=0.2)
plt.colorbar(sc6, ax=ax6, label="연신율  (%)")
ax6.set_xlabel("GP 불확실성 σ  (열전도도)", fontsize=10)
ax6.set_ylabel("GP 불확실성 σ  (연신율)", fontsize=10)
ax6.set_title("GP 예측 불확실성 분포", fontsize=11, fontweight="bold")

fig.suptitle(
    "Ti 합금 공정 최적화  ─  Bayesian Optimization + Gaussian Process",
    fontsize=14, fontweight="bold", y=1.01)

out_png = os.path.join(OUTPUT_DIR, "bayesian_optimization_results.png")
fig.savefig(out_png, dpi=150, bbox_inches="tight")
plt.close(fig)

# ===========================================================================
# GP Mean ± Variance 1D slice 플롯
# ===========================================================================
print("\n[GP Mean ± Variance 플롯 생성 중...]")

# 기준점: 학습 데이터의 중앙값
x_median = np.median(X_raw, axis=0)  # (9,)

slice_vars = ["Al", "Sn", "Zr", "Nb", "Reduction ratio", "heat treatment temp"]
gp_targets = [
    ("TC", gp_tc, X_tc, y_tc, "W/m·K", "steelblue"),
    ("EL", gp_el, X_el, y_el, "%",     "darkorange"),
]

for target_name, gp_model, X_gp, y_obs, unit, color in gp_targets:
    n_vars = len(slice_vars)
    ncols = 3
    nrows = (n_vars + ncols - 1) // ncols
    fig_gp, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for i, var in enumerate(slice_vars):
        ax = axes[i]
        var_idx = X_COLS.index(var)

        # 해당 변수만 변화, 나머지는 중앙값 고정
        lo, hi = float(df_train[var].min()), float(df_train[var].max())
        x_grid = np.linspace(lo, hi, 200)
        X_slice = np.tile(x_median, (200, 1))
        X_slice[:, var_idx] = x_grid

        X_slice_sc = scaler.transform(X_slice)
        y_mean, y_std = gp_model.predict(X_slice_sc, return_std=True)

        # mean ± 2σ
        ax.plot(x_grid, y_mean, color=color, lw=2.0, label="GP mean")
        ax.fill_between(x_grid, y_mean - 2 * y_std, y_mean + 2 * y_std,
                         color=color, alpha=0.15, label="±2σ")
        # 학습 데이터 산점도
        ax.scatter(X_gp[:, var_idx], y_obs, c="gray", s=15, alpha=0.5,
                   zorder=5, label="데이터")
        ax.set_xlabel(var, fontsize=10)
        ax.set_ylabel(f"{target_name} ({unit})", fontsize=10)
        ax.set_title(f"{target_name} vs {var}", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.2, linestyle=":")

    # 빈 subplot 숨기기
    for j in range(n_vars, len(axes)):
        axes[j].set_visible(False)

    fig_gp.suptitle(
        f"GP Mean ± Variance  ─  {target_name} ({unit})\n"
        f"(나머지 변수 = 학습 데이터 중앙값 고정)",
        fontsize=13, fontweight="bold", y=1.02)
    fig_gp.tight_layout()
    out_gp = os.path.join(OUTPUT_DIR, f"gp_mean_variance_{target_name}.png")
    fig_gp.savefig(out_gp, dpi=150, bbox_inches="tight")
    plt.close(fig_gp)
    print(f"  ✓ GP Mean ± Variance 저장 → gp_mean_variance_{target_name}.png")

# ===========================================================================
# 최종 요약 출력
# ===========================================================================
print("\n" + "=" * 70)
print("최적화 결과 요약")
print("=" * 70)

summary_data = []
for label, x_s, tc_m_s, tc_s_s, el_m_s, el_s_s, ys_m_s, ys_s_s, uts_m_s, uts_s_s in [
    ("균형 (w=0.5)", x_bal, tc_mb, tc_sb, el_mb, el_sb, ys_mb, ys_sb, uts_mb, uts_sb),
]:
    row = {"최적화 목표": label,
           "TC_pred (W/m·K)": round(tc_m_s, 4),
           "TC_std":          round(tc_s_s, 4),
           "EL_pred (%)":     round(el_m_s, 4),
           "EL_std":          round(el_s_s, 4),
           "YS_pred (MPa)":   round(ys_m_s, 4),
           "YS_std":          round(ys_s_s, 4),
           "UTS_pred (MPa)":  round(uts_m_s, 4),
           "UTS_std":         round(uts_s_s, 4),
           "UTS/YS":          round(uts_m_s / max(ys_m_s, 1e-8), 4)}
    for c, v in zip(X_COLS, x_s):
        row[c] = round(float(v), 4)
    summary_data.append(row)

df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))

summary_csv = os.path.join(OUTPUT_DIR, "optimal_design_summary.csv")
df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

print(f"\n저장 디렉토리:")
print(f"  공통       : {OUTPUT_DIR}")
print(f"  in_range   : {task_a_dir}")
print(f"  out_range  : {task_b_dir}")
print(f"\n저장된 파일")
print(f"  [공통]")
print(f"    run_log.txt / experiment_config.txt / optimal_design_summary.csv")
print(f"    bayesian_optimization_results.png / gp_mean_variance_*.png")
print(f"  [in_range / out_range]  (각각 동일 구조)")
print(f"    pareto_optimal_solutions.csv / pareto_search_progress.png")
print(f"    de_convergence/ / next_experiments_ehvi.csv / ehvi_pareto_improvement.png")
print("=" * 70)

# ── 실행 시간 출력 ──────────────────────────────────────────────────────
_elapsed = time.time() - _T_START
_mins, _secs = divmod(_elapsed, 60)
print(f"\n[실행 완료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
print(f"[총 실행 시간: {int(_mins)}분 {_secs:.1f}초]")
