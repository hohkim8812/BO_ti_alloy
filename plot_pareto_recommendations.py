"""
===========================================================================
Pareto Front + 추천 조성 상세 시각화
 ─ pareto_optimal_solutions.csv & optimal_design_summary.csv 로드
===========================================================================
레이아웃 (3-row)
  Row 1 (full) : 메인 파레토 프론트  (TC vs EL 공간)
  Row 2 left   : 합금 조성 비교  (Sn, Zr, Nb – Ti/O/Al 고정이므로 생략)
  Row 2 center : 공정 조건 비교  (Reduction ratio, Temperature)
  Row 2 right  : 3후보 TC / EL 성능 비교 막대그래프
  Row 3 (full) : 레이더 차트 (조성 + 공정 정규화 비교)
===========================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

warnings.filterwarnings("ignore")

matplotlib.rcParams["font.family"] = "AppleGothic"
matplotlib.rcParams["axes.unicode_minus"] = False

# ───────────────────────────────────────────────────────────────────────────
# 0. 경로 설정
# ───────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PARETO_CSV   = os.path.join(SCRIPT_DIR, "pareto_optimal_solutions.csv")
SUMMARY_CSV  = os.path.join(SCRIPT_DIR, "optimal_design_summary.csv")
OBS_CSV      = os.path.join(SCRIPT_DIR, "공정데이터_열전도도예측결과,연신율.csv")

# ───────────────────────────────────────────────────────────────────────────
# 1. 데이터 로드
# ───────────────────────────────────────────────────────────────────────────
df_pareto  = pd.read_csv(PARETO_CSV)
df_summary = pd.read_csv(SUMMARY_CSV)
df_obs_all = pd.read_csv(OBS_CSV)
df_obs     = df_obs_all.copy()     # 모든 데이터 사용 (as-cast 포함)

# 추천 3개 행 (순서: TC 최대화 / EL 최대화 / 균형)
cand_tc  = df_summary.iloc[0]
cand_el  = df_summary.iloc[1]
cand_bal = df_summary.iloc[2]

# 컬럼 이름 리매핑 (summary CSV)
TC_COL = "TC_pred (W/m·K)"
EL_COL = "EL_pred (%)"

# 후보 색상 / 마커 정의
STYLE = {
    "TC 최대화":     dict(color="#E84545", marker="D", msize=160, label="TC 최대화\n추천 조성"),
    "EL 최대화":     dict(color="#3D5AFE", marker="^", msize=200, label="EL 최대화\n추천 조성"),
    "균형 (w=0.5)":  dict(color="#FFC400", marker="*", msize=340, label="균형 최적점\n(w=0.5)"),
}

CANDS = [
    ("TC 최대화",    cand_tc),
    ("EL 최대화",    cand_el),
    ("균형 (w=0.5)", cand_bal),
]

# ───────────────────────────────────────────────────────────────────────────
# 2. Figure 레이아웃
# ───────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 18))
gs  = GridSpec(
    3, 3,
    figure=fig,
    height_ratios=[1.7, 1.0, 1.0],
    hspace=0.52, wspace=0.38,
)

ax_main  = fig.add_subplot(gs[0, :])          # 메인 파레토 (full width)
ax_comp  = fig.add_subplot(gs[1, 0])          # 합금 조성 비교
ax_proc  = fig.add_subplot(gs[1, 1])          # 공정 조건 비교
ax_perf  = fig.add_subplot(gs[1, 2])          # 성능 비교
ax_radar = fig.add_subplot(gs[2, :],          # 레이더 차트
                           projection="polar")

# ───────────────────────────────────────────────────────────────────────────
# 3. (메인) 파레토 프론트 + 추천 조성
# ───────────────────────────────────────────────────────────────────────────
ax = ax_main

# 관측 데이터 (배경)
ax.scatter(
    df_obs["Predicted Thermal Conductivity (W/m·K)"],
    df_obs["Elongation"],
    c="lightgray", s=28, alpha=0.55, zorder=1,
    label="관측 데이터 (학습용)"
)

# 파레토 프론트 라인 + 컬러 그라디언트 점
sc = ax.scatter(
    df_pareto["TC_pred"], df_pareto["EL_pred"],
    c=df_pareto["w_TC"], cmap="RdYlBu_r",
    vmin=0, vmax=1,
    s=80, zorder=3, edgecolors="white", linewidths=0.5,
)
ax.plot(
    df_pareto["TC_pred"], df_pareto["EL_pred"],
    color="gray", lw=1.2, alpha=0.45, zorder=2,
    linestyle="--",
)

# 컬러바
cbar = plt.colorbar(sc, ax=ax, pad=0.01, fraction=0.022, shrink=0.9)
cbar.set_label("가중치  w_TC  (0 = EL 중시  →  1 = TC 중시)", fontsize=10)
cbar.ax.tick_params(labelsize=9)

# 불확실성 타원 (±1σ, 가로=TC_std, 세로=EL_std) ─ 추천점 3개만
for label, row in CANDS:
    st = STYLE[label]
    tc_m  = float(row[TC_COL])
    el_m  = float(row[EL_COL])
    tc_s  = float(row["TC_std"])
    el_s  = float(row["EL_std"])

    ell = matplotlib.patches.Ellipse(
        (tc_m, el_m),
        width=2 * tc_s, height=2 * el_s,
        color=st["color"], alpha=0.15, zorder=4,
    )
    ax.add_patch(ell)

# 추천 조성 강조 마커 + 주석
ANNOT_OFFSET = {
    "TC 최대화":    (+0.0,  +1.8),
    "EL 최대화":    (-0.15, +1.2),
    "균형 (w=0.5)": (+0.05, -2.2),
}

for label, row in CANDS:
    st    = STYLE[label]
    tc_m  = float(row[TC_COL])
    el_m  = float(row[EL_COL])
    tc_s  = float(row["TC_std"])
    el_s  = float(row["EL_std"])
    dx, dy = ANNOT_OFFSET[label]

    # 마커
    ax.scatter(
        tc_m, el_m,
        s=st["msize"], c=st["color"],
        marker=st["marker"],
        edgecolors="white", linewidths=1.0,
        zorder=6,
    )

    # 주석 텍스트 박스
    bbox_props = dict(
        boxstyle="round,pad=0.35",
        facecolor=st["color"],
        alpha=0.88,
        edgecolor="white",
        linewidth=1.2,
    )
    nb  = float(row["Nb"])
    sn  = float(row["Sn"])
    zr  = float(row["Zr"])
    rr  = float(row["Reduction ratio"])
    tmp = float(row["Temperature"])

    ann_text = (
        f"{label}\n"
        f"TC = {tc_m:.3f} ± {tc_s:.3f} W/m·K\n"
        f"EL = {el_m:.2f} ± {el_s:.2f} %\n"
        f"Sn={sn:.2f}  Zr={zr:.1f}  Nb={nb:.1f}\n"
        f"Reduc.={rr:.0f}%   Temp.={tmp:.0f}°C"
    )
    ax.annotate(
        ann_text,
        xy=(tc_m, el_m),
        xytext=(tc_m + dx, el_m + dy),
        fontsize=8.5,
        color="white",
        fontweight="bold",
        bbox=bbox_props,
        arrowprops=dict(
            arrowstyle="-|>",
            color=st["color"],
            lw=1.4,
            connectionstyle="arc3,rad=0.15",
        ),
        zorder=7,
    )

# 축 꾸미기
ax.set_xlabel("예측 열전도도  TC  (W/m·K)", fontsize=12, labelpad=6)
ax.set_ylabel("예측 연신율  EL  (%)", fontsize=12, labelpad=6)
ax.set_title(
    "Pareto Front  &  추천 조성  ─  Ti 합금 다목적 최적화\n"
    "(Gaussian Process Surrogate  +  Weighted-Sum Scalarization)",
    fontsize=13, fontweight="bold", pad=12
)

# 범례
legend_handles = [
    Line2D([0], [0], marker="o", color="w",
           markerfacecolor="lightgray", markeredgecolor="gray",
           markersize=8, label="관측 데이터"),
    Line2D([0], [0], marker="o", color="w",
           markerfacecolor="steelblue", markersize=8,
           label="파레토 프론트 해"),
]
for label, row in CANDS:
    st = STYLE[label]
    legend_handles.append(
        Line2D([0], [0], marker=st["marker"], color="w",
               markerfacecolor=st["color"],
               markersize=10 if st["marker"] != "*" else 14,
               label=st["label"].replace("\n", " "))
    )
ax.legend(handles=legend_handles, fontsize=9, loc="lower right",
          framealpha=0.9, edgecolor="gray")
ax.grid(True, alpha=0.25, linestyle=":")

# ───────────────────────────────────────────────────────────────────────────
# 4. (하단 좌) 합금 조성 비교 막대그래프
# ───────────────────────────────────────────────────────────────────────────
ax = ax_comp

comp_vars  = ["Sn", "Zr", "Nb"]
comp_units = ["wt%", "wt%", "wt%"]
n_c   = len(comp_vars)
xi_c  = np.arange(n_c)
bw    = 0.26

colors_cand = [STYLE[lb]["color"] for lb, _ in CANDS]
labels_cand = ["TC 최대화", "EL 최대화", "균형 (w=0.5)"]

for i, (label, row) in enumerate(CANDS):
    vals = [float(row[v]) for v in comp_vars]
    bars = ax.bar(xi_c + (i - 1) * bw, vals,
                  width=bw, color=STYLE[label]["color"],
                  alpha=0.88, edgecolor="white", linewidth=0.6,
                  label=label)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.2f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold"
        )

ax.set_xticks(xi_c)
ax.set_xticklabels(comp_vars, fontsize=10)
ax.set_ylabel("함량  (wt%)", fontsize=10)
ax.set_title("합금 조성 비교\n(Ti·O·Al 고정)", fontsize=11, fontweight="bold")
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3, linestyle=":")
ax.set_ylim(0, max(float(df_summary[c].max()) for c in comp_vars) * 1.35)

# 고정 조성 표기
fixed_text = "Ti=94.82  O=0.18  Al=2.0  (wt%, 고정)"
ax.text(0.5, -0.22, fixed_text, transform=ax.transAxes,
        ha="center", fontsize=8, color="gray", style="italic")

# ───────────────────────────────────────────────────────────────────────────
# 5. (하단 중) 공정 조건 비교
# ───────────────────────────────────────────────────────────────────────────
ax = ax_proc

proc_vars = ["Reduction ratio", "Temperature"]
proc_display = ["Reduction\nratio (%)", "Temperature\n(°C)"]
xi_p = np.arange(len(proc_vars))
bw_p = 0.26

for i, (label, row) in enumerate(CANDS):
    vals = [float(row[v]) for v in proc_vars]
    bars = ax.bar(xi_p + (i - 1) * bw_p, vals,
                  width=bw_p, color=STYLE[label]["color"],
                  alpha=0.88, edgecolor="white", linewidth=0.6,
                  label=label)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{val:.0f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold"
        )

ax.set_xticks(xi_p)
ax.set_xticklabels(proc_display, fontsize=9.5)
ax.set_ylabel("공정 조건값", fontsize=10)
ax.set_title("공정 조건 비교\n(압하율 & 소둔온도)", fontsize=11, fontweight="bold")
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="y", alpha=0.3, linestyle=":")
ax.set_ylim(0, 850)

# ───────────────────────────────────────────────────────────────────────────
# 6. (하단 우) TC / EL 성능 비교 (에러바 포함)
# ───────────────────────────────────────────────────────────────────────────
ax = ax_perf

perf_vars   = ["TC_pred (W/m·K)", "EL_pred (%)"]
perf_std    = ["TC_std", "EL_std"]
perf_disp   = ["Thermal Conductivity\n(W/m·K)", "Elongation\n(%)"]

# 두 Y축이 스케일 다르므로 그룹 나눠서 각각 표시
n_row = len(CANDS)
y_pos = np.arange(n_row)

# 좌축 : TC
ax_tc = ax
# 우축 : EL
ax_el = ax.twiny()

bh = 0.35
tc_vals = [float(row[TC_COL]) for _, row in CANDS]
tc_stds = [float(row["TC_std"]) for _, row in CANDS]
el_vals = [float(row[EL_COL]) for _, row in CANDS]
el_stds = [float(row["EL_std"]) for _, row in CANDS]
clrs    = [STYLE[lb]["color"] for lb, _ in CANDS]
names   = [lb for lb, _ in CANDS]

# TC 수평 막대
ax_tc.barh(y_pos + bh / 2, tc_vals, xerr=tc_stds,
           height=bh, color=clrs, alpha=0.80,
           edgecolor="white", linewidth=0.5,
           capsize=4)
for i, (v, s) in enumerate(zip(tc_vals, tc_stds)):
    ax_tc.text(v + s + 0.02, y_pos[i] + bh / 2,
               f"{v:.3f}", va="center", fontsize=8, color=clrs[i], fontweight="bold")

# EL 수평 막대 (해칭 + 투명)
ax_el.barh(y_pos - bh / 2, el_vals, xerr=el_stds,
           height=bh, color=clrs, alpha=0.40,
           edgecolor=clrs, linewidth=1.0, hatch="///",
           capsize=4)
for i, (v, s) in enumerate(zip(el_vals, el_stds)):
    ax_el.text(v + s + 0.5, y_pos[i] - bh / 2,
               f"{v:.1f}%", va="center", fontsize=8, color=clrs[i])

ax_tc.set_yticks(y_pos)
ax_tc.set_yticklabels(names, fontsize=9)
ax_tc.set_xlabel("열전도도  TC  (W/m·K)", fontsize=9, color="dimgray")
ax_el.set_xlabel("연신율  EL  (%)", fontsize=9, color="dimgray")
ax_tc.set_title("목적 함수 성능 비교\n(실선=TC, 빗금=EL, 에러바=±1σ)",
                fontsize=11, fontweight="bold")
ax_tc.grid(axis="x", alpha=0.25, linestyle=":")

# ───────────────────────────────────────────────────────────────────────────
# 7. (하단 전체) 레이더 차트
# ───────────────────────────────────────────────────────────────────────────
ax = ax_radar

# 레이더 축: 6개 설계 변수 (정규화 후 비교)
radar_vars = ["Sn", "Zr", "Nb", "Reduction ratio", "Temperature",
              "TC_pred (W/m·K)", "EL_pred (%)"]
radar_disp = ["Sn (wt%)", "Zr (wt%)", "Nb (wt%)", "Reduction\nratio (%)",
              "Temp. (°C)", "TC\n(W/m·K)", "EL (%)"]

# 정규화 기준: 전체 파레토 최솟값~최댓값 (+ obs 데이터)
def norm_val(val, col):
    """0~1 정규화"""
    if col in df_obs.columns:
        lo = min(df_pareto[col].min() if col in df_pareto.columns else val,
                 df_obs[col].min())
        hi = max(df_pareto[col].max() if col in df_pareto.columns else val,
                 df_obs[col].max())
    else:
        lo = df_summary[col].min()
        hi = df_summary[col].max()
    return (val - lo) / (hi - lo + 1e-9)

# summary CSV 컬럼과 radar_vars 대응
radar_col_map = {
    "Sn": "Sn", "Zr": "Zr", "Nb": "Nb",
    "Reduction ratio": "Reduction ratio",
    "Temperature": "Temperature",
    "TC_pred (W/m·K)": TC_COL,
    "EL_pred (%)": EL_COL,
}

N_r  = len(radar_vars)
ang  = np.linspace(0, 2 * np.pi, N_r, endpoint=False).tolist()
ang += ang[:1]   # 닫기

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(radar_disp, fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="gray")
ax.yaxis.set_tick_params(labelsize=7)
ax.grid(color="gray", linestyle=":", linewidth=0.6, alpha=0.5)

for label, row in CANDS:
    st = STYLE[label]
    vals_n = []
    for rv in radar_vars:
        col = radar_col_map[rv]
        # obs 컬럼 이름 맞추기
        obs_col = "Predicted Thermal Conductivity (W/m·K)" if rv == "TC_pred (W/m·K)" \
                  else ("Elongation" if rv == "EL_pred (%)" else rv)
        lo = df_obs[obs_col].min() if obs_col in df_obs.columns \
             else float(df_summary[col].min())
        hi = df_obs[obs_col].max() if obs_col in df_obs.columns \
             else float(df_summary[col].max())
        v  = float(row[col])
        vals_n.append((v - lo) / (hi - lo + 1e-9))
    vals_n += vals_n[:1]

    ax.plot(ang, vals_n,
            color=st["color"], lw=2.0, linestyle="-",
            marker="o", markersize=5,
            label=st["label"].replace("\n", " "))
    ax.fill(ang, vals_n, color=st["color"], alpha=0.13)

ax.set_title(
    "설계 변수  &  성능 레이더 차트  (0~1 정규화)\n"
    "── 면적이 클수록 복합 성능이 우수",
    fontsize=11, fontweight="bold", pad=20
)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

# ───────────────────────────────────────────────────────────────────────────
# 8. 전체 제목 & 저장
# ───────────────────────────────────────────────────────────────────────────
fig.suptitle(
    "Ti 합금 공정 최적화  ─  Pareto Front  &  추천 조성 상세 분석\n"
    "Bayesian Optimization  +  Gaussian Process  (Matérn ν=2.5 Kernel)",
    fontsize=14, fontweight="bold", y=1.005
)

out_path = os.path.join(SCRIPT_DIR, "pareto_recommendations_plot.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
print(f"저장 완료 → pareto_recommendations_plot.png")
plt.show()
