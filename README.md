# Ti Alloy Process Optimization — Bayesian Optimization + Gaussian Process

Ti 합금의 공정 조건(조성 + 압하율 + 열처리 온도)을 최적화하여 **열전도도(TC)**와 **연신율(EL)**을 동시에 극대화하고, **다음 실험 조건을 제안**하는 파이프라인입니다.

## Overview

| 항목 | 내용 |
|------|------|
| **서로게이트 모델** | Gaussian Process (Matern v=2.5 커널) |
| **다음 실험 제안** | Batch EHVI (Expected Hypervolume Improvement) |
| **전역 탐색** | Differential Evolution (다중 시작점, 8 seeds) |
| **목적 함수** | TC 최대화, EL 최대화 (다목적) |
| **파레토 프론트** | 관측 데이터 기반 (비지배 점 추출) |

## Project Structure

```
.
├── bayesian_optimization_gp.py              # 메인 스크립트
├── 공정데이터_열전도도예측결과,연신율.csv       # 입력 데이터 (150행)
└── experiments/                             # 실행 결과 (날짜별 자동 생성)
    ├── YYYY_MM_DD_expNN/                    # 공통 출력
    │   ├── run_log.txt                      # 실행 로그 (콘솔 출력 전체)
    │   ├── experiment_config.txt            # 실험 설정 (GP 커널, DE 파라미터 등)
    │   ├── optimal_design_summary.csv       # 최적 설계 요약
    │   ├── bayesian_optimization_results.png # GP 적합도 + 관측 파레토 프론트
    │   ├── gp_mean_variance_TC.png          # GP Mean +/- 2sigma (열전도도)
    │   └── gp_mean_variance_EL.png          # GP Mean +/- 2sigma (연신율)
    ├── YYYY_MM_DD_expNN_in_range/           # 데이터 범위 내 탐색
    │   ├── observed_pareto_front.csv        # 관측 데이터 파레토 프론트
    │   ├── observed_pareto_front.png        # 관측 파레토 프론트 시각화
    │   ├── next_experiments_ehvi.csv        # 다음 실험 제안 (Batch EHVI)
    │   └── ehvi_pareto_improvement.png      # EHVI + HV 개선 시각화
    └── YYYY_MM_DD_expNN_out_range/          # 확장 범위 탐색
        └── (동일 구조)
```

## Input Data

`공정데이터_열전도도예측결과,연신율.csv` — 150개 데이터 포인트

### 설계 변수 (X)
| 변수 | 설명 | 단위 | 비고 |
|------|------|------|------|
| Ti | 티타늄 | wt% | 100 - (O + Al + Sn + Zr + Nb), 반올림 없음 |
| O | 산소 | wt% | 0.18% 고정 |
| Al, Sn, Zr, Nb | 합금 원소 | wt% | 0.5 단위 이산화 |
| Reduction ratio | 압하율 | % | 5 단위 이산화, 0 = 미가공 |
| heat treatment temp | 열처리 온도 | C | 5 단위 이산화, 결측 = 25 |
| tensile test temp | 인장시험 온도 | C | 25 고정 |

### 목적 함수 (Y)
| 변수 | 설명 | 단위 |
|------|------|------|
| Thermal Conductivity | 열전도도 | W/m K |
| Elongation | 연신율 | % |

### 보조 출력 (제약 조건용)
| 변수 | 설명 | 단위 |
|------|------|------|
| YS | 항복강도 | MPa |
| UTS | 인장강도 | MPa |

## GP 학습 데이터

각 GP는 해당 목적변수가 존재하는 행만 독립적으로 학습합니다:

| GP | 학습 데이터 | 비고 |
|----|-----------|------|
| gp_tc (열전도도) | 150행 | 조성 + TC만 있는 50행도 포함 (RR=0, HT=25, TT=25 채움) |
| gp_el (연신율) | 100행 | EL이 존재하는 행만 |
| gp_ys (항복강도) | 100행 | YS가 존재하는 행만 |
| gp_uts (인장강도) | 100행 | UTS가 존재하는 행만 |

## Constraints

1. **조성 합 = 100%**: Ti = 100 - (O + Al + Sn + Zr + Nb)로 자동 보장
2. **합금 원소 최소 1개**: Al + Sn + Zr + Nb >= 0.5 wt%
3. **UTS/YS 비율**: 1.2 <= UTS/YS <= 1.5
4. **UTS 하한**:
   - 25C (상온): UTS >= 500 MPa
   - 300C 이상: UTS >= 350 MPa

## Usage

```bash
# 기본 실행
python bayesian_optimization_gp.py

# CSV 직접 지정
python bayesian_optimization_gp.py --csv path/to/data.csv
```

## 두 가지 탐색 태스크

| 태스크 | 탐색 범위 | 목적 | 출력 폴더 |
|--------|----------|------|-----------|
| **A. in_range** | 데이터 범위 내 | 보간, 높은 신뢰도 | `expNN_in_range/` |
| **B. out_range** | 데이터 범위 포함 + 확장 | 외삽 포함, 탐색적 | `expNN_out_range/` |

- out_range는 in_range를 완전히 포함 (EHVI >= in_range 보장)
- out_range의 EHVI가 in_range보다 낮으면 in_range 결과를 자동 병합

## Method

1. **GP 서로게이트 모델 학습**: TC, EL, YS, UTS 각각에 대해 독립 GP 학습 (목적변수별 가용 데이터 최대 활용)
2. **관측 데이터 파레토 프론트**: 실험 데이터에서 비지배 점 추출 + Hypervolume 계산
3. **Batch EHVI 다음 실험 제안**:
   - GP posterior (mean + sigma)에서 Monte Carlo 샘플링 (256 samples)
   - 각 샘플이 파레토 프론트의 hypervolume을 얼마나 늘리는지 계산
   - DE로 EHVI를 최대화하는 실험 조건 탐색
   - 제안점을 가상 파레토에 추가 + 이미 제안한 점 제외 -> 다양한 조성 확보 (Batch)
4. **제약 조건**: 조성 합, 합금 원소 최소 1개, UTS/YS 비율, UTS 하한

## 이산화 (Discretization)

DE가 연속값을 탐색한 후, 실험 가능한 단위로 반올림합니다:
- 합금 조성 (Al, Sn, Zr, Nb): **0.5 wt% 단위** (사사오입)
- Ti: 반올림 없음 (잔량 = 100 - 나머지 합)
- Reduction ratio: **5% 단위**
- heat treatment temp: **5C 단위**
- O: 0.18% 고정, tensile test temp: 25C 고정

## Requirements

- Python 3.8+
- numpy, pandas, matplotlib, scikit-learn, scipy

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```
# BO_ti_alloy
