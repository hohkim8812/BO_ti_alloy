# Ti Alloy Process Optimization — Bayesian Optimization + Gaussian Process

Ti 합금의 공정 조건(조성 + 압하율 + 열처리 온도)을 최적화하여 **열전도도(TC)**와 **연신율(EL)**을 동시에 극대화하는 다목적 최적화 파이프라인입니다.

## Overview

| 항목 | 내용 |
|------|------|
| **서로게이트 모델** | Gaussian Process (Matern v=2.5 커널) |
| **최적화 방법** | Bayesian Optimization (Weighted-Sum + Batch EHVI) |
| **전역 탐색** | Differential Evolution (다중 시작점, 8 seeds) |
| **목적 함수** | TC 최대화, EL 최대화 (다목적) |
| **다음 실험 제안** | Batch EHVI (Expected Hypervolume Improvement) |

## Project Structure

```
.
├── bayesian_optimization_gp.py              # 메인 BO + GP 최적화 스크립트
├── 공정데이터_열전도도예측결과,연신율.csv       # 입력 데이터 (150행)
└── experiments/                             # 실행 결과 (날짜별 자동 생성)
    ├── YYYY_MM_DD_expNN/                    # 공통 출력
    │   ├── run_log.txt                      # 실행 로그 (콘솔 출력 전체)
    │   ├── experiment_config.txt            # 실험 설정
    │   ├── optimal_design_summary.csv       # 균형 최적 설계 요약
    │   ├── bayesian_optimization_results.png # GP 적합도 + 파레토 프론트
    │   ├── gp_mean_variance_TC.png          # GP Mean +/- 2sigma (열전도도)
    │   └── gp_mean_variance_EL.png          # GP Mean +/- 2sigma (연신율)
    ├── YYYY_MM_DD_expNN_in_range/           # 데이터 범위 내 탐색
    │   ├── pareto_optimal_solutions.csv     # 파레토 프론트 전체 해
    │   ├── pareto_search_progress.png       # 파레토 탐색 과정 시각화
    │   ├── de_convergence/                  # 각 w별 DE 수렴 과정
    │   ├── next_experiments_ehvi.csv        # 다음 실험 제안 (Batch EHVI)
    │   └── ehvi_pareto_improvement.png      # EHVI 파레토 + HV 개선 시각화
    └── YYYY_MM_DD_expNN_out_range/          # 확장 범위 탐색
        └── (동일 구조)
```

## Input Data

`공정데이터_열전도도예측결과,연신율.csv` — 150개 데이터 포인트

### 설계 변수 (X)
| 변수 | 설명 | 단위 | 비고 |
|------|------|------|------|
| Ti | 티타늄 | wt% | 100 - (O + Al + Sn + Zr + Nb)으로 자동 계산 |
| O | 산소 | wt% | 0.18% 고정 |
| Al, Sn, Zr, Nb | 합금 원소 | wt% | 0.5 단위 이산화 탐색 |
| Reduction ratio | 압하율 | % | 5 단위 이산화, 0 = 미가공 |
| heat treatment temp | 열처리 온도 | C | 10 단위 이산화, 0 = as-cast |
| tensile test temp | 인장시험 온도 | C | 10 단위 이산화 |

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
| gp_tc (열전도도) | 150행 | 조성 + TC만 있는 50행도 포함 (RR=0, test temp=25 채움) |
| gp_el (연신율) | 100행 | EL이 존재하는 행만 |
| gp_ys (항복강도) | 100행 | YS가 존재하는 행만 |
| gp_uts (인장강도) | 100행 | UTS가 존재하는 행만 |

## Constraints

1. **조성 합**: Ti + O + Al + Sn + Zr + Nb = 100 (Ti = 잔량으로 자동 보장)
2. **UTS/YS 비율**: 1.2 <= UTS/YS <= 1.5
3. **UTS 하한**:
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
| **B. out_range** | 데이터 범위 2배 확장 | 외삽 포함, 탐색적 | `expNN_out_range/` |

각 태스크에서 수행하는 것:
1. **파레토 프론트 탐색** (11개 가중치, w=0.0~1.0, 0.1 간격)
2. **Batch EHVI로 다음 실험 5개 제안** (순차적 가상 파레토 업데이트)

## Method

1. **GP 서로게이트 모델 학습**: TC, EL, YS, UTS 각각에 대해 독립 GP 학습 (목적변수별 가용 데이터 최대 활용)
2. **파레토 프론트 탐색**: 가중합 스칼라화 + DE로 GP mean 최적화 (11개 가중치)
3. **Batch EHVI 다음 실험 제안**:
   - 관측 데이터의 파레토 프론트에서 Hypervolume 계산
   - Monte Carlo (128 samples)로 EHVI 추정
   - DE로 EHVI 최대화하는 실험점 제안
   - 제안점을 가상 파레토에 추가 후 다음 제안 (Batch) -> 다양한 조성 확보
4. **제약 조건 적용**: UTS/YS 비율, UTS 하한 제약을 만족하는 해만 탐색

## Requirements

- Python 3.8+
- numpy, pandas, matplotlib, scikit-learn, scipy

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```
