# 서울 상권 데이터로 다음 분기 매출과 상권 변화 예측하기

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/junyeonglee1111/seoul-commercial-area-prediction/blob/main/02_main.ipynb)

기계학습실습 기말 개별 프로젝트 (TODO: 학번, 이름)

## 1. 문제 정의

서울 열린데이터광장의「서울시 상권분석서비스」데이터 5종을 모두 사용해서 이전 분기까지의 정보로 다음 분기를 예측했습니다. 기간은 2021년 1분기부터 2026년 2분기까지 22개 분기이고 업종은 한식음식점과 커피-음료입니다.

| 문제 | 예측할 값 | 종류 | 한 행의 단위 |
|---|---|---|---|
| 1 | 다음 분기 매출 금액 | 회귀 | 분기 × 상권 × 업종 |
| 2 | 다음 분기 상권변화지표 4등급 (HH, HL, LH, LL) | 다중 분류 | 분기 × 상권 |
| 3 | 다음 분기 폐업률이 이번 분기보다 오르는지 | 이진 분류 | 분기 × 상권 × 업종 |

## 2. 실행 방법 (Google Colab)

1. 위의 Open in Colab 배지를 누릅니다. 배지가 안 되면 아래 주소로 `02_main.ipynb`를 엽니다.
   https://colab.research.google.com/github/junyeonglee1111/seoul-commercial-area-prediction/blob/main/02_main.ipynb
2. 메뉴에서 런타임 > 모두 실행을 누릅니다. Google에서 작성하지 않은 노트북이라는 경고가 나오면 계속 실행을 선택합니다.
3. 실행이 끝나면 예측 결과 CSV 3개가 `/content/seoul-commercial-area-prediction/results` 폴더에 저장됩니다.

첫 번째 셀이 저장소를 `/content/seoul-commercial-area-prediction`에 내려받고 그 폴더로 이동한 뒤 CatBoost를 설치합니다. 데이터는 저장소의 `data` 폴더에서 읽으므로 따로 올릴 파일이 없습니다. 로컬 PC에서는 저장소 폴더에서 그대로 실행하면 작동합니다.

```python
import os
# Colab에서만 저장소를 내려받고 그 폴더로 이동
if os.path.exists('/content'):
    %cd /content
    !test -d seoul-commercial-area-prediction || git clone -q https://github.com/junyeonglee1111/seoul-commercial-area-prediction.git
    %cd seoul-commercial-area-prediction
    !pip install -q catboost
os.makedirs('results', exist_ok=True)
```

* 걸리는 시간: CPU 2코어로 제한한 노트북에서 약 6분 소요 (Colab에서는 더 걸릴 수 있음)
* PC에서 확인한 버전: Python 3.10.20, pandas 2.3.3, scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM 4.7.0, CatBoost 1.2.10
* Colab에서 마지막으로 실행한 날: 2026년 12월 TODO일

`FileNotFoundError`가 나면 첫 번째 셀부터 다시 실행해 주세요. `%pwd` 결과가 `/content/seoul-commercial-area-prediction`이어야 합니다.

## 3. 파일 구성

```
seoul-commercial-area-prediction/
├── README.md
├── 01_collect.ipynb     # 원본을 합쳐 data 폴더를 만드는 과정 (실행하지 않아도 됨)
├── 02_main.ipynb        # 데이터 합치기, 전처리, 학습, 예측, 분석
├── data/
│   ├── sales.csv        # 추정 매출
│   ├── stores.csv       # 점포 수, 개업, 폐업
│   ├── areas.csv        # 상권 영역
│   ├── change.csv       # 상권변화지표
│   └── facilities.csv   # 집객시설
└── results/
    ├── ss_sales.csv     # 문제 1 예측 (다음 분기 매출)
    ├── ss_change.csv    # 문제 2 예측 (다음 분기 등급)
    └── ss_closure.csv   # 문제 3 예측 (0 또는 1, 오를 확률)
```

## 4. 데이터

### 4.1 파일

| 파일 | 한 행의 단위 | 합칠 때 쓰는 열 | 내용 | 행 수 | 용량 |
|---|---|---|---|---|---|
| sales.csv | 분기 × 상권 × 업종 | STDR_YYQU_CD, TRDAR_CD, SVC_INDUTY_CD | 매출 금액과 건수, 주중·주말, 시간대, 성별, 연령대별 매출 금액 | 54,747 | 9.9MB |
| stores.csv | 분기 × 상권 × 업종 | STDR_YYQU_CD, TRDAR_CD, SVC_INDUTY_CD | 점포 수, 개업률, 폐업률 | 67,991 | 2.6MB |
| areas.csv | 상권 | TRDAR_CD | 상권 구분, 이름, 좌표, 자치구, 행정동, 면적 | 1,650 | 0.2MB |
| change.csv | 분기 × 상권 | STDR_YYQU_CD, TRDAR_CD | 상권변화지표, 평균 영업 개월 수 | 36,300 | 1.1MB |
| facilities.csv | 분기 × 상권 | STDR_YYQU_CD, TRDAR_CD | 집객시설 수 | 34,716 | 1.9MB |

모두 합쳐 15.7MB이고 인코딩은 UTF-8입니다.

### 4.2 주요 열

열 이름은 서울 열린데이터광장 Open API의 이름을 그대로 사용했습니다.

| 열 | 뜻 |
|---|---|
| STDR_YYQU_CD | 기준 년분기 코드 (예: 20241 = 2024년 1분기) |
| TRDAR_CD | 상권 코드 |
| TRDAR_SE_CD | 상권 구분 (A 골목상권, D 발달상권, R 전통시장, U 관광특구) |
| SVC_INDUTY_CD | 서비스 업종 코드 (CS100001 한식음식점, CS100010 커피-음료) |
| THSMON_SELNG_AMT, THSMON_SELNG_CO | 당월 매출 금액(원), 당월 매출 건수 |
| MDWK_SELNG_AMT, WKEND_SELNG_AMT | 주중, 주말 매출 금액 |
| TMZON_00_06_SELNG_AMT 등 6개 | 시간대별 매출 금액 (00~06, 06~11, 11~14, 14~17, 17~21, 21~24시) |
| ML_SELNG_AMT, FML_SELNG_AMT | 남성, 여성 매출 금액 |
| AGRDE_10_SELNG_AMT 등 6개 | 연령대별 매출 금액 (10대 ~ 60대 이상) |
| SIMILR_INDUTY_STOR_CO, STOR_CO, FRC_STOR_CO | 전체, 일반, 프랜차이즈 점포 수 |
| OPBIZ_RT, OPBIZ_STOR_CO | 개업률(%), 개업 점포 수 |
| CLSBIZ_RT, CLSBIZ_STOR_CO | 폐업률(%), 폐업 점포 수 |
| TRDAR_CHNGE_IX | 상권변화지표 (LL 다이나믹, LH 상권확장, HL 상권축소, HH 정체) |
| OPR_SALE_MT_AVRG, CLS_SALE_MT_AVRG | 상권에서 운영 중인 사업체, 폐업한 사업체의 평균 영업 개월 수 |
| SU_OPR_SALE_MT_AVRG, SU_CLS_SALE_MT_AVRG | 서울 전체에서 운영 중인 사업체, 폐업한 사업체의 평균 영업 개월 수 |
| VIATR_FCLTY_CO | 집객시설 수 (그 밖에 관공서, 은행, 학교, 지하철역 등 시설 종류별 수) |
| XCNTS_VALUE, YDNTS_VALUE | 상권 좌표 (EPSG:5181) |
| SIGNGU_CD_NM, ADSTRD_CD_NM | 자치구, 행정동 이름 |
| RELM_AR | 영역 면적 |

상권변화지표는 상권 안 사업체의 평균 영업 기간을 서울 평균과 비교해서 나눈 등급입니다. 앞 글자는 운영 중인 사업체, 뒤 글자는 폐업한 사업체이고 서울 평균보다 길면 H, 짧으면 L입니다.

### 4.3 참고할 점

* 2024년부터 상권분석서비스의 공간 단위가 표준단위구역으로 바뀌어 원본은 2021년 이후 자료만 제공합니다.
* 매출은 카드사 승인 금액을 보정한 추정치입니다. 점포가 2개 이하인 곳은 매출이 공개되지 않습니다.
* 집객시설은 1년에 한 번 갱신한다고 되어 있지만 받은 자료에서는 22개 분기의 값이 모두 같았습니다. 상권 72개는 집객시설 자료가 없습니다.
* 개업률과 폐업률은 정수로 반올림된 값이고 점포가 적은 곳은 폐업률이 100%를 넘기도 합니다.

## 5. 원본 내려받기와 가공 (01_collect.ipynb)

원본은 서울 열린데이터광장에서 2026년 11월에 내려받았습니다. 가공한 결과가 `data` 폴더에 있습니다. 다시 만들려면 깃허브의 파일을 이용하거나 아래 링크에서 제공하는 파일을 `raw` 폴더에 넣고 `01_collect.ipynb`를 실행하면 됩니다.

| 데이터셋 | 받을 파일 |
|---|---|
| [추정매출-상권](https://data.seoul.go.kr/dataList/OA-15572/S/1/datasetView.do) | 파일내려받기의 2021~2025년 zip, Sheet 탭의 내려받기(CSV) |
| [점포-상권](https://data.seoul.go.kr/dataList/OA-15577/S/1/datasetView.do) | 파일내려받기의 2021~2025년 zip, Sheet 탭의 내려받기(CSV) |
| [영역-상권](https://data.seoul.go.kr/dataList/OA-15560/S/1/datasetView.do) | Sheet 탭의 내려받기(CSV) |
| [상권변화지표-상권](https://data.seoul.go.kr/dataList/OA-15576/S/1/datasetView.do) | Sheet 탭의 내려받기(CSV) |
| [집객시설-상권](https://data.seoul.go.kr/dataList/OA-15580/S/1/datasetView.do) | Sheet 탭의 내려받기(CSV) |

가공하면서 업종 2개만 남기고 요일별 매출과 세부 건수 열은 뺐습니다. 열 이름은 Open API 이름으로 바꿨고 집객시설의 빈 칸은 0으로 보간했습니다.

## 6. 해결 과정

### 데이터 합치기와 변수

상권변화지표에는 모든 분기와 상권이 빠짐없이 있어서 여기에 업종 2개를 붙이고 점포, 매출, 집객시설, 영역을 차례로 합쳤습니다. 입력 변수는 문제 1과 3이 76개, 문제 2가 70개입니다.

* 개수와 매출은 로그로 바꾸고 시간대, 성별, 연령대 매출은 전체 매출에 대한 비율로 바꿈
* 지난 1~4분기의 매출과 폐업률, 직전 분기와 작년 같은 분기 대비 매출 변화
* 업종, 상권 구분, 상권변화지표, 분기는 one-hot encoding

### train/test 분리와 전처리

같은 상권의 앞뒤 분기가 섞이지 않게 시간 순서로 나눴습니다. train은 2022년 1분기 ~ 2025년 1분기, test는 2025년 2분기 ~ 2026년 1분기입니다. 2021년은 지난 분기 값을 만드는 데만 썼습니다.

train을 섞은 다음 중간에 빠진 분기의 매출은 앞뒤 분기로 보간하고 남은 결측치는 train의 중앙값으로 채웠습니다. 정규화에는 StandardScaler를 썼습니다. 매출이 공개되지 않은 행은 문제 1에서만 뺐습니다. 문제 1은 이번 분기 매출을 기준으로 다음 분기 매출을 예측하기 때문입니다. 문제 2와 3에서는 이런 행도 모두 예측했습니다. 매출 금액은 지난 4개 분기 안에 공개된 값이 있으면 가장 최근 값으로 채우고 나머지는 train의 중앙값으로 채웠습니다.

### 모델

KNN, 선형 회귀, 다항 특성, 로지스틱 회귀, 확률적 경사 하강법, 결정 트리, 랜덤 포레스트, 그레이디언트 부스팅, XGBoost, LightGBM, CatBoost를 비교했습니다. 앞 분기로 학습하고 그다음 1년을 검증하는 교차 검증을 두 번 했고 가장 좋은 모델만 그리드 서치로 조정했습니다. 모델을 고를 때 test는 쓰지 않았습니다.

* 문제 1은 금액 대신 이번 분기 대비 변화율(로그)을 예측한 뒤 금액으로 되돌렸습니다.
* 문제 2는 상권변화지표를 정하는 영업 개월 수와 현재 등급을 입력에서 뺐습니다.
* 문제 3은 1이 26%라서 ROC-AUC로 모델을 골랐습니다.

## 7. 결과

| 문제 | 모델 | 평가 지표 | test 결과 | 비교 기준 |
|---|---|---|---|---|
| 1 | 랜덤 포레스트 | MAE / R² | 1.13억 원 / 0.996 | 1.60억 원 / 0.990 (이번 분기 매출 그대로) |
| 2 | XGBoost | 정확도 / macro F1 | 0.874 / 0.860 | 0.951 / 0.945 (현재 등급 유지) |
| 3 | 그레이디언트 부스팅 | ROC-AUC | 0.780 | 0.740 (점포 수와 현재 폐업률만 쓴 로지스틱 회귀) |

문제 1은 이번 분기 매출을 그대로 쓰는 것보다 오차가 29% 작습니다. 같은 모델로 금액을 바로 예측하면 MAE가 1.36억 원이라 변화율로 바꾼 효과가 컸습니다. 2025년 3분기만은 거의 나아지지 않았습니다. 해마다 줄던 3분기 매출이 이때는 거의 줄지 않아서 모델이 실제보다 낮게 예측했습니다.

문제 2는 현재 등급을 그대로 쓰는 것보다 나은 모델을 만들지 못했습니다. 한 분기 사이에 등급이 바뀌는 곳이 5%뿐입니다. 상권의 20%를 학습에서 빼고 그 상권만 채점하면 정확도가 0.449로 떨어집니다. 0.874는 같은 상권을 알아본 덕분에 나온 점수에 가까웠습니다.

문제 3의 예측은 대부분 점포 수와 현재 폐업률에서 나왔습니다. 점포가 많은 곳일수록 다음 분기에 폐업률이 오르는 일이 많았고 매출이나 시설 정보는 거의 도움이 되지 않았습니다.

test가 4개 분기뿐이라 평소와 다른 분기가 하나만 있어도 점수가 크게 달라진다는 한계점이 있었습니다.

## 8. 출처와 이용 조건

* 서울 열린데이터광장, 「서울시 상권분석서비스」 5종 (제공: 서울신용보증재단). 주소는 5장의 표에 있습니다.
* 이용허락범위: 제한 없음 (2026년 11월 확인)
* 이 저장소에 라이선스 파일을 두더라도 `data` 폴더는 원래 출처의 이용 조건을 따릅니다.
