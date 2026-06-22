# 🤖 AIoT Forecasting Model — Lab 4

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML_Models-orange?logo=scikit-learn)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-red?logo=pytorch)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![UCI](https://img.shields.io/badge/Dataset-UCI_ML_Repository-green)

**Dự báo tiêu thụ điện & nồng độ CO2 từ dữ liệu cảm biến IoT**  
Xây dựng pipeline học máy hoàn chỉnh: từ dữ liệu thô → feature engineering → train/eval → so sánh 6 model  
Bao gồm khám phá LSTM và phân tích hành vi model trên hai dataset khác nhau

</div>

---

## 📌 Tổng quan

Trong hệ thống IoT, quyết định vận hành không nên chỉ dựa vào trạng thái hiện tại. CO2 chưa vượt ngưỡng nhưng đang tăng nhanh; điện năng chưa quá tải nhưng xu hướng cho thấy sẽ vượt ngưỡng trong 30 phút tới. Dự án này xây dựng **pipeline forecasting hoàn chỉnh** để hệ thống AIoT có thể nhìn trước rủi ro thay vì chỉ phản ứng sau khi rủi ro đã xảy ra.

> **Câu hỏi trung tâm:** Model AI học gì từ dữ liệu IoT? Sai ở đâu? Có đáng tin để đưa vào hệ thống thật không?

```
Dữ liệu cảm biến thô (UCI)
  → Làm sạch + Feature Engineering (lag, rolling, delta, time features)
  → Chia Train / Validation / Test theo thứ tự thời gian
  → Train 6 model (Baseline → Linear → Tree-based → LSTM)
  → Đánh giá MAE / RMSE / MAPE / R² / Bias
  → Tuning tham số + So sánh hai dataset
  → Kết luận: model nào đáng triển khai?
```

---

## 📊 Hai Dataset

| Thông tin | Appliances Energy | CO2 / Occupancy |
|---|---|---|
| Nguồn | [UCI #374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | [UCI #357](https://archive.ics.uci.edu/dataset/357/occupancy+detection) |
| Target | `Appliances` (Wh) | `CO2` (ppm) |
| Tần suất | 10 phút/mẫu | 1 phút/mẫu |
| Forecast horizon | 30 phút tới | 15 phút tới |
| Đặc điểm | Nhiễu cao, peak đột biến | Quán tính cao, thay đổi chậm |

> ⚠️ Dữ liệu được chia **theo thứ tự thời gian** (Train 60% / Val 20% / Test 20%) — không random shuffle để tránh data leakage.

---

## 🔧 Feature Engineering

Mỗi thời điểm `t` được biến thành một dòng dữ liệu có cấu trúc:

| Nhóm feature | Ví dụ | Vai trò |
|---|---|---|
| Current value | `Appliances_current`, `CO2_current` | Trạng thái hiện tại |
| Lag feature | `target_lag_1`, `target_lag_3`, `target_lag_12` | Quá khứ gần, nhận ra xu hướng |
| Rolling feature | `rolling_mean`, `rolling_std`, `rolling_min` | Xu hướng và độ ổn định |
| Delta feature | `target_delta_1` | Tốc độ thay đổi |
| Time feature | `hour`, `sin_hour`, `cos_hour`, `day_of_week` | Chu kỳ vận hành |
| Sensor/exogenous | `Temperature`, `Humidity`, `Light`, `T_out` | Biến ngoại sinh |

```python
X(t) = [target_current, target_lag_1..12, rolling_mean, rolling_std, sin_hour, cos_hour, ...]
y(t) = target(t + horizon)
```

---

## 🤖 Kết quả thực nghiệm

### Dataset Appliances — Dự báo điện năng 30 phút

| Model | Test MAE (Wh) | Test RMSE | Test R² | Ghi chú |
|---|---|---|---|---|
| **Ridge_alpha_1** ⭐ | **38.02** | **79.75** | **0.224** | Model tốt nhất |
| LinearRegression | 38.14 | 79.87 | 0.222 | Gần tương đương Ridge |
| LastValue_baseline | 41.54 | 96.53 | -0.136 | Baseline đơn giản |
| MovingAverage_baseline | 42.50 | 91.36 | -0.018 | Baseline trung bình |
| RandomForest_tuned | 46.76 | 82.20 | 0.176 | Tuned RF |
| RandomForest_default | 60.94 | 100.32 | -0.227 | RF mặc định |
| GradientBoosting_advanced | 85.39 | 109.86 | -0.472 | Overfit trên dataset này |
| **LSTM_optional** | **87.08** | **148.60** | **-0.022** | Early stopping epoch 9 |

> **Ridge cải thiện ~8.5% so với Last Value baseline (MAE: 38.02 vs 41.54)**  
> LSTM và GradientBoosting thất bại trên dataset nhiễu này — model phức tạp ≠ model tốt hơn

![Model comparison Appliances](figures/model_comparison_mae_appliances.png)

---

### Dataset CO2 — Dự báo nồng độ CO2 15 phút

| Model | Test MAE (ppm) | Test RMSE | Test R² | Ghi chú |
|---|---|---|---|---|
| **LastValue_baseline** ⭐ | **30.49** | **70.51** | **0.949** | Baseline mạnh nhất |
| MovingAverage_baseline | 32.48 | 71.88 | 0.947 | Gần tương đương Last Value |
| LinearRegression | 44.05 | 82.56 | 0.930 | AI thua baseline |
| Ridge_alpha_1 | 44.15 | 82.45 | 0.930 | AI thua baseline |
| RandomForest_tuned | 51.29 | 78.87 | 0.936 | AI thua baseline |
| GradientBoosting_advanced | 51.17 | 87.15 | 0.922 | AI thua baseline |
| RandomForest_default | 51.56 | 81.91 | 0.931 | AI thua baseline |

> **CO2 có tính quán tính cao — Last Value đã tốt (R²=0.949), mọi AI model đều thua baseline**  
> Bài học quan trọng: không nên dùng AI bằng mọi giá nếu baseline đã đủ tốt

![Model comparison CO2](figures/model_comparison_mae_co2.png)

---

### Tuning Random Forest — Appliances

| n_estimators | max_depth | min_samples_leaf | Val MAE | Val R² |
|---|---|---|---|---|
| **30** | **5** | **2** | **44.40** | **0.278** ⭐ |
| 60 | 8 | 2 | 49.05 | 0.205 |
| 80 | 12 | 2 | 53.71 | 0.117 |
| 80 | None | 3 | 54.18 | 0.137 |

> Kết quả tuning trong `outputs/tuning_log.csv` — max_depth càng sâu càng overfit trên dataset này

---

## 📈 Biểu đồ kết quả

### Forecast vs Actual — Appliances
Model Ridge dự báo bám sát xu hướng chung nhưng bỏ lỡ các peak đột biến (đặc trưng của dữ liệu điện năng nhiễu cao).

![Forecast vs Actual Appliances](figures/forecast_vs_actual_appliances.png)

### Forecast vs Actual — CO2
Last Value baseline bám sát thực tế rất tốt, xác nhận CO2 thay đổi chậm và có quán tính cao.

![Forecast vs Actual CO2](figures/forecast_vs_actual_co2.png)

### Error over time — Appliances
Sai số tập trung tại các thời điểm peak tiêu thụ điện (buổi tối, cuối tuần) — đây là điểm yếu của model tuyến tính.

![Error over time Appliances](figures/error_over_time_appliances.png)

### Error over time — CO2
Sai số lớn chỉ xuất hiện tại thời điểm CO2 thay đổi đột ngột (người vào/ra phòng) — bình thường rất ổn định.

![Error over time CO2](figures/error_over_time_co2.png)

### LSTM Training Curve — Appliances
Train loss giảm đều nhưng validation loss plateau sớm từ epoch 6 → early stopping epoch 9 → LSTM chưa học được pattern tốt trên dataset nhiễu này.

![LSTM Loss](figures/lstm_loss_appliances.png)

---

## 🏗️ Cấu trúc project

```
AIoT_Forecasting_Model_Lab4/
├── data/                              # ← KHÔNG push lên GitHub (file nặng)
│   ├── raw/                           # Dữ liệu tải từ UCI
│   ├── sample/                        # Sample fallback chạy offline
│   └── processed/                     # Dữ liệu đã chuẩn hóa + features
├── notebooks/
│   ├── 01_understand_forecasting_ai_model.ipynb   # Hiểu bài toán forecasting
│   ├── 02_train_models_appliances.ipynb           # Phân tích dataset Appliances
│   ├── 03_train_models_co2.ipynb                  # Phân tích dataset CO2
│   └── 04_lstm_exploration_optional.ipynb         # Khám phá LSTM (nâng cao)
├── src/
│   ├── download_data.py               # Tải UCI dataset
│   ├── prepare_datasets.py            # Feature engineering + train/val/test split
│   ├── feature_engineering.py         # Lag, rolling, delta, time features
│   ├── train_classical_models.py      # Train 6 model + tuning
│   ├── train_lstm.py                  # Train LSTM (PyTorch)
│   ├── plot_results.py                # Vẽ biểu đồ
│   ├── compare_two_datasets.py        # So sánh hành vi model 2 dataset
│   └── test_local_pipeline.py         # Kiểm tra toàn bộ pipeline
├── models/                            # Model đã train (.joblib, .pt)
├── outputs/                           # Kết quả số liệu
│   ├── metrics_all_models.csv         # MAE, RMSE, MAPE, R², Bias tất cả model
│   ├── model_comparison.csv           # So sánh tổng hợp
│   ├── tuning_log.csv                 # Log tuning Random Forest
│   ├── predictions_appliances.csv     # Dự báo vs thực tế (Appliances)
│   ├── predictions_co2.csv            # Dự báo vs thực tế (CO2)
│   ├── lstm_metrics.csv               # Kết quả LSTM
│   ├── model_card_appliances.md       # Model card Appliances
│   └── model_card_co2.md              # Model card CO2
├── figures/                           # Biểu đồ kết quả (.png)
│   ├── model_comparison_mae_appliances.png
│   ├── model_comparison_mae_co2.png
│   ├── forecast_vs_actual_appliances.png
│   ├── forecast_vs_actual_co2.png
│   ├── error_over_time_appliances.png
│   ├── error_over_time_co2.png
│   └── lstm_loss_appliances.png
├── requirements.txt
├── requirements_lstm.txt
├── README.md
└── RUN_GUIDE.md
```

---

## ⚙️ Cài đặt môi trường

```bash
# 1. Clone repository
git clone https://github.com/khanhly-dn/AIoT_Forecasting_Model_Lab4.git
cd AIoT_Forecasting_Model_Lab4

# 2. Tạo môi trường ảo
python -m venv .venv

# 3. Kích hoạt (Windows)
.venv\Scripts\activate

# 3. Kích hoạt (macOS/Linux)
source .venv/bin/activate

# 4. Cài thư viện
pip install -r requirements.txt

# 5. Cài thêm nếu muốn chạy LSTM
pip install -r requirements_lstm.txt
```

---

## ▶️ Chạy toàn bộ pipeline

```bash
# Bước 1 — Tải dataset từ UCI (hoặc tự dùng sample fallback nếu offline)
python src/download_data.py

# Bước 2 — Chuẩn bị dataset + feature engineering
python src/prepare_datasets.py

# Bước 3 — Train 6 model + tuning Random Forest
python src/train_classical_models.py

# Bước 4 — Vẽ biểu đồ kết quả
python src/plot_results.py

# Bước 5 — So sánh hành vi model trên hai dataset
python src/compare_two_datasets.py

# Bước 6 — Kiểm tra toàn bộ pipeline
python src/test_local_pipeline.py

# (Nâng cao) Train LSTM
python src/train_lstm.py --datasets appliances --epochs 12
```

---

## 📋 Checklist sản phẩm

| Sản phẩm | Đường dẫn | Trạng thái |
|---|---|---|
| Metrics tất cả model | `outputs/metrics_all_models.csv` | ✅ |
| Tuning log Random Forest | `outputs/tuning_log.csv` | ✅ |
| Dự báo Appliances | `outputs/predictions_appliances.csv` | ✅ |
| Dự báo CO2 | `outputs/predictions_co2.csv` | ✅ |
| LSTM metrics | `outputs/lstm_metrics.csv` | ✅ |
| Model card Appliances | `outputs/model_card_appliances.md` | ✅ |
| Model card CO2 | `outputs/model_card_co2.md` | ✅ |
| So sánh hai dataset | `outputs/two_dataset_comparison_notes.md` | ✅ |
| Biểu đồ MAE comparison | `figures/model_comparison_mae_*.png` | ✅ |
| Biểu đồ Forecast vs Actual | `figures/forecast_vs_actual_*.png` | ✅ |
| Biểu đồ Error over time | `figures/error_over_time_*.png` | ✅ |
| LSTM training curve | `figures/lstm_loss_appliances.png` | ✅ |
| Notebook 01-04 đã chạy | `notebooks/*.ipynb` | ✅ |

---

## 💡 Kết luận & Bài học

| Quan sát | Kết luận |
|---|---|
| Ridge MAE = 38.02 vs Last Value MAE = 41.54 (Appliances) | AI cải thiện ~8.5% — đáng dùng |
| Last Value MAE = 30.49 thắng mọi AI model (CO2) | CO2 có quán tính cao — baseline đã đủ tốt |
| LSTM MAE = 87.08 vs Ridge MAE = 38.02 (Appliances) | Model sâu hơn ≠ tốt hơn |
| GradientBoosting overfit nặng trên Appliances | Tuning chưa đủ, target quá nhiễu |
| RMSE >> MAE trên cả hai dataset | Có vài thời điểm sai lớn (peak điện, CO2 đột biến) |

> ⚠️ **Safety note:** Forecast output không nên điều khiển thiết bị trực tiếp. Cần kết hợp thêm threshold rule và human-in-the-loop trước khi đưa vào hệ thống vận hành thật.

---

## 🛠️ Công nghệ sử dụng

| Công nghệ | Phiên bản | Vai trò |
|---|---|---|
| Python | 3.11 | Ngôn ngữ chính |
| scikit-learn | ≥1.3 | Linear, Ridge, Random Forest, Gradient Boosting |
| PyTorch | ≥2.0 | LSTM model |
| pandas | ≥2.0 | Xử lý dữ liệu & feature engineering |
| numpy | ≥1.24 | Tính toán số học |
| matplotlib / seaborn | ≥3.7 | Trực quan hóa kết quả |
| Jupyter Notebook | ≥7.0 | Phân tích tương tác |

---

## 📚 Tài liệu tham khảo

- [UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)
- [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

<div align="center">
  <sub>Lab 4 — Triển khai, phát triển ứng dụng AI và IoT</sub>
</div>
