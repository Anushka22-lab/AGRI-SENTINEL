# 🛰️ AGRI-SENTINEL: Geo-Intelligence Crop Prediction System

A full end-to-end satellite-powered crop classification dashboard built with Streamlit.

## Quick Start

### 1. Install dependencies
```bash
pip install streamlit plotly scikit-learn joblib pandas numpy seaborn
```

### 2. Run the app
```bash
streamlit run crop_intelligence_app.py
```

### 3. Open in browser
Navigate to `http://localhost:8501`

---

## 📁 Files
| File | Description |
|------|-------------|
| `crop_intelligence_app.py` | Main Streamlit application |
| `31_satellite_crops.csv` | Satellite crop dataset (500 samples) |

## 🧭 Navigation (Sidebar)

| Page | What it does |
|------|--------------|
| 🌍 Overview | Project description, pipeline diagram |
| 📡 Upload | Load CSV or use bundled dataset |
| 📊 EDA | Interactive charts — vegetation, distribution, spatial |
| 🔍 Insights | Key patterns from satellite analysis |
| 🧹 Cleaning | Data validation, clipping, deduplication |
| ⚙️ Feature Engineering | 25+ engineered features explained |
| 🔤 Encoding | Label encoding for categorical variables |
| 🎯 Feature Selection | Correlation filter + kept features |
| 🤖 Training | Run full ML pipeline (LR / RF / GB) |
| 🔁 KFold Validation | Stratified 5-fold CV scores |
| 📈 Model Comparison | Radar + bar comparison |
| 📋 Metrics | Confusion matrix, per-class F1 |
| 🧠 Explainability | Feature importance plots |
| 🛸 Prediction | Real-time crop inference UI |

## 🌱 Crops Classified
- 🌾 Wheat (Rabi)
- 🌾 Rice (Kharif)
- 🌿 Cotton (Kharif)
- 🌱 Soybean (Kharif)
- 🎋 Sugarcane (Perennial)

## 🔬 Features Engineered
- **Cyclical time**: month_sin, month_cos
- **Vegetation**: veg_mean, veg_diff, veg_ratio, ndvi²/evi²
- **Geo**: distance_from_equator, lat_bin, lon_bin, lat_lon_angle
- **Spatial clusters**: KMeans(k=6), region_density, ndvi_mean_region, evi_std_region
- **Interactions**: ndvi_month, evi_month, lat_month, geo_time
- **Domain**: season (kharif/rabi/zaid), veg_health (high/moderate/low)

## 🤖 Models
1. **Logistic Regression** — baseline
2. **Random Forest** — ensemble
3. **Gradient Boosting** — best performer
