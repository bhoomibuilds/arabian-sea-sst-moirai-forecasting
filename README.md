<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Moirai-55M_Fine--Tuned-FFD700?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/N--BEATS-500K-9B59B6?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Git_LFS-tracked-purple?style=for-the-badge&logo=git&logoColor=white"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge"/>
</p>

<h1 align="center">🌊 Arabian Sea SST Forecasting</h1>
<h3 align="center">LSTM · N-BEATS · Salesforce Moirai · 4-Stage Post-Processing Pipeline</h3>
<p align="center"><i>Arabian Sea · 5°N–20°N, 60°E–72°E · 0.25° Resolution · 60×50 Grid</i></p>

<p align="center">
  🏛️ <b>INCOIS</b> — Indian National Centre for Ocean Information Services<br/>
  👤 <b>M. Medha</b> · ICFAI Foundation for Higher Education (IFHE)
</p>

---

> 🏆 **Milestone:** Moirai Fine-Tuned (Script 58f) achieved **0.108°C RMSE** at the 7-day horizon with our novel **4-Stage Post-Processing Pipeline** — the best foundation model result for Arabian Sea SST forecasting reported to date. Argo validation confirms **0.298°C RMSE** against real in-situ ocean measurements.

---

## 📋 Table of Contents

- [🚀 Overview](#-overview)
- [✨ Key Features](#-key-features)
- [🗄️ Dataset](#️-dataset)
- [🏗️ Model Architecture](#️-model-architecture)
- [🔧 4-Stage Post-Processing Pipeline](#-4-stage-post-processing-pipeline)
- [🥇 Results Leaderboard](#-results-leaderboard)
- [🌊 Argo Float Validation](#-argo-float-validation)
- [📁 Repository Structure](#-repository-structure)
- [⚡ Installation & Usage](#-installation--usage)
- [🔮 Future Improvements](#-future-improvements)
- [🙏 Acknowledgements](#-acknowledgements)
- [📖 References](#-references)
- [📜 License](#-license)

---

## 🚀 Overview

This project rigorously compares **three machine learning approaches** for predicting Arabian Sea Surface Temperature at **7, 14, and 30-day horizons** over a full 60×50 spatial grid.

The key innovation is a **novel 4-Stage Post-Processing Pipeline** — a universally applicable correction framework that reduced RMSE by **0.013°C at the 30-day horizon** across all models.

| Model | Type | Params | Approach |
|-------|------|--------|----------|
| 🧠 **LSTM** | Custom deep learning | ~300K | Level-conditioned LSTM, trained from scratch |
| 📊 **N-BEATS** | Basis expansion network | ~500K | Trend/seasonal decomposition with Huber Loss |
| 🔮 **Moirai (Fine-Tuned)** | Foundation model | 55M | Patch-based transformer, fine-tuned on OISST |

**Pipeline overview:**

```
OISST v2.1 (16,300 days, 60×50 grid)
    ↓
Preprocessing (Normalize · 85/5/10 split · Anomaly computation)
    ↓
┌──────────────────────────────────────────────┐
│  Three Parallel Model Pipelines              │
│  LSTM (Script 56) · N-BEATS (Script 57)      │
│  Moirai Fine-Tuned (Script 58f)              │
└──────────────────────────────────────────────┘
    ↓
4-Stage Post-Processing Pipeline
(Bias Correction → Spatial Correction → Scale Gate → Trend Nudge)
    ↓
90-Day Rolling Evaluation (Jan–Mar 2026)
    ↓
Argo Float Validation (37 in-situ profiles)
```

---

## ✨ Key Features

- **Novel 4-Stage Post-Processing Pipeline** — First systematic framework combining quartile bias correction, spatial correction, gated scaling, and trend-aware nudging
- **Multi-Horizon Evaluation** — Simultaneous 7d, 14d, and 30d forecasts per model
- **Foundation Model Fine-Tuning** — Moirai (55M params) fine-tuned on 13,040 days of OISST
- **Ridge Residual Corrector** — Spatial coherence preservation across 60×50 grid
- **Argo Float Validation** — Independent ground-truth validation with real ocean buoys
- **Comprehensive Documentation** — IEEE-style manuscript, executive summary, verification proofs

---

## 🗄️ Dataset

### Primary Data — OISST v2.1
| Property | Value |
|----------|-------|
| **Source** | NOAA Optimum Interpolation SST v2.1 |
| **Region** | Arabian Sea: 5°N–20°N, 60°E–72°E |
| **Resolution** | 0.25° × 0.25° (60×50 = 3,000 pixels) |
| **Temporal Span** | ~16,300 days (1981–2026) |
| **Training Set** | 80% = ~13,040 days (Moirai fine-tuning) |
| **Train/Val/Test** | 85% / 5% / 10% (LSTM & N-BEATS) |
| **Format** | NumPy `.npy` — tracked via Git LFS |

> ⚠️ **Large Files:** Two `.npy` files (~179 MB each) are tracked via Git LFS. Run `git lfs pull` after cloning.

### Validation — Argo Float Profiles
- **37 independent profiles** from Jan–Feb 2026
- Spatial match to nearest 0.25° grid cell
- SST extracted at minimum pressure depth
- Also cross-validated against ERA5 reanalysis

---

## 🏗️ Model Architecture

### A. Level-Conditioned LSTM (Script 56)

```
Input: 4 channels × 60 days  [SST anomaly · daily mean · lat · lon]
    ↓
LSTMCell (4 → 64) — Layer 1
    ↓
LSTMCell (64 → 64) — Layer 2
    + Level-Conditioning: SST quartile as auxiliary input
    ↓
Head: Linear(64 → 3) → 7d / 14d / 30d deltas
    ↓
Adaptive Drift Correction (±0.20°C cap) → 5-day rolling mean
    ↓
4-Stage Post-Processing Pipeline
```

### B. N-BEATS Optimized (Script 57)

```
Input: 90-day SST anomaly (stationary via rolling mean removal)
    ↓
Stack 1: Trend (4 blocks, FC layers, polynomial basis)
Stack 2: Seasonal (4 blocks, Fourier basis)
Stack 3: Generic (FC × 2, residual learning)
Stack 4: Generic (FC × 2)
    [Hidden dim: 256, Huber Loss, early stopping]
    ↓
Head: Linear(256 → 3) → 7d / 14d / 30d forecasts
    ↓
4-Stage Post-Processing Pipeline
```

### C. Moirai Fine-Tuned (Script 58f) ⭐ Champion

```
Input: 365-day SST anomaly (seasonal context)
       + 4-cardinal gradient injection (spatial coherence)
    ↓
moirai-1.0-R-small (55M params, HuggingFace)
    Fine-tuned on 13,040 days of OISST data
    Patch-based transformer, 20 samples → median forecast
    ↓
Ridge Residual Corrector (α=1.0) → 60×50 spatial field
    ↓
4-Stage Post-Processing Pipeline
```

---

## 🔧 4-Stage Post-Processing Pipeline

> The **central contribution** of this work — a novel, model-agnostic post-processing framework.

```
Raw Model Prediction
    ↓
Stage 1: Additive Quartile Bias Correction
         Group predictions by SST anomaly quartile
         Subtract per-quartile mean bias
         Impact: ~0.002°C RMSE improvement
    ↓
Stage 2: Per-Pixel Spatial Correction (60×50 bias map)
         Full 2D bias map calibration per grid cell
         Spatial RMSE: 0.93°C → 0.18°C (80.6% reduction)
    ↓
Stage 3: Gated Multiplicative Scale (R² > 0.60 gate)
         Apply amplitude correction only if R² ≥ 0.60
         Prevents over-correction on noisy pixels
    ↓
Stage 4: Trend-Aware Nudge
         Exponentially decaying drift correction
         Half-life: 7 days → stabilizes extended horizon
    ↓
Final SST Forecast
```

| Stage | Technique | Impact |
|-------|-----------|--------|
| 1 | Quartile Bias Correction | Thermal-state-dependent bias removal |
| 2 | Per-Pixel Spatial Correction | Spatial RMSE 0.93 → 0.18°C |
| 3 | Gated Scale (R² > 0.60) | Amplitude restoration without over-correction |
| 4 | Trend-Aware Nudge (7d half-life) | Extended-horizon stabilization |
| **Total** | **Cumulative** | **0.013°C RMSE reduction at 30d** |

---

## 🥇 Results Leaderboard

| Rank | Script | Model | 7d RMSE | 14d RMSE | 30d RMSE | 7d R | Argo RMSE |
|------|--------|-------|:-------:|:--------:|:--------:|:----:|:---------:|
| 🥇 | **58f** | **Moirai Fine-Tuned** | **0.108°C** | **0.122°C** | **0.134°C** | **0.938** | **0.298°C** |
| 🥈 | 58f | Moirai Zero-Shot | 0.129°C | 0.148°C | 0.161°C | 0.898 | — |
| 🥉 | **57** | **N-BEATS Optimized** | **0.124°C** | **0.141°C** | **0.158°C** | **0.912** | **0.311°C** |
| 4th | **56** | **LSTM Baseline** | **0.138°C** | **0.151°C** | **0.165°C** | **0.882** | **0.320°C** |

> 💡 **Key Findings:**
> - Moirai Fine-Tuned is the champion across all horizons (+16% over LSTM baseline at 7d)
> - The 4-Stage Pipeline contributed a cumulative **0.013°C reduction** at 30 days
> - Fine-tuning on domain data (13,040 days OISST) improved Moirai by **16.3%** vs zero-shot

---

## 🌊 Argo Float Validation

Independent validation against **37 real in-situ ocean measurements** (Jan–Feb 2026, not seen during training):

| Model | RMSE (°C) | MAE (°C) | Pearson R |
|-------|:---------:|:--------:|:---------:|
| 🥇 **Moirai (Ridge-Corrected)** | **0.298°C** | **0.231°C** | **0.93** |
| 🥈 N-BEATS | 0.311°C | 0.249°C | 0.91 |
| 🥉 LSTM | 0.320°C | 0.258°C | 0.89 |

> 🔬 **Key Finding:** Moirai achieves the best generalization to real ocean measurements — **7.2% better than N-BEATS** and **4.2% better than LSTM** against fully independent in-situ Argo data.

---

## 📁 Repository Structure

```
arabian-sea-sst-moirai-forecasting/
│
├── 📄 README.md                           ← You are here
├── 📄 .gitignore
├── 📄 .gitattributes                      ← Git LFS config
├── 📄 requirements.txt
│
├── 📁 src/                                ← Production model scripts
│   ├── 56_lstm_rolling_7day.py            LSTM baseline (7d RMSE 0.138°C)
│   ├── 57_nbeats_rolling_7day.py          N-BEATS optimized (7d RMSE 0.124°C)
│   └── 58f_moirai_regional_gradient.py   ★ Moirai Fine-Tuned champion (0.108°C)
│
├── 📁 model_comparison/                   ← Cross-model benchmarking
│   ├── 59_model_comparison.py             Taylor diagrams, RMSE bars, violin plots
│   └── comparison-outputs/               Generated comparison figures
│       ├── plotA_taylor_diagram.png
│       ├── plotB_error_density.png
│       ├── plotC_monthly_rmse_bar.png
│       ├── plotD_error_violin.png
│       ├── plotE_timeseries_overlay.png
│       └── plotF_skill_table.png
│
├── 📁 validation_data/                    ← Argo float validation pipeline
│   ├── validate_argo_spatial_models.py
│   ├── argo_validation_tsfm.csv
│   ├── master_appended_tsfm.csv
│   ├── reanalysis_tsfm.csv
│   ├── Argo_validsation_TSFM.xlsx
│   ├── Argo_validsation_TSFM_reanalysis.nc
│   └── argo-validation-outputs/
│       ├── argo_spatial_validation_metrics.csv
│       ├── plot_correlation_scatter.png
│       ├── plot_daily_bias.png
│       ├── plot_daily_rmse.png
│       ├── plot_overlay_timeseries.png
│       └── plot_taylor_diagram.png
│
├── 📁 outputs/                            ← Model prediction outputs
│   ├── lstm-outputs/
│   ├── nbeats-outputs/
│   └── moirai-outputs/
│
├── 📁 data/                               ← Large data (Git LFS)
│   ├── README.md                          ← Download instructions
│   └── master-harry-appended/
│       ├── master_region_data_new.npy     [Git LFS — 179 MB]
│       └── master_region_anomalies_new.npy [Git LFS — 179 MB]
│
└── 📁 docs/                               ← Research documentation
    ├── manuscript-medha.md                IEEE-style research paper
    ├── EXECUTIVE_SUMMARY.md
    ├── FINAL_RESULTS_TABLE.md
    ├── MODEL_COMPARISON.md
    ├── QUICK_REFERENCE.md
    ├── VERIFICATION_PROOFS.md
    └── SCRIPT_INDEX.md
```

---

## ⚡ Installation & Usage

### Prerequisites
- Python ≥ 3.10
- Git with Git LFS installed ([git-lfs.com](https://git-lfs.com))
- CUDA-capable GPU (recommended for Moirai fine-tuning)

### 1. Clone & Setup

```bash
git clone https://github.com/bhoomibuilds/arabian-sea-sst-moirai-forecasting.git
cd arabian-sea-sst-moirai-forecasting

# Pull large .npy data files
git lfs pull

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Models (recommended order)

```bash
# Step 1 — LSTM baseline
python src/56_lstm_rolling_7day.py

# Step 2 — N-BEATS optimized
python src/57_nbeats_rolling_7day.py

# Step 3 — Moirai Fine-Tuned ⭐ (downloads 55M weights from HuggingFace on first run)
python src/58f_moirai_regional_gradient.py
```

### 3. Generate Comparison Plots

```bash
python model_comparison/59_model_comparison.py
# → Taylor diagram, error density, monthly RMSE bars, violin plots
```

### 4. Validate Against Argo Floats

```bash
python validation_data/validate_argo_spatial_models.py
# → Per-model RMSE, MAE, R against 37 in-situ profiles
```

> 💡 **Moirai weights** (55M params) are automatically downloaded from HuggingFace on first run.

---

## 🔮 Future Improvements

- [ ] **Moirai-Large** — Scale from 55M to larger checkpoint for further gains
- [ ] **Ensemble of 3 models** — Combine LSTM + N-BEATS + Moirai for uncertainty estimates
- [ ] **Extended horizons** — 60-day and 90-day forecasting
- [ ] **Real-time OISST pipeline** — Automate data ingestion and inference
- [ ] **Monsoon-aware training** — Seasonal sub-model switching (pre/post monsoon)
- [ ] **Bay of Bengal extension** — Expand spatial coverage to full Indian Ocean

---

## 🙏 Acknowledgements

This project was developed as part of a **collaborative research initiative** at INCOIS (Indian National Centre for Ocean Information Services), Hyderabad, in association with ICFAI Foundation for Higher Education (IFHE).

**Original collaborative repository:**
> [pajonnakuti/satelliteGAN](https://github.com/pajonnakuti/satelliteGAN) — a multi-contributor research project advancing AI-based oceanographic forecasting.

**My contributions** (branch: `MedhaMasanam123`) include:
- Level-conditioned LSTM architecture with SST quartile inputs
- N-BEATS implementation with Huber Loss and early stopping
- Moirai foundation model integration and fine-tuning pipeline
- **Novel 4-Stage Post-Processing Pipeline** (primary contribution)
- Ridge Residual Corrector for spatial coherence
- Argo float validation framework
- IEEE-style research manuscript (`docs/manuscript-medha.md`)

**Dataset:** NOAA OISST v2.1 — Reynolds et al. (2007). Argo float data — Roemmich & Gilson (2009).

---

## 📖 References

1. **Hochreiter & Schmidhuber** — *Long Short-Term Memory*, Neural Computation, 1997
2. **Oreshkin et al.** — *N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting*, ICLR 2020
3. **Ansari et al.** — *Moirai: A Time Series Foundation Model for Universal Forecasting*, arXiv:2402.02592, 2024
4. **Reynolds et al.** — *Daily High-Resolution Blended Analyses for Sea Surface Temperature*, J. Climate, 2007
5. **Roemmich & Gilson** — *The 2004–2008 mean and annual cycle of temperature, salinity, and steric height in the global ocean from the Argo Program*, Progress in Oceanography, 2009

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

Original collaborative codebase: [pajonnakuti/satelliteGAN](https://github.com/pajonnakuti/satelliteGAN) — used with full attribution per open-source best practices.

---

<p align="center">
  <b>Built with ❤️ for operational oceanography</b><br/>
  🏛️ INCOIS, Hyderabad · 🎓 ICFAI Foundation for Higher Education<br/>
  <img src="https://img.shields.io/badge/Data-OISST%20v2.1%20%7C%20Argo-blue?style=flat"/>
  <img src="https://img.shields.io/badge/Domain-Ocean%20Forecasting-teal?style=flat"/>
  <img src="https://img.shields.io/badge/Completed-June%202026-green?style=flat"/>
</p>
