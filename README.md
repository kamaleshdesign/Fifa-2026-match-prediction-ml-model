<div align="center">

# ⚽ FIFA World Cup 2026 — ML Prediction Engine

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](model%20training.ipynb)

An end-to-end machine learning pipeline to predict match winners and simulate the complete **FIFA World Cup 2026** bracket — all **104 fixtures** from Group Stage through to the Grand Final.

Trained on **9,400+ international matches** and **67,000+ FIFA ranking records** spanning 1993–2024, with advanced feature engineering to capture historical form, tournament pedigree, and head-to-head dynamics.

</div>

---

## 📋 Table of Contents
- [🏆 Key Predictions](#-key-predictions)
- [🗺️ Workflow Architecture](#️-workflow-architecture)
- [📊 Exploratory Data Analysis](#-exploratory-data-analysis)
- [🛠️ Feature Engineering](#️-feature-engineering)
- [🤖 Models & Performance](#-models--performance)
- [📂 Project Structure](#-project-structure)
- [🚀 Setup & Usage](#-setup--usage)
- [📄 License](#-license)

---

## 🏆 Key Predictions vs Actual Results

> **Tournament finished.** Actual results from the FIFA World Cup 2026, next to what the model predicted:

### 🏅 Final Standings

| Place | Team | Note |
|:---:|---|---|
| 🥇 Champion | **Spain** 🇪🇸 | Beat Argentina **1–0** after extra time (Jul 19, MetLife Stadium). Ferran Torres, 106' |
| 🥈 Runner-Up | **Argentina** 🇦🇷 | — |
| 🥉 Third Place | **England** 🏴󠁧󠁢󠁥󠁮󠁧󠁿 | Defeated France **6–4** (Jul 18, Miami Stadium) — Bukayo Saka hat-trick! |
| 4th Place | **France** 🇫🇷 | — |

---

### ⚽ Live Quarter-Final Results (used for model retrain)

| Date | Match | Actual Score |
|:---:|---|:---:|
| Jul 9 | France vs Morocco | **2 – 0** |
| Jul 10 | Spain vs Belgium | **2 – 1** |
| Jul 11 | England vs Norway | **2 – 1** |
| Jul 12 | Argentina vs Switzerland | **3 – 1** |

---

### 📊 Model Predictions vs Actual — Semi-Finals & Beyond

| Stage | Match | Model Prediction | Actual Result | ✅/❌ |
|:---:|---|:---:|:---:|:---:|
| Semi-Final | France vs Spain | 🇪🇸 Spain (33.8%) | 🇪🇸 **Spain 2–0 France** | ✅ Correct |
| Semi-Final | Argentina vs England | 🇦🇷 Argentina (44.4%) | 🇦🇷 **Argentina 2–1 England** | ✅ Correct |
| 3rd Place | France vs England | 🇫🇷 France (32.4%) | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **England 6–4 France** | ❌ Wrong |
| **Final** | Spain vs Argentina | 🇦🇷 Argentina (36.2%) | 🇪🇸 **Spain 1–0 Argentina** (a.e.t.) | ❌ Wrong |

> 🎯 **Model accuracy from the semi-finals on: 2 / 4 correct (50%)**
>
> Four matches is far too small a sample to judge the model. The cross-validated accuracy below (about 58%) is the better guide.
>
> ❌ The 3rd-place match prediction was wrong — England beat France **6–4** in a thrilling encounter (Bukayo Saka hat-trick, Mbappé scored twice).

![FIFA World Cup 2026 — Semi-Final & Final Predictions](wc_2026_semifinal_final_predictions.png)

---

### 📊 Group Stage Outcomes
> Predicted winner and confidence for all 72 group stage matches:

![FIFA World Cup 2026 — Group Stage Predictions](wc2026_predictions.png)

---

## 🗺️ Workflow Architecture

The flowchart below shows how raw source data flows through feature engineering, model training, and the simulation engine to resolve all 104 matches:

```mermaid
graph TD
    %% Datasets
    subgraph Data Sources
        DS1[fifa ranking.csv]
        DS2[data/international_matches1.csv]
        DS3[data/world_cup_matches1.csv]
        DS4[data/wc_2026_fixtures.csv]
    end

    %% Preprocessing and engineering
    subgraph Feature Engineering Pipeline
        FE1[FIFA Rank & Pts Lookup]
        FE2[World Cup Experience Counter]
        FE3[Head-to-Head Win Rate Tracker]
        FE4[Recent Form Calculator]
        FE5[Same Confederation Flagger]
    end

    %% Model training
    subgraph Machine Learning Pipeline
        ML1[Data Imputation & Scaling]
        ML2[Train/Test Stratified Split]
        ML3[Logistic Regression — C=0.01]
    end

    %% Simulation engine
    subgraph World Cup Simulation Engine
        SE1[Predict Group Stage Outcomes]
        SE2[Construct Group Standings]
        SE3[Resolve Knockout Matches & Brackets]
        SE4[Determine World Cup Champion]
    end

    %% Outputs
    subgraph Outputs
        OUT1[wc_2026_full_tournament_predicted_schedule.csv]
        OUT2[wc_2026_group_standings.csv]
        OUT3[wc_2026_semifinal_final_predictions.png]
    end

    %% Connections
    DS1 & DS2 --> FE1
    DS3 --> FE2
    DS2 --> FE3 & FE4
    DS1 --> FE5

    FE1 & FE2 & FE3 & FE4 & FE5 --> ML1
    ML1 --> ML2 --> ML3

    ML3 --> SE1
    DS4 --> SE1
    SE1 --> SE2 --> SE3 --> SE4

    SE2 --> OUT2
    SE3 --> OUT1
    SE4 --> OUT3
```

---

## 📊 Exploratory Data Analysis

Before model training, EDA was performed on the historical international matches dataset (1992+) to analyze result distributions and goal metrics:

![Exploratory Data Analysis](eda_matches.png)

---

## 🛠️ Feature Engineering

Predicting soccer matches is notoriously difficult due to high variance. To improve accuracy, the model uses 5 advanced engineered features:

| # | Feature | Description |
|---|---|---|
| 1 | **World Cup Experience** | Cumulative historical WC matches played per nation (1930–2022) — captures *tournament pedigree* |
| 2 | **Head-to-Head Win Rate** | Running H2H win/draw rate between the two teams in all past matches prior to match date |
| 3 | **Recent Form** | Rolling average of last 5 fixtures weighted by Win/Draw/Loss outcomes |
| 4 | **Confederation Match** | Flag indicating if both teams are from the same FIFA confederation (e.g. UEFA vs UEFA) |
| 5 | **FIFA Rank & Points Diff** | Absolute rank difference + total FIFA points difference between the two sides |

Feature importance calculated by the Random Forest classifier:

![Feature Importance](feature_importance.png)

---

## 🤖 Models & Performance

All models evaluated with **5-Fold Stratified Cross-Validation** to avoid overfitting on sparse historical matchups:

| Model | Feature Set | CV Accuracy | Key Details |
|:---|:---:|:---:|:---|
| **Logistic Regression** 🏆 | **Advanced** | **58.44%** | L2 Regularisation, $C=0.01$ — *Best Performer* |
| **Random Forest** | **Advanced** | **58.31%** | `n_estimators=200`, `max_depth=6` |
| **Hist Gradient Boosting** | **Advanced** | **55.28%** | `learning_rate=0.02`, `max_depth=5`, `max_iter=150` |
| Logistic Regression | Baseline | 57.26% | Default hyperparameters, basic features only |

> Applying $C=0.01$ L2 regularisation on advanced features yielded the highest CV accuracy while maintaining excellent generalisation across all 104 fixtures.

Model evaluation dashboard (test vs. CV accuracy comparison + confusion matrix):

![Model Performance Evaluation](model_evaluation.png)

---

## 📂 Project Structure

```text
Fifa-2026-match-prediction-ml-model/
│
├── data/
│   ├── wc_2026_fixtures.csv              # Complete official WC 2026 fixture list (104 matches)
│   ├── wc_2026_teams.csv                 # 48 qualified teams with metadata
│   ├── international_matches1.csv        # Historical international matches (1872–2024)
│   └── world_cup_matches1.csv            # Historical World Cup matches (1930–2022)
│
├── fifa ranking.csv                      # Consolidated historical FIFA rankings (1992–2024)
│
│   ── Core Scripts ──
├── simulate_full_tournament.py           # Simulate all 104 matches + generate bracket PNG
├── simulate_wc2026.py                    # Group-stage + knockout simulation variant
├── retrain_with_live_qf.py              # Retrain model with live quarter-final results
├── visualize_predictions.py             # Generate all prediction visualisation charts
│
│   ── Notebook ──
├── model training.ipynb                  # Full EDA, model training, and evaluation notebook
│
│   ── Outputs (auto-generated) ──
├── wc_2026_full_tournament_predicted_schedule.csv   # Predicted results for all 104 matches
├── wc_2026_group_standings.csv                      # Simulated group standings (Groups A–L)
├── wc_2026_predicted_results.csv                    # Condensed predicted match results
├── wc_2026_live_retrained_predictions.csv           # Semi-final and final predictions after QF retrain
├── wc_2026_semifinal_final_predictions.png          # Semi-final & final prediction chart
├── wc2026_predictions.png                           # Group stage match predictions chart
├── eda_matches.png                                  # EDA visualisation
├── feature_importance.png                           # Feature importance plot
├── model_evaluation.png                             # Model comparison & confusion matrix
│
│   ── Config ──
├── requirements.txt                      # pip-installable dependencies
├── pyproject.toml                        # uv / PEP 517 project config
├── uv.lock                               # uv reproducible lock file
└── README.md
```

---

## 🚀 Setup & Usage

### Prerequisites
- Python **3.12+**
- `pip` or [`uv`](https://github.com/astral-sh/uv) package manager

### 1. Clone the Repository
```bash
git clone https://github.com/kamaleshdesign/Fifa-2026-match-prediction-ml-model.git
cd Fifa-2026-match-prediction-ml-model
```

### 2. Install Dependencies

**Using pip:**
```bash
pip install -r requirements.txt
```

**Using uv (recommended — faster):**
```bash
uv pip install -r requirements.txt
```

---

### 3. Run the Simulation Scripts

#### 🔵 Full Tournament Simulation (all 104 matches)
Generates the complete predicted bracket from group stage to final, outputs CSV results and a bracket PNG:
```bash
python simulate_full_tournament.py
```

#### 🟢 World Cup 2026 Group + Knockout Simulation
```bash
python simulate_wc2026.py
```

#### 🔴 Retrain with Live Quarter-Final Results
After real quarter-final results are known, retrain the model with live data to sharpen semi-final/final predictions.
This script ingests the actual QF scorelines, appends them to the training corpus, retrains Logistic Regression, and outputs `wc_2026_live_retrained_predictions.csv`:
```bash
python retrain_with_live_qf.py
```

> **Live QF results used (July 9–12, 2026):** France 2-0 Morocco · Spain 2-1 Belgium · England 2-1 Norway · Argentina 3-1 Switzerland

#### 📈 Regenerate All Visualisations
Rebuild all prediction charts and PNG outputs:
```bash
python visualize_predictions.py
```

---

### 4. Explore the Notebook
For full EDA, step-by-step model training, and evaluation, open the Jupyter notebook:
```bash
jupyter notebook "model training.ipynb"
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">
Made with ⚽ and 🤖 | Data sourced from public FIFA records & Kaggle datasets
</div>
