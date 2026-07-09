# 📈 FinAnalyzeNet: A Hybrid Deep Learning Framework for Financial Volatility Prediction

> **Official implementation of FinAnalyzeNet** – A hybrid deep learning architecture for accurate multi-horizon financial volatility forecasting using Temporal Convolutional Networks (TCN), Bidirectional LSTM (BiLSTM), Multi-Head Attention, and Adaptive Gated Fusion.

---

## Overview

Financial markets exhibit highly nonlinear, non-stationary, and time-dependent behavior, making volatility prediction a challenging task.

**FinAnalyzeNet** is a hybrid deep learning framework that combines multiple complementary neural architectures to capture both local and global temporal dependencies while dynamically emphasizing the most informative market signals.

### Core Components

- 📌 **Temporal Convolutional Networks (TCN)**
  - Multi-scale temporal feature extraction
  - Dilated causal convolutions
  - Long receptive fields

- 📌 **Bidirectional LSTM (BiLSTM)**
  - Sequential learning
  - Long-term dependency modeling
  - Forward and backward context

- 📌 **Multi-Head Self Attention**
  - Learns important time steps
  - Dynamic feature weighting
  - Improves interpretability

- 📌 **Adaptive Gated Fusion**
  - Automatically combines TCN, BiLSTM and Attention outputs
  - Learns optimal feature importance
  - Enhances forecasting performance

The framework supports **multi-horizon volatility prediction** including:

- 1-Day Ahead
- 5-Day Ahead
- 20-Day Ahead

---

## Architecture

```
Market Data
      │
      ▼
Data Preprocessing
      │
      ▼
 ┌───────────────┐
 │     TCN       │
 └───────────────┘
         │
 ┌───────────────┐
 │   BiLSTM      │
 └───────────────┘
         │
 ┌───────────────┐
 │ Multi-Head    │
 │  Attention    │
 └───────────────┘
         │
         ▼
 Adaptive Gated Fusion
         │
         ▼
 Fully Connected Layers
         │
         ▼
 Volatility Prediction
```

---

# Features

- Hybrid Deep Learning Architecture
- Multi-Horizon Forecasting
- Modular Design
- Easy Configuration
- GPU Compatible
- Synthetic Dataset Support
- Reproducible Experiments
- Backtesting Utilities
- Custom Loss Functions
- Publication Ready

---

# Repository Structure

```
FinAnalyzeNet/
│
├── config.yaml              # Model configuration
├── data_loader.py           # Data loading & preprocessing
├── model.py                 # FinAnalyzeNet architecture
├── train.py                 # Training pipeline
├── evaluate.py              # Evaluation & testing
├── utils.py                 # Utility functions
├── run_experiment.py        # Complete workflow
├── requirements.txt         # Dependencies
├── LICENSE
├── .gitignore
└── README.md
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/drsanjayagal/FinAnalyzeNet.git
```

Move into the project

```bash
cd FinAnalyzeNet
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Data Format

The framework accepts CSV files containing historical financial data.

Example format:

| Date | Return | Volume | Feature_1 | Feature_2 |
|------|--------|---------|-----------|-----------|
|2022-01-01|0.013|15000|...|...|

Supported inputs include:

- Daily Returns
- Trading Volume
- Technical Indicators
- Fundamental Features
- Custom Engineered Features

Place data inside

```
data/
```

or specify a custom path in

```
config.yaml
```

If no dataset is available, **FinAnalyzeNet automatically generates synthetic financial data** for demonstration and testing.

---

# Usage

## Train

```bash
python run_experiment.py --mode train
```

---

## Evaluate

```bash
python run_experiment.py --mode evaluate
```

---

## Full Pipeline

```bash
python run_experiment.py --mode full
```

---

# Configuration

Model parameters can be modified inside

```
config.yaml
```

Example settings

- Learning Rate
- Batch Size
- Hidden Units
- Dropout
- Number of Epochs
- Sequence Length
- Prediction Horizon
- Optimizer
- Scheduler

---

# Loss Function

FinAnalyzeNet optimizes a composite objective

\[
Loss = MSE + \lambda_1 QLIKE + \lambda_2 Regularization
\]

where

- Mean Squared Error (MSE)
- QLIKE Loss
- Weight Regularization

---

# Evaluation Metrics

The framework reports

- RMSE
- MAE
- MAPE
- R² Score
- QLIKE
- Directional Accuracy

Optional financial backtesting utilities are also included.

---

# Requirements

Python ≥ 3.10

Major libraries include

- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PyYAML

Install all dependencies using

```bash
pip install -r requirements.txt
```

---

# Reproducibility

To ensure reproducible experiments

- Fixed random seeds
- Deterministic training
- Configuration files
- Modular experiment pipeline

---

# Citation

If you use this repository in your research, please cite:

```bibtex
@article{agal2026finanalyzenet,
  title={A Hybrid Deep Learning Framework for Volatility Prediction in Financial Markets},
  author={Agal, Sanjay},
  journal={Scientific Reports},
  year={2026},
  note={Under Review / DOI to be updated after publication}
}
```

---

# License

This project is licensed under the **MIT License**.

See the `LICENSE` file for details.

---

# Author

**Dr. Sanjay Agal**

Professor & Head  
Department of Artificial Intelligence & Data Science  
Parul University  
Vadodara, Gujarat, India

Research Interests

- Artificial Intelligence
- Deep Learning
- Financial Machine Learning
- Time Series Forecasting
- Explainable AI
- Quantitative Finance

---

# Acknowledgements

This work was developed for academic research in financial artificial intelligence and volatility forecasting. Contributions from the research community are welcome.

---

## ⭐ Support

If you find this repository useful, please consider:

⭐ Starring the repository

🍴 Forking the project

📚 Citing the associated publication

🤝 Contributing through pull requests

---

**FinAnalyzeNet** aims to provide a reproducible, scalable, and high-performance benchmark for deep learning-based financial volatility forecasting.