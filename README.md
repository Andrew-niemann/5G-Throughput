# 5G mmWave Throughput Classification

This project predicts commercial 5G mobile network throughput bands (Low, Medium, High) using cellular sensor telemetry and machine learning.

## Overview

Cellular throughput, especially on high-frequency mmWave networks, fluctuates quickly due to obstacles and movement. This pipeline explores whether past network behavior and signal data can accurately forecast future throughput performance using a chronological train/test split.

Key features of this approach:
- Chronological data splitting to mimic real-world prediction (training on past data, testing on the future).
- Time-series feature engineering, including lagged throughput and rolling averages, which significantly improves prediction accuracy.
- Comparison between a Random Forest classifier and a scaled Logistic Regression model.

## Project Files

- `throughput_prediction.ipynb`: The main notebook containing the pipeline.
- `Lumos5G-v1.0.csv`: The dataset containing cellular telemetry.
- `model_comparison_timeline.png`: Generated plot comparing model predictions against the true throughput.

## Setup and Requirements

Make sure you have Python installed along with the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## How to Run

1. Place `Lumos5G-v1.0.csv` in the root directory.
2. Open the notebook and run the cells in order:
   - **Cell 1:** Loads data, sorts chronologically, creates lag features, and splits the dataset.
   - **Cell 2:** Trains the Random Forest and Logistic Regression models and prints evaluation metrics.
   - **Cell 3:** Calculates the baseline accuracy and generates the timeline comparison plot.

## Results Summary

Both models achieve around **52% accuracy**, a clear improvement over random guessing, driven largely by time-series persistence (lagged features). 

- **Random Forest:** Handles non-linear feature interactions across signal metrics and lags.
- **Logistic Regression:** Uses feature scaling (`StandardScaler`) to balance signal strength and throughput values.

## Limitations

Because the test set represents a later time segment, environmental shifts and tower handoffs create distribution drift, capping static model accuracy. Future improvements could include explicit 5G metrics (`nr_rsrp`) and spatial coordinates.

## References

- **Dataset:** Lumos5G dataset (`Lumos5G-v1.0.csv`) for cellular telemetry.
- **Libraries:** Python, Pandas, NumPy, Scikit-Learn, and Matplotlib.