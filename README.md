# 5G Throughput Band Classification

**CSCI 4900/6900: Artificial Intelligence of Things**

An offline trace-replay machine learning pipeline that predicts whether the next 5G measurement window will experience **Low**, **Medium**, or **High** network throughput using physical radio metrics and short-term historical throughput features.

---

## Project Overview

Mobile 5G connections experience rapid throughput swings due to user mobility, signal blockage, and tower handoffs. Rather than predicting noisy continuous Mbps values, this project frames throughput forecasting as a three-class classification problem to support adaptive edge applications (such as variable-bitrate video streaming and mobile offloading).

### Key Pipeline Features
* **Chronological Evaluation (No Data Leakage):** Sorts the `Lumos5G-v1.0.csv` dataset by sequence number (`seq_num`), uses the first 80% for training and final 20% for testing, and computes `Low` / `Medium` / `High` quantile boundaries strictly on the training set.
* **Feature Engineering:** Combines radio and mobility indicators (`movingSpeed`, `lte_rssi`, `lte_rsrp`, `lte_rsrq`, and optional 5G NR fields) with historical throughput lags (`throughput_lag1` and `throughput_rolling_mean`).
* **Parameter Sensitivity Sweep:** Evaluates `RandomForestClassifier` across tree depth (`max_depth`), ensemble size (`n_estimators`), rolling window length (`rolling_window`), and class weighting (`class_weight`), alongside a scaled `LogisticRegression` comparison and a naive persistence baseline.

---

## Repository Structure

```text
├── 5G_Throughput_Classification.ipynb   # Main 4-cell Jupyter notebook (or .py script)
├── Lumos5G-v1.0.csv                     # Input sensor trace dataset (place in root folder)
├── parameter_sensitivity.png            # Generated bar chart of parameter sweep vs. baseline
├── confusion_matrix_best.png            # Generated confusion matrix for optimal model (win=3)
├── model_comparison_timeline.png        # Generated 100-window replay plot
└── README.md                            # Project documentation and setup guide
```

---

## Environment Setup

### Prerequisites
* **Python 3.8+**
* **Dataset:** Download or place `Lumos5G-v1.0.csv` in the same directory as the notebook/script.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Andrew-niemann/5G-Throughput.git
   cd 5G-Throughput
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On macOS/Linux:
   source venv/bin/activate
   # On Windows:
   venv\Scripts\activate
   ```

3. **Install required Python packages:**
   ```bash
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```

---

## How to Run & Reproduce Results

1. Ensure `Lumos5G-v1.0.csv` is located in the working directory.
2. Launch Jupyter Notebook (or open the file in VS Code / Google Colab):
   ```bash
   jupyter notebook
   ```
3. Open the notebook and select **Kernel -> Restart & Run All** to execute all four stages cleanly:
   * **Cell 1:** Loads data, builds lag/rolling features, applies train-only quantile binning, and computes the naive persistence baseline (**0.387** accuracy / **0.344** macro-F1).
   * **Cell 2:** Runs the 12-configuration Random Forest parameter sweep and prints the summary table and classification report for the top model (`rolling_window=3`, achieving **0.635** accuracy and **0.623** macro-F1).
   * **Cell 3:** Generates and saves `parameter_sensitivity.png` and `confusion_matrix_best.png`.
   * **Cell 4:** Trains Logistic Regression and generates the 100-window trace replay plot (`model_comparison_timeline.png`).

---

## Summary of Results

| Model / Configuration | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| Naive Persistence Baseline | 0.387 | 0.344 |
| Default Random Forest (`win=5`, `depth=15`, `trees=200`) | 0.545 | 0.524 |
| **Best Random Forest (`win=3`, `depth=15`, `trees=200`)** | **0.635** | **0.623** |

---

## Attribution & Credits

* **Dataset:** Lumos5G-v1.0 mobile 5G/LTE throughput and radio measurement dataset.
* **Course Reference:** Adapted from the CSCI 4900/6900 (*Artificial Intelligence of Things*) Prism5G / 5G Throughput classification workflow.
* **Libraries:** `pandas`, `NumPy`, `scikit-learn`, and `Matplotlib`.