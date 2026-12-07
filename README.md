# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027)**

## Project Description
This project explores water quality measurements from `water_potability.csv`, performs data cleaning and exploratory visualization, trains three binary classification models using scikit-learn pipelines (with leak-free median imputation and feature scaling where needed), evaluates them on a stratified held-out test set, and saves the trained models for reuse.

## Dataset Description
- **File:** `water_potability.csv`
- **Size:** 3,276 rows, 10 columns (0 duplicate rows)
- **Features (9):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Target:** `Potability` (`0` = Non-Potable, `1` = Potable)
- **Missing Values:**
  - `Sulfate`: 781 (23.84%)
  - `ph`: 491 (14.99%)
  - `Trihalomethanes`: 162 (4.95%)
  - All other columns: 0 missing values
- **Class Distribution:**
  - `0` (Non-Potable): 1,998 samples (60.99%)
  - `1` (Potable): 1,278 samples (39.01%)

## Installation & Running the Notebook
1. Create and activate a Python virtual environment (Python 3.11 or 3.12 recommended):
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter and open `Water_Quality_Prediction_and_Analysis.ipynb`:
   ```bash
   jupyter notebook Water_Quality_Prediction_and_Analysis.ipynb
   ```
   Then run all cells top to bottom (**Kernel → Restart & Run All**). *(Alternatively, upload the notebook and `water_potability.csv` to Google Colab and run all cells.)*

## Models Used
All models use a scikit-learn `Pipeline` with `SimpleImputer(strategy="median")` fit only on the training split (80% train / 20% test, stratified, `random_state=42`):
1. **Logistic Regression** (`SimpleImputer` + `StandardScaler` + `LogisticRegression(random_state=42, max_iter=1000)`) → saved to `logistic_regression_model.joblib`
2. **Decision Tree** (`SimpleImputer` + `DecisionTreeClassifier(random_state=42)`) → saved to `decision_tree_model.joblib`
3. **Random Forest** (`SimpleImputer` + `RandomForestClassifier(random_state=42)`) → saved to `random_forest_model.joblib`

## Results Summary (Test Set: 656 Samples)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | 0.5960 | 0.4813 | 0.4531 | **0.4668** |
| **Random Forest** | **0.6631** | **0.6446** | 0.3047 | 0.4138 |
| **Logistic Regression** | 0.6098 | 0.0000 | 0.0000 | 0.0000 |

- **Highest F1-Score:** Decision Tree (`0.4668`), with the best balance of precision (`0.4813`) and recall (`0.4531`).
- **Highest Accuracy & Precision:** Random Forest (`0.6631` accuracy, `0.6446` precision), though with lower recall (`0.3047`).
- **Top Features (Tree-Based Models):** `ph` (RF: `0.1295`, DT: `0.1370`), `Sulfate` (RF: `0.1283`, DT: `0.1366`), `Hardness` (RF: `0.1215`, DT: `0.1169`), `Chloramines` (RF: `0.1156`, DT: `0.1256`), and `Solids` (RF: `0.1123`, DT: `0.1370`).

## Limitations
Predictions from these machine learning models are **not a substitute for official laboratory water testing**. The dataset contains substantial missing values (`Sulfate` and `ph`), omits critical microbiological and toxicological safety indicators (such as bacteria, viruses, and heavy metals), and the models' test-set F1-scores (`0.4668` best) are not sufficient to certify water as safe for human consumption.
