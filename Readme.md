# 📄 DA5401 A7 – Multi-Class Model Selection using ROC and PRC Curves

This repository contains the **complete solution** for **DA5401 Assignment 7**, focusing on **advanced multi-class model selection** using **Receiver Operating Characteristic (ROC)** and **Precision–Recall Curve (PRC)** analyses.

---

## 🧩 Assignment Overview

| **Detail** | **Value** |
|-------------|------------|
| **Assignment Name** | DA5401 A7: Multi-Class Model Selection using ROC and Precision-Recall Curves |
| **Subject** | DA5401 – Data Analysis Lab |
| **Student Name** | *Jaydeep Makwana* |
| **Student ID (Roll Number)** | *DA25M013* |
| **Dataset** | UCI Landsat Satellite Dataset *(6 primary land cover classes)* |
| **Goal** | Model selection based on classifier behavior across probability thresholds |

---

## 🌟 Project Objective

The primary goal of this assignment was to evaluate and compare **multiple classification algorithms** under a **multi-class** scenario — not only by simple accuracy, but by analyzing how well each model performs **across different decision thresholds**.

We employ **One-vs-Rest (OvR)** evaluation to compute both **macro-averaged ROC curves** and **Precision–Recall Curves (PRC)**, enabling a fair, threshold-independent comparison.

---

## 🛠️ Models Under Comparison

Six diverse models (including a baseline) were tested to assess performance under various complexities and learning paradigms:

| **Model Class** | **Python Reference** | **Expected Performance** |
|-----------------|----------------------|---------------------------|
| K-Nearest Neighbors (KNN) | `KNeighborsClassifier` | Moderate / Good |
| Support Vector Machine (SVC) | `SVC(probability=True)` | Good |
| Decision Tree Classifier | `DecisionTreeClassifier` | Moderate |
| Naive Bayes (Gaussian) | `GaussianNB` | Poor / Variable |
| Logistic Regression | `LogisticRegression` | Good / Baseline |
| Dummy Classifier (Prior) | `DummyClassifier(strategy='prior')` | Baseline (Random Chance) |

---

## 📊 Key Steps and Analysis

### **Part A — Data Preparation & Baseline Evaluation**

| **Task** | **Details** | **Findings** |
|-----------|--------------|--------------|
| **Data Preparation** | Loaded `sat_train.csv` and `sat_test.csv`. Standardized features using `StandardScaler` to ensure comparability across models. | Dataset showed moderate class imbalance, validating the need for PRC analysis. |
| **Model Training** | All six classifiers trained successfully on scaled data. `SVC` configured with `probability=True` to enable ROC/PRC computation. | Models ready for evaluation across decision thresholds. |
| **Baseline Evaluation** | Calculated Accuracy and Weighted **F₁-Scores** on test data. | **KNN (0.904)** and **SVC (0.895)** outperformed others. Dummy Classifier confirmed random baseline. |

---

### **Part B — ROC Curve Analysis (Discrimination Power)**

**Methodology:**  
The ROC analysis used the **One-vs-Rest (OvR)** approach, plotting **True Positive Rate (TPR)** vs **False Positive Rate (FPR)** for each class, and averaging results using **Macro AUC**.

| **Model** | **Macro AUC Score** |
|------------|--------------------:|
| **SVC** | **0.985** |
| KNN | 0.979 |
| Naive Bayes (Gaussian) | 0.955 |
| Logistic Regression | 0.953 |
| Decision Tree | 0.900 |
| Dummy (Prior) | 0.500 |

**Insights:**
- **SVC** achieved the highest **AUC (0.985)**, reflecting strong discrimination ability across all classes.
- **Dummy Classifier (AUC = 0.500)** represented a random chance baseline, confirming evaluation validity.

---

### **Part C — Precision–Recall Curve (PRC) Analysis (Positive Prediction Reliability)**

**Methodology:**  
PRC curves were generated using the **OvR strategy**. The **Macro-Averaged Average Precision (AP)** was computed for each model.  
PRC is more informative than ROC when dealing with imbalanced data, as it does **not depend on True Negatives (TN)**.

| **Model** | **Macro AP Score** |
|------------|-------------------:|
| **KNN** | **0.922** |
| SVC | 0.918 |
| Logistic Regression | 0.812 |
| Naive Bayes (Gaussian) | 0.810 |
| Decision Tree | 0.737 |
| Dummy (Prior) | 0.167 |

**Interpretation:**
- **KNN** achieved the best **Macro-Averaged AP (0.922)** — indicating reliable probability calibration and stronger performance under recall pressure.
- **SVC**, though slightly behind, maintained exceptional ranking ability.
- **Dummy Classifier** remained flat at baseline (≈0.167), confirming no discriminative capability.

---

### **Part D — Final Recommendation**

| **Model** | **F₁-Weighted** | **F₁ Rank** | **Macro AUC** | **AUC Rank** | **Macro AP** | **AP Rank** |
|------------|:---------------:|:------------:|:--------------:|:-------------:|:-------------:|:------------:|
| **KNN** | **0.892** | **1** | 0.979 | 2 | **0.922** | **1** |
| **SVC** | 0.877 | 2 | **0.985** | **1** | 0.918 | 2 |
| Decision Tree | 0.832 | 3 | 0.900 | 5 | 0.737 | 5 |
| Naive Bayes | 0.783 | 4 | 0.955 | 3 | 0.811 | 4 |
| Logistic Regression | 0.744 | 5 | 0.953 | 4 | 0.812 | 3 |
| Dummy (Prior) | 0.062 | 6 | 0.500 | 6 | 0.167 | 6 |

---

### 🏆 **Recommended Model — K-Nearest Neighbors (KNN)**

**Justification:**
- 🥇 **Highest Precision–Recall Performance:** Macro AP = **0.922**  
- 📊 **Strongest F₁-Weighted Score:** **0.892** — excellent balance of Precision and Recall  
- 🌍 **Near-Top Discriminative Ability:** AUC = **0.979**, slightly behind SVC but with superior calibration

**Conclusion:**  
The **KNN classifier** offers the **most balanced and reliable** overall performance across all three major metrics (F₁, AUC, AP).  
It excels especially in maintaining high **Precision at high Recall**, making it the most **trustworthy choice for land cover classification**, where minimizing false positives is crucial.

---

## 🖥️ Running the Notebook

1. **Dependencies**
   ```bash
   pip install scikit-learn pandas numpy matplotlib seaborn
    ```




