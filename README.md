# 🛍️ Segmentation of Retail Customers via Dimensionality Reduction and Clustering

> **End-to-end unsupervised ML pipeline** — EDA & feature engineering → PCA dimensionality reduction → K-Means / Agglomerative Clustering → actionable customer profiling for targeted marketing strategies.

---

## 📌 Project Overview

This project applies **unsupervised machine learning** to a retail marketing dataset of **2,216 customer records** to identify distinct behavioral segments. The pipeline includes exploratory data analysis, feature engineering of 12 derived variables, PCA-based dimensionality reduction, and a validated 4-cluster model — resulting in interpretable customer profiles and actionable marketing insights.

**Timeline:** September 2025
**Type:** Personal Project
**Domain:** Retail / Marketing Analytics

---

## 📁 Repository Structure

```
customer-segmentation/
│
├── data/
│   └── marketing_campaign.csv
│
├── notebooks/
│   └── CUSTOMER_SEGMENTATION_Project.ipynb
│
└── README.md
```

---

## 🛠️ Tech Stack

| Layer                    | Library / Tool                                      |
| ------------------------ | --------------------------------------------------- |
| Data Manipulation        | `pandas`, `numpy`                                   |
| Visualization            | `matplotlib`, `seaborn`, `plotly`                   |
| Missing Data             | `missingno`                                         |
| Preprocessing            | `sklearn.preprocessing.StandardScaler`              |
| Dimensionality Reduction | `sklearn.decomposition.PCA`                         |
| Clustering               | `sklearn.cluster.KMeans`, `AgglomerativeClustering` |
| Model Selection          | `yellowbrick.cluster.KElbowVisualizer`              |

---

## 📦 Dataset

**Source:** `marketing_campaign.csv` (tab-separated)
**Raw shape:** 2,240 rows × 29 columns
**Post-cleaning shape:** 2,216 rows (24 rows removed due to missing Income values)

### Original Features

| Category          | Columns                                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------- |
| Demographics      | `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome`                            |
| Enrollment        | `Dt_Customer`                                                                                           |
| Purchase Behavior | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds`       |
| Channel Activity  | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth` |
| Campaign Response | `AcceptedCmp1–5`, `Response`, `Complain`                                                                |

---

## 🔧 Feature Engineering

12 new variables were created to enhance clustering performance:

| Feature          | Description                                                |
| ---------------- | ---------------------------------------------------------- |
| `Age`            | `2025 - Year_Birth`                                        |
| `Spent`          | Total spend across all product categories                  |
| `is_parent`      | `True` if `Kidhome + Teenhome > 0`                         |
| `Children`       | Total number of children (`Kidhome + Teenhome`)            |
| `Living_With`    | Simplified marital status: `Alone` / `Partner`             |
| `Family_Size`    | Household size derived from living status + children       |
| `Education`      | Recoded into `Undergraduate` / `Graduate` / `Postgraduate` |
| `Total_Promos`   | Sum of all campaign acceptance flags                       |
| Encoded Features | `Education` and `Living_With` converted to numeric labels  |

**Dropped columns before modeling:**
`Marital_Status`, `Dt_Customer`, `Z_CostContact`, `Z_Revenue`, `Year_Birth`, `ID`

---

## 📊 Exploratory Data Analysis

Key visualizations performed:

* Age distribution (KDE plot)
* Income vs. total spending scatter plot (outliers removed)
* Education vs parenting status analysis
* Family size distribution
* Spending behavior across education levels
* Correlation heatmap of engineered features

---

## 🔬 Modeling Pipeline

### 1. Preprocessing

* Standardized features using `StandardScaler`
* Removed campaign-response variables before scaling to prevent data leakage

---

### 2. Dimensionality Reduction (PCA)

* Reduced feature space to **3 principal components**
* **PC1 explains ~38% variance**, indicating strong influence of income and spending patterns
* 3D visualization confirms separable structure in reduced space

---

### 3. Clustering

* Optimal cluster count determined using **Elbow Method (K = 4)**
* Applied **Agglomerative Clustering** on PCA-reduced data
* Cluster labels mapped back to original dataset for interpretation

---

## 👥 Cluster Profiles

| Cluster | Segment                  | Income | Spending | Family Size           | Key Characteristics                 |
| ------- | ------------------------ | ------ | -------- | --------------------- | ----------------------------------- |
| 0       | Low-Income Low-Spend     | Low    | Low      | Small (≤3), with kids | Younger families; low engagement    |
| 1       | Mid-Income Deal Seekers  | Medium | High     | Medium–Large (2–4)    | Highly responsive to discounts      |
| 2       | High-Income High-Spend ⭐ | High   | High     | Small (≤2), no kids   | Premium customers; highest value    |
| 3       | Mid-Income Low-Spend     | Medium | Low      | Large (2–5)           | Older households; moderate activity |

> Cluster 2 is the most valuable segment and should be prioritized for premium and loyalty campaigns.

---

## 📈 Key Findings

* PCA **PC1 captures ~38% variance**, driven primarily by income and spending behavior
* Deal-based promotions increase engagement by **~27%**, especially for Clusters 1 and 3
* Parent-heavy clusters (0 and 3) show lower discretionary spending and weaker campaign response
* Overall campaign acceptance is low, indicating inefficiency in generic targeting
* High-income cluster (Cluster 2) contributes most revenue but is less price-sensitive

---

## 🎯 Strategic Recommendations

| Segment        | Strategy                                                         |
| -------------- | ---------------------------------------------------------------- |
| Cluster 2      | Loyalty rewards, premium products, exclusive access              |
| Clusters 1 & 3 | Discounts, bundles, family-oriented offers                       |
| Cluster 0      | Entry-level pricing, trial offers, budget campaigns              |
| All Segments   | Shift from mass marketing → personalized cluster-based campaigns |

---

## 🚀 How to Run

### Install dependencies

```bash
pip install pandas numpy seaborn matplotlib plotly missingno scikit-learn yellowbrick
```

---

### Run project

1. Place `marketing_campaign.csv` inside `/data`
2. Open notebook:

```bash
jupyter notebook notebooks/CUSTOMER_SEGMENTATION_Project.ipynb
```

3. Run all cells sequentially

---

## 📬 Contact

For questions or collaboration, feel free to reach out or open an issue.

---

*Built with Python, scikit-learn & exploratory data science workflows.*

---
