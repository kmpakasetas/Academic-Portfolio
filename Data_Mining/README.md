# Data Mining – Network Intrusion Detection

Academic team project developed for the Data Mining course at the Department of Computer Engineering and Informatics (CEID), University of Patras.

## Overview

This project investigates the use of supervised and unsupervised machine learning to analyze network traffic and distinguish benign flows from different categories of malicious activity. It uses the CIC-IDS2017 dataset and covers an end-to-end data mining workflow, from data preparation and exploratory analysis to model training, validation, evaluation and clustering.

## 1. Data Preprocessing and Exploratory Data Analysis

- Merged seven CSV files containing 2,604,998 network flow records and 79 columns.
- Cleaned column names, removed duplicate records and handled missing and infinite values.
- Removed two redundant features identified through correlation analysis.
- Produced a cleaned dataset of 2,303,057 records, 76 features and one target label.
- Performed descriptive statistical analysis, Pearson correlation analysis, distribution visualization and class imbalance analysis using heatmaps, histograms and boxplots.
- Identified a strongly imbalanced distribution: approximately 87.07% benign traffic, 7.50% DoS Hulk and 3.93% PortScan.

## 2. Supervised Machine Learning

The classification task compared three supervised learning algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

The experimental workflow included:

- Exclusion of classes with fewer than 1,000 records, resulting in 2,302,337 samples.
- Stratified 80/20 train–test split (1,841,869 training and 460,468 test records).
- Label encoding, feature standardization and balanced class weighting.
- Hyperparameter selection using grid search, comparing hold-out validation and cross-validation with macro F1 as the selection criterion.
- Evaluation using accuracy, macro precision, macro recall and macro F1.

### Reported test-set results

| Model | Hyperparameter selection | Accuracy | Macro recall | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| Logistic Regression | Hold-out | 88.90% | 97.50% | 58.32% |
| Logistic Regression | Cross-validation | 87.63% | 97.36% | 56.99% |
| Decision Tree | Hold-out | 99.87% | 98.12% | **97.86%** |
| Decision Tree | Cross-validation | 99.87% | 98.11% | 97.83% |
| Random Forest | Hold-out | 99.18% | 99.47% | 90.89% |
| Random Forest | Cross-validation | 99.07% | **99.49%** | 91.06% |

The Decision Tree achieved the highest reported macro F1, while Random Forest achieved the highest macro recall. The results illustrate why accuracy alone is insufficient for evaluating an imbalanced classification problem.

## 3. Unsupervised Learning and Clustering

A stratified sample of 15,000 network flows was used to explore structure in the data without relying on target labels during clustering.

- **K-Means:** comparison of 3, 5, 8 and 10 clusters.
- **Hierarchical clustering:** comparison of Ward, average and complete linkage, with dendrogram visualization.
- **DBSCAN:** investigation of density-based clustering across different neighborhood and minimum-sample parameters.
- **PCA:** two-dimensional visualization of high-dimensional network traffic data.
- **Cluster evaluation:** silhouette score, Davies–Bouldin index and comparison of cluster assignments with known class labels.

| Clustering configuration | Silhouette score | Davies–Bouldin index |
| --- | ---: | ---: |
| K-Means (k = 3) | 0.5747 | 0.8089 |
| Hierarchical (average linkage) | 0.9043 | 0.0640 |
| DBSCAN (eps = 2, min_samples = 20) | 0.3287 | Not reported |

The high internal scores of average-linkage clustering were interpreted cautiously because the method produced one dominant cluster and isolated outliers. The analysis demonstrates the importance of examining cluster composition alongside numerical metrics.

## Technologies and Skills

- Python 3.12 and Visual Studio Code
- pandas, NumPy – large-scale tabular data processing
- scikit-learn – preprocessing, classification, clustering and model selection
- Matplotlib, Seaborn – statistical visualization and evaluation
- SciPy – hierarchical clustering visualization
- Experimental comparison, class imbalance analysis and critical interpretation of ML results

## Setup and Dataset

Install the Python dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

The project uses the CIC-IDS2017 network traffic dataset. Some large source and generated CSV files are excluded from Git version control. To reproduce the complete workflow, obtain the required data from the dataset provider in accordance with its usage terms, place the CSV files in the expected project directory and run the preprocessing stage before classification or clustering.

## Report

The detailed coursework report is not included in this public portfolio.

The report provides the detailed methodology, figures, experimental outputs and discussion. The above results are transcribed from the report; they have not been independently reproduced for this README. The report's description and output disagree on the number of cross-validation folds, so the fold count is not specified here.

The classification results concern the reported random split and the retained categories of CIC-IDS2017, not independently collected network traffic or the excluded rare classes. This is an academic ML experiment, not a production-ready intrusion detection system.

## Contributors

- Konstantinos Mpakasetas
- Αλέξιος Ιωσήφ Φουσκαρής

Developed collaboratively as part of university coursework.
