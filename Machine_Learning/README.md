# Machine Learning

Academic projects completed as part of the Statistical Methods of Machine Learning course at the Department of Computer Engineering and Informatics (CEID), University of Patras.

This collection covers supervised regression and classification, time-series forecasting, natural language processing (NLP), pretrained Transformer embeddings, regularization, feature engineering, dimensionality reduction and experimental model evaluation.

## Project overview

| Project | Task | Main techniques |
| --- | --- | --- |
| Assignment 1 | Monthly stock-price forecasting | Linear and polynomial regression, Lasso, Ridge, PCA, Factor Analysis, RFE |
| Assignment 2 | Email spam classification | Naive Bayes, Sentence Transformers, K-NN, SVM, PCA, Logistic Regression |

## 1. Time-series forecasting with regression models

### Data and methodology

- Collected historical monthly S&P Global (SPGI) stock-price and trading-volume data through the Alpha Vantage API, covering the period 2001–2025.
- Stored the data in CSV format, applied Gaussian smoothing (sigma = 1), and constructed lagged features from the two preceding months.
- Used a chronological training/validation split (training through 2023 and validation during 2024–2025).
- Compared one-step-ahead predictions, which use observed previous values, with recursive multi-step predictions, which feed model estimates back into the input.
- Trained linear regression and second-degree polynomial regression models with L1 (Lasso) and L2 (Ridge) regularization.
- Compared Principal Component Analysis (PCA), Factor Analysis and Recursive Feature Elimination (RFE) for reducing four initial features to two.
- Evaluated prediction errors with Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE), and visualized predicted and reference time series.

### Selected reported validation results

| Configuration | MAE | RMSE |
| --- | ---: | ---: |
| Linear regression — one-step ahead | 7.33 | 8.99 |
| Linear regression — recursive | 56.78 | 62.54 |
| Polynomial regression — Ridge | 23.55 | 26.79 |
| Polynomial regression — Lasso | 8.61 | 11.17 |
| PCA (2 components) | 12.55 | 15.92 |
| Factor Analysis (2 factors) | 12.53 | 15.90 |
| RFE (2 selected features) | 7.29 | 8.95 |

The experiments highlight error accumulation in recursive forecasting and the importance of choosing informative input variables. RFE selected the two lagged price features and performed better than the two dimensionality-reduction alternatives in the reported comparison.

A final coursework experiment refitted the linear model using data through November 2025 and generated subsequent one-step and recursive forecasts. The results are academic estimates, not investment recommendations. The report does not establish whether smoothing was causal or fitted separately within each temporal split; potential look-ahead bias should be checked before interpreting these metrics as genuine out-of-sample forecasting performance.

## 2. Email spam classification using text embeddings

### Data preparation and NLP pipeline

- Loaded the `emails.csv` dataset and shuffled the examples before constructing training, validation and test subsets.
- Preprocessed text through lowercasing, punctuation and special-character removal, and stopword filtering.
- Established a word-frequency-based Naive Bayes baseline.
- Generated 384-dimensional semantic embeddings using the pretrained Sentence Transformers model `paraphrase-multilingual-MiniLM-L12-v2`.
- Compared K-Nearest Neighbors (K-NN) across different neighborhood sizes and Support Vector Machines (SVMs) with linear, polynomial and radial basis function (RBF) kernels.
- Applied PCA with multiple explained-variance thresholds (90%, 95% and 99%) and evaluated the resulting reduced feature representations.
- Trained Logistic Regression using only 10 principal components to study the trade-off between feature dimensionality and classification performance.

### Reported validation performance

| Model or configuration | Accuracy |
| --- | ---: |
| Naive Bayes baseline | ~99% |
| K-NN (k = 1) | 96.90% |
| SVM — linear kernel | 97.30% |
| SVM — polynomial kernel | 98.20% |
| SVM — RBF kernel | 97.80% |
| PCA (90% retained variance; 111 components) | 95.90% |
| Logistic Regression on 10 PCA components | 94.40% |

The reported Naive Bayes validation ROC AUC was approximately 0.99. The polynomial kernel achieved the highest validation accuracy among the tested SVM variants. Reducing the embedding dimension from 384 to 10 still produced 94.40% validation accuracy with Logistic Regression.

These are validation results from the coursework, not independently verified test-set scores or external benchmarks. The Transformer was used as a pretrained feature extractor; the coursework does not establish that it was fine-tuned or trained from scratch.

## Technologies and skills

- **Python:** data processing, numerical experiments, model development and visualization.
- **Statistical machine learning:** linear and polynomial regression, Lasso, Ridge, Naive Bayes, K-NN, SVM and Logistic Regression.
- **NLP:** text preprocessing, word-frequency representations and pretrained Transformer-based semantic embeddings via Sentence Transformers.
- **Feature engineering:** lagged inputs, regularization, PCA, Factor Analysis and RFE.
- **Evaluation:** chronological splitting, train/validation/test workflow, MAE, RMSE, classification accuracy and ROC AUC; comparison of model complexity and predictive error.
- **Data acquisition:** API-based historical data collection and CSV handling.

## Running the projects

The projects are contained in their respective coursework directories. Install the dependencies referenced by the scripts and provide the necessary input datasets. The spam classification project requires `emails.csv` and access to the pretrained Sentence Transformers model (or an existing local model cache). The forecasting project can use the provided historical CSV when available; API-based retrieval may require an Alpha Vantage credential. Keep any credentials local and never commit API keys, private emails or sensitive data to GitHub. Input paths and dependency versions may need to be adjusted; execution has not been independently verified.

## Academic context

These projects demonstrate practical experience with the supervised machine learning workflow, from data preparation and feature representation to training, model comparison and evaluation. The results are reported with the limitations of their coursework experiments rather than as production performance guarantees.
