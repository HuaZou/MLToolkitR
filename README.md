<!-- README.md is generated from README.Rmd. Please edit that file -->

# MLToolkitR: A Unified Framework for Classification, Regression, and Model Interpretation

## Overview

MLToolkitR provides a unified interface for end-to-end machine learning
workflows in R, supporting both classification and regression tasks.
Designed for simplicity and reproducibility, it encapsulates best
practices for data preprocessing, model training, evaluation, and
interpretation.

## :sunny: Key Features

### Unified Machine Learning Interface

- Single API for classification and regression tasks
- Consistent syntax across all supported algorithms
- Automatic handling of categorical variables and missing data

### Supported Algorithms

| Category | Algorithms |
|----|----|
| **Classification** | Logistic Regression, SVM, k-NN, Naive Bayes, Decision Trees, Random Forest, XGBoost, LightGBM, CatBoost, Neural Networks |
| **Regression** | Linear/Ridge/Lasso Regression, SVR, Decision Trees, Random Forest, XGBoost, Neural Networks |

### Advanced Functionality

- Automated hyperparameter tuning with cross-validation
- SHAP-based model interpretation using `iml`
- Comprehensive performance metrics visualization
- Parallel processing support for faster training

## :arrow_double_down: Installation

### 📦 Package Dependencies

This package leverages a variety of R packages for model building,
interpretation, visualization, and optimization. Dependencies are
grouped by functionality:

#### Data Preprocessing & Feature Selection

- `Boruta`: All-relevant feature selection

#### Statistical Utilities

- `Hmisc`: Correlation matrices and tests
- `stats`: Base R statistical tools

#### Model Training

- `caret`: Core model training and evaluation
- `glmnet`: Regularized regression
- `lightgbm`: Gradient boosting
- `xgboost`: Extreme gradient boosting

#### Model Interpretation

- `DALEX`: Global & local model explanations
- `iml`: SHAP and feature importance
- `lime`: Local Interpretable Model-agnostic Explanations
- `inTrees`: Rule extraction from tree ensembles
- `WhatIf`: Counterfactual analysis
- `pdp`: Partial Dependence Plots

#### Visualization

- `ggplot2`: Base plotting
- `ggbeeswarm`: Enhanced scatter plot aesthetics
- `ggpubr`: Plot arrangement
- `pROC`: ROC curve plotting and AUC
- `corrplot`: Correlation visualization
- `scales`: Pretty labeling (e.g., percentages)
- `grDevices`: Plot recording

#### Parallel & Utility Tools

- `foreach`, `doParallel`, `parallel`: Parallel processing
- `purrr`: Functional programming (e.g., `map_dfr`)
- `utils`: Utility functions (e.g., `sessionInfo`)

### Release Version

``` r
install.packages("MLToolkitR")
```

### Development Version

``` r
# install.packages("devtools")
devtools::install_github("huazou/MLToolkitR", 
                        dependencies = c("Depends", "Imports", "LinkingTo"))
```

## 🚀 Quick Start

- classification

``` r
class_pipe_results <- ML_full_pipeline(
  data = data_class,
  target_name = "NObeyesdad",
  task_type = "classification",
  model_type = "rf"
)
```

- regression

``` r
reg_pipe_results <- ML_full_pipeline(
  data = data_reg,
  target_name = "price",
  task_type = "regression",
  execute_steps = list(
    explore = FALSE,      # Skip exploration
    preprocess = FALSE,   # Skip exploration
    explain = FALSE       # Skip SHAP explanation
  ),
  fs_method = "boruta",   # Use elastic net for feature selection
  model_type = "rf"       # Use boruta
)
```

## :book: Vignette

Using the following command and Choosing the `html` for more details.

``` r
utils::browseVignettes(package = "MLToolkitR")
```

## :sparkling_heart: Contributing

Welcome any contributions or comments, and you can file them
[here](https://github.com/HuaZou/MLToolkitR/issues).

## :trophy: Acknowledgement

Thanks all the developers of the methods integrated into **MLToolkitR**.

## :eight_pointed_black_star: Citation

Kindly cite by using `citation("MLToolkitR")` if you think
**MLToolkitR** helps you. Alternative way is Zou Hua (2025).
*MLToolkitR: A Unified Framework for Classification, Regression, and
Model Interpretation*. R package version 0.1.0,
\<URL:<https://github.com/HuaZou/MLToolkitR/>\>.

## :writing_hand: Authors

[Hua Zou](mailto:zouhua1@outlook.com)
