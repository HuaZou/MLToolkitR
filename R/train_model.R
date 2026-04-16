#' @title Train Machine Learning Models for Classification and Regression
#'
#' @description
#' This function provides a comprehensive interface for training both classification and regression models
#' using various machine learning algorithms. It supports automatic hyperparameter tuning, preprocessing
#' integration, and flexible model configuration.
#'
#' @details
#' The function implements a standardized training pipeline supporting all major machine learning
#' algorithms. For classification tasks, it automatically handles binary and multiclass problems
#' with appropriate metrics. For regression tasks, it supports continuous value prediction with
#' various evaluation metrics.
#'
#' \itemize{
#'   \item Automatically handles binary/multiclass classification and regression tasks
#'   \item Supports 15+ algorithms including XGBoost, LightGBM, CatBoost and Elastic Net
#'   \item Provides intelligent default parameter grids for each algorithm
#'   \item Integrates with the `preprocess_data()` function for data preparation
#' }
#'
#' For advanced usage, custom tuning grids can be provided via `tuneGrid`.
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param x Required. A data.frame or matrix of predictors.
#' @param y Required. A response vector - factor for classification or numeric for regression.
#' @param method Required. ML algorithm to use. Options include:
#'   \itemize{
#'     \item Classification: "logreg", "svm", "knn", "nb", "rpart", "rf", "xgb", "lgbm", "catboost", "nnet"
#'     \item Regression: "lm", "ridge", "lasso", "elasticnet", "svr", "rpart", "rf", "xgb", "lgbm", "catboost", "nnet"
#'   }
#' @param task Required. Either "classification" or "regression".
#' @param tune Optional. Logical, whether to perform hyperparameter tuning. Default = TRUE.
#' @param tuneLength Optional. Number of parameter combinations to try if tuning. Default = 5.
#' @param tuneGrid Optional. A custom tuning grid (overrides tuneLength if supplied). Default = NULL.
#' @param trControl Optional. A caret `trainControl` object. If NULL, default 5-fold CV is used.
#' @param preprocess Optional. Logical; whether to preprocess input features. Default = FALSE
#' @param preprocess_args Optional list of preprocessing options passed to `preprocess_data()`.
#'        Available parameters include:
#'        \describe{
#'          \item{center}{Logical; whether to center variables (mean = 0). Default = TRUE}
#'          \item{scale}{Logical; whether to scale variables (SD = 1). Default = TRUE}
#'          \item{impute}{Logical; whether to impute missing values. Default = TRUE}
#'          \item{impute_method}{Imputation method: "median" (default), "mean", or "knn"}
#'          \item{remove_collinear}{Logical; remove highly collinear features. Default = TRUE}
#'          \item{collinear_cutoff}{Correlation threshold for collinearity. Default = 0.9}
#'          \item{check_imbalance}{Logical; whether to assess class imbalance. Default = FALSE}
#'          \item{target}{Response vector (only needed if check_imbalance = TRUE)}
#'          \item{min_variance}{Minimum variance threshold for feature filtering. Default = 0.001}
#'          \item{verbose}{Logical; whether to print progress messages. Default = TRUE}
#'          \item{seed}{Random seed for reproducibility. Default = NULL}
#'        }
#' @param metric Performance metric to optimize
#' @param metric Optional. Performance metric to optimize. Defaults to "Accuracy" for classification
#'   and "RMSE" for regression.
#' @param ... Additional arguments passed to training functions
#'
#' @return A model object with the following structure:
#' \describe{
#'   \item{For caret-based models (rf, glmnet, svm, etc.)}{
#'     Standard `train` object from caret package with additional elements:
#'     \itemize{
#'       \item \code{training_params}: List containing task type, method name, preprocessing info
#'       \item \code{finalModel}: The actual trained model
#'       \item \code{results}: Tuning results
#'       \item \code{bestTune}: Selected best parameters
#'     }
#'   }
#'   \item{For LightGBM models}{
#'     Custom object of class \code{lgbm.caret} containing:
#'     \itemize{
#'       \item \code{lgb_model}: The raw LightGBM model (class \code{lgb.Booster})
#'       \item \code{training_params}: Metadata about training configuration
#'     }
#'   }
#'   \item{For CatBoost models}{
#'     Custom object of class \code{catboost.Model} containing:
#'     \itemize{
#'       \item Native CatBoost model object
#'       \item \code{training_params}: Metadata about training configuration
#'     }
#'   }
#' }
#' All returned objects include these common components:
#' \itemize{
#'   \item \code{predict} method for making new predictions
#'   \item \code{training_params$metric}: The evaluation metric used
#'   \item \code{training_params$preprocess}: Whether preprocessing was applied
#' }
#'
#' @import caret
#' @importFrom lightgbm lgb.train lgb.Dataset
#'
#' @examples
#'
#' \dontrun{
#' # Classification example with Random Forest
#'
#' rf_grid <- expand.grid(
#'   mtry = c(2, 5, 8)
#' )
#' model <- train_model(
#'   x = data_class[, -which(names(data_class) == "NObeyesdad")],  # exclude target column
#'   y = data_class$NObeyesdad,
#'   method = "rf",
#'   task = "classification",
#'   tune = TRUE,
#'   tuneGrid = rf_grid
#' )
#'
#' # Regression example with XGBoost
#'
#' model <- train_model(
#'   x = data_reg[, -which(names(data_reg) == "price")],  # exclude target column
#'   y = data_reg$price,
#'   method = "xgb",
#'   task = "regression",
#'   tune = TRUE
#' )
#' }
#'
#' @export
#'
train_model <- function(
    x,
    y,
    method = "rf",
    task = c("classification", "regression"),
    tune = TRUE,
    tuneLength = 5,
    tuneGrid = NULL,
    trControl = NULL,
    preprocess = FALSE,
    preprocess_args = list(),
    metric = NULL,
    ...) {

  # Validate inputs
  task <- match.arg(task)

  if (!is.data.frame(x) && !is.matrix(x)) {
    stop("x must be a data.frame or matrix")
  }
  if (length(y) != nrow(x)) {
    stop("Length of y must match number of rows in x")
  }

  # Method-task compatibility check
  classification_methods <- c("logreg", "svm", "knn", "nb", "rpart", "rf", "xgb", "lgbm", "catboost", "nnet")
  regression_methods <- c("lm", "ridge", "lasso", "elasticnet", "svr", "rpart", "rf", "xgb", "lgbm", "catboost", "nnet")

  method <- tolower(method)
  if (task == "classification" && !method %in% classification_methods) {
    stop("Method '", method, "' not suitable for classification")
  }
  if (task == "regression" && !method %in% regression_methods) {
    stop("Method '", method, "' not suitable for regression")
  }

  # Convert method names to caret's naming convention
  method_map <- list(
    "logreg" = "glm",
    "svm" = "svmRadial",
    "knn" = "knn",
    "nb" = "nb",
    "rpart" = "rpart",
    "rf" = "rf",
    "xgb" = "xgbTree",
    "lgbm" = "lgbm",
    "catboost" = "catboost",
    "nnet" = "nnet",
    "lm" = "lm",
    "ridge" = "ridge",
    "lasso" = "glmnet",
    "elasticnet" = "glmnet",
    "svr" = "svmRadial"
  )
  caret_method <- method_map[[method]]

  # Multiclass compatibility check
  if (task == "classification") {
    if (!is.factor(y)) y <- as.factor(y)
    num_classes <- length(levels(y))

    if (num_classes > 2) {
      # Methods with limited multiclass support
      limited_multiclass <- c("glm", "svmRadial", "nb")

      if (caret_method %in% limited_multiclass) {
        if (caret_method == "glm") {
          warning("Logistic regression (glm) is primarily for binary classification. ",
                  "Using multinomial regression instead.")
          caret_method <- "multinom"
        }
        else if (caret_method == "svmRadial") {
          warning("SVM may have performance issues with ", num_classes, " classes. ",
                  "Consider one-vs-rest or one-vs-one strategies.")
        }
        else if (caret_method == "nb") {
          if (num_classes > 10) {
            warning("Naive Bayes may perform poorly with many classes (", num_classes, ")")
          }
        }
      }
    }
  }

  # Preprocess data if requested
  if (preprocess) {
    pp_result <- do.call(preprocess_data, c(list(data = x), preprocess_args))
    x <- pp_result$data
  }

  # Set default metric if not specified
  if (is.null(metric)) {
    metric <- if (task == "classification") {
      if (length(unique(y)) == 2) {"ROC"} else {"Accuracy"}
    } else {
      "RMSE"
    }
  }

  # Set up train control
  if (is.null(trControl)) {
    trControl <- caret::trainControl(
      method = "cv",
      number = 5,
      classProbs = (task == "classification"),
      summaryFunction = if (metric == "ROC") {caret::twoClassSummary} else {caret::defaultSummary},
      savePredictions = "final",
      verboseIter = TRUE
    )
  }

  # Enhanced default hyperparameter grids
  default_grids <- list(
    # Classification grids
    glm = NULL,  # logistic regression
    svmRadial = expand.grid(
      C = 2^seq(-5, 5, length.out = 11),
      sigma = 2^seq(-10, 0, length.out = 11)
    ),
    knn = expand.grid(k = seq(1, 30, by = 2)),
    nb = expand.grid(
      fL = c(0, 0.5, 1),
      usekernel = c(TRUE, FALSE),
      adjust = seq(0.5, 2, by = 0.5)
    ),
    rpart = expand.grid(cp = seq(0.001, 0.1, length.out = 20)),
    rf = expand.grid(mtry = floor(seq(1, min(ncol(x), sqrt(ncol(x)) + 3), by = 2))),
    xgbTree = expand.grid(
      nrounds = 100,
      max_depth = c(3, 6, 9),
      eta = c(0.01, 0.1, 0.3),
      gamma = c(0, 0.1, 0.2),
      colsample_bytree = c(0.6, 0.8, 1),
      min_child_weight = c(1, 3, 5),
      subsample = c(0.5, 0.75, 1)
    ),
    lgbm = data.frame(
      num_leaves = 31, learning_rate = 0.1,
      feature_fraction = 0.8, min_data_in_leaf = 20
    ),
    catboost = data.frame(
      depth = 6, learning_rate = 0.1,
      iterations = 100, l2_leaf_reg = 3
    ),
    nnet = expand.grid(
      size = seq(1, 10, by = 2),
      decay = c(0, 0.001, 0.1, 0.5, 1)
    ),

    # Regression grids
    lm = NULL,
    ridge = expand.grid(lambda = 10^seq(-5, 5, length.out = 21)),
    lasso = expand.grid(alpha = 1, lambda = 10^seq(-5, 5, length.out = 21)),
    elasticnet = expand.grid(
      alpha = seq(0, 1, by = 0.1),
      lambda = 10^seq(-5, 5, length.out = 21)),
    svmRadial = expand.grid(
      C = 2^seq(-5, 5, length.out = 11),
      sigma = 2^seq(-10, 0, length.out = 11)
    )
  )

  # Set up tuning parameters
  if (tune) {
    if (is.null(tuneGrid)) {
      tuneGrid <- default_grids[[caret_method]]
    }
  } else {
    tuneGrid <- NULL
    tuneLength <- 1
  }

  # Convert y to factor for classification
  if (task == "classification") {
    if (!is.factor(y)) y <- as.factor(y)
    if (metric == "ROC" && length(levels(y)) != 2) {
      warning("ROC metric only available for binary classification. Using Accuracy instead.")
      metric <- "Accuracy"
      trControl$summaryFunction <- caret::defaultSummary
    }
  }

  # Check for NA values in the data
  if (any(is.na(x)) || any(is.na(y))) {
    stop("NA values detected in features or target variable")
  }

  # Check for constant/invariant features
  zero_var <- caret::nearZeroVar(x)
  if (length(zero_var) > 0) {
    warning("Removing ", length(zero_var), " near-zero variance features")
    x <- x[, -zero_var]
  }

  # Verify target variable is numeric for regression
  if (task == "regression" && !is.numeric(y)) {
    stop("For regression, y must be numeric")
  }

  # Train model
  if (method == "lgbm") {
    if (!requireNamespace("lightgbm", quietly = TRUE)) {
      stop("LightGBM requires 'lightgbm' package: install.packages('lightgbm')")
    }
    # Convert data to LightGBM format
    lgb_data <- lightgbm::lgb.Dataset(
      data = as.matrix(x),
      label = if (task == "classification") as.numeric(y)-1 else y
    )

    params <- list(
      objective = if (task == "classification") {"multiclass"} else {"regression"},
      metric = if (task == "classification") {"multi_logloss"} else {"rmse"}
    )
    if (task == "classification") {
      params$num_class <- length(unique(y))
    }

    if (!is.null(tuneGrid) && tune) {
      params <- modifyList(params, as.list(tuneGrid))
    }

    model <- lightgbm::lgb.train(
      params = params,
      data = lgb_data,
      nrounds = if (!is.null(params$nrounds)) params$nrounds else 100,
      verbose = -1
    )

    model <- structure(
      list(
        lgb_model = model,
        training_params = list(
          task = task,
          method = method,
          preprocess = preprocess,
          metric = metric,
          classes = levels(y)
        )
      ),
      class = c("lgbm.caret", "caretModel")
    )
  } else if (method == "catboost") {
    if (!requireNamespace("catboost", quietly = TRUE)) {
      stop("CatBoost requires 'catboost' package: devtools::install_github('catboost/catboost', subdir = 'catboost/R-package')")
    }
    # Convert data to CatBoost format
    cat_data <- catboost::catboost.load_pool(data = x, label = y)

    params <- list(
      loss_function = if (task == "classification") "MultiClass" else "RMSE",
      iterations = if (!is.null(tuneGrid$iterations)) tuneGrid$iterations else 100,
      thread_count = parallel::detectCores() - 1
    )

    if (!is.null(tuneGrid) && tune) {
      params <- modifyList(params, as.list(tuneGrid))
    }

    model <- catboost::catboost.train(
      learn_pool = cat_data,
      params = params
    )

    model$training_params <- list(
      task = task,
      method = method,
      preprocess = preprocess,
      metric = metric,
      classes = levels(y)
    )
    class(model) <- c("catboost.Model", "caretModel")
  } else {
    model <- tryCatch(
      {

      # doParallel effect model training
      doParallel::registerDoParallel(parallel::makeCluster(1))
      on.exit(parallel::stopCluster(parallel::makeCluster(1)))

        caret::train(
          x = x,
          y = y,
          method = caret_method,
          metric = metric,
          trControl = trControl,
          tuneLength = if (is.null(tuneGrid)) {tuneLength} else {NULL},
          tuneGrid = tuneGrid
        )
      },
      error = function(e) {
        stop("Model training failed: ", e$message)
      }
    )
  }

  # Add metadata
  model$training_params <- list(
    task = task,
    method = method,
    preprocess = preprocess,
    preprocess_args = if (preprocess) preprocess_args else NULL,
    metric = metric,
    classes = levels(y)
  )

  return(model)
}
