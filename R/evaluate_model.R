#' @title Evaluate model performance for classification or regression tasks
#'
#' @description
#' This function provides comprehensive evaluation metrics for both classification and regression models
#' trained using the \code{train_model} function. For classification tasks, it computes metrics including
#' accuracy, sensitivity, specificity, and AUC (for binary classification). For regression tasks, it
#' calculates RMSE, R-squared, MAE, and other common regression metrics. The function automatically
#' detects the model type (classification or regression) based on the training data outcome type.
#'
#' @details
#' For classification models:
#' \itemize{
#'   \item Returns a confusion matrix-based metrics including precision, recall, and F1-score
#'   \item Computes AUC-ROC for binary classification when probability estimates are available
#'   \item Handles both binary and multiclass classification scenarios (per-class metrics)
#' }
#'
#' For regression models:
#' \itemize{
#'   \item Provides standard metrics including RMSE and R-squared
#'   \item Includes mean absolute percentage error (MAPE) with protection against zero values
#'   \item Calculates root mean squared logarithmic error (RMSLE) for skewed targets
#' }
#'
#' The function ensures proper alignment of factor levels between predictions and true values
#' and includes appropriate warnings for edge cases.
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param model A trained model object returned by \code{train_model}
#' @param newdata New data to evaluate on (data.frame or matrix)
#' @param y_true True labels/values corresponding to \code{newdata}
#'
#' @return A list containing:
#' \itemize{
#'   \item For binary classification: Standard metrics + AUC
#'   \item For multiclass: List with `by_class`, `macro_avg`, `micro_avg`, `weighted_avg`, and `multiclass_auc`
#'   \item For regression: RMSE, R-squared, MAE, MSE, MAPE
#' }
#'
#' @importFrom caret confusionMatrix postResample
#' @importFrom pROC roc auc multiclass.roc
#' @importFrom stats weighted.mean
#'
#' @examples
#' # Classification Example
#' \dontrun{
#' set.seed(123)
#' library(caret)
#' data_class2 <- data_class |>
#'   dplyr::filter(NObeyesdad %in% c("Normal_Weight", "Overweight_Level_I", "Overweight_Level_II"))
#'
#' # Split data
#' train_index <- createDataPartition(data_class2$NObeyesdad, p = 0.7, list = FALSE)
#' train_data <- data_class2[train_index, ]
#' test_data <- data_class2[-train_index, ]
#'
#' # Train model
#' model <- train_model(
#'   x = train_data[, -which(names(train_data) == "NObeyesdad")],
#'   y = train_data$NObeyesdad,
#'   method = "rf",
#'   task = "classification"
#' )
#'
#' # Evaluate performance
#' eval_metrics <- evaluate_model(
#'   model = model,
#'   newdata = test_data[, -which(names(test_data) == "NObeyesdad")],
#'   y_true = test_data$NObeyesdad
#' )
#' print(eval_metrics)
#'
#' # Regression Example
#' set.seed(123)
#'
#' # Split regression data
#' train_index <- createDataPartition(data_reg$price, p = 0.7, list = FALSE)
#' train_reg <- data_reg[train_index, ]
#' test_reg <- data_reg[-train_index, ]
#'
#' # Train and evaluate
#' reg_model <- train_model(
#'   x = train_reg[, -which(names(train_reg) == "price")],
#'   y = train_reg$price,
#'   method = "rf",
#'   task = "regression"
#' )
#' reg_metrics <- evaluate_model(
#'   model = reg_model,
#'   newdata = test_reg[, -which(names(test_reg) == "price")],
#'   y_true = test_reg$price
#' )
#' print(reg_metrics)
#' }
#'
#' @export
#'
evaluate_model <- function(model, newdata, y_true) {
  if (!inherits(model, "train")) {
    stop("Model must be a caret-trained object")
  }

  # Get predictions
  y_pred <- predict_model(model, newdata, type = "raw")
  outcome <- model$trainingData$.outcome

  # Determine task type
  is_classification <- is.factor(outcome)
  is_regression <- is.numeric(outcome)

  if (is_classification) {
    # Ensure factor level matching
    y_true <- factor(y_true, levels = levels(outcome))
    cm <- caret::confusionMatrix(y_pred, y_true)

    # Initialize base metrics
    metrics <- list(
      overall = cm$overall[c("Accuracy", "Kappa")],
      classes = levels(y_true)
    )

    # Binary classification case
    if (nlevels(y_true) == 2) {
      metrics$binary_metrics <- cm$byClass[
        c("Sensitivity", "Specificity", "Precision", "Recall", "F1")
      ]

      if (model$control$classProbs) {
        probs <- predict_model(model, newdata, type = "prob")
        roc_obj <- pROC::roc(y_true, probs[, 2])
        metrics$auc <- as.numeric(pROC::auc(roc_obj))
      }

      # Multiclass case (>2 classes)
    } else {
      # Per-class metrics
      metrics$by_class <- as.data.frame(cm$byClass)[
        , c("Sensitivity", "Specificity", "Precision", "Recall", "F1")
      ]

      # Calculate averages
      metrics$macro_avg <- colMeans(metrics$by_class, na.rm = TRUE)
      metrics$micro_avg <- calc_micro_avg(cm)
      metrics$weighted_avg <- apply(
        metrics$by_class, 2,
        stats::weighted.mean,
        w = colSums(cm$table)
      )

      # Multiclass AUC if probabilities available
      if (model$control$classProbs) {
        probs <- predict_model(model, newdata, type = "prob")
        metrics$multiclass_auc <- pROC::multiclass.roc(y_true, probs)$auc
      }
    }

    return(metrics)

  } else if (is_regression) {
    y_pred <- as.numeric(y_pred)
    y_true <- as.numeric(y_true)

    # Handle potential zero values for MAPE
    mape <- if (any(y_true == 0)) {
      warning("Cannot compute MAPE with zero values in true response")
      NA
    } else {
      mean(abs((y_true - y_pred)/y_true)) * 100
    }

    return(list(
      RMSE = sqrt(mean((y_true - y_pred)^2)),
      Rsquared = cor(y_true, y_pred)^2,
      MAE = mean(abs(y_true - y_pred)),
      MSE = mean((y_true - y_pred)^2),
      MAPE = mape,
      RMSLE = sqrt(mean((log1p(y_true) - log1p(y_pred))^2))
    ))

  } else {
    stop("Unsupported model type. Must be classification or regression.")
  }
}

# Helper function to calculate micro-averaged metrics
#' @keywords internal
calc_micro_avg <- function(conf_matrix) {
  micro_tp <- sum(diag(conf_matrix$table))
  total <- sum(conf_matrix$table)
  micro_fp_fn <- total - micro_tp

  c(
    Accuracy = micro_tp / total,
    Sensitivity = micro_tp / (micro_tp + micro_fp_fn),
    Precision = micro_tp / (micro_tp + micro_fp_fn),
    F1 = micro_tp / (micro_tp + 0.5 * micro_fp_fn)
  )
}
