#' Make predictions from a trained model
#'
#' @description
#' Generates predictions from models trained by `train_model()`, supporting:
#' - Standard caret models (glmnet, random forest, etc.)
#' - LightGBM models
#' - CatBoost models
#' - Both classification and regression tasks
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param model A trained model object from `train_model()`
#' @param newdata New data to predict on (data.frame or matrix)
#' @param type Type of prediction:
#'   \itemize{
#'     \item "raw": Class labels (classification) or numeric predictions (regression)
#'     \item "prob": Class probabilities (classification only)
#'     \item "link": Linear predictor values (GLMs only)
#'   }
#'   Default = "raw".
#'
#' @return Predictions in the following formats:
#' \describe{
#'   \item{Classification ("raw")}{Factor vector of class labels}
#'   \item{Classification ("prob")}{Matrix of class probabilities (columns = classes)}
#'   \item{Regression ("raw")}{Numeric vector of predictions}
#'   \item{GLM models ("link")}{Numeric vector of linear predictor values}
#' }
#'
#' @importFrom stats predict
#'
#' @examples
#' \dontrun{
#'
#' library(caret)
#'
#' # Load dataset
#' data_class2 <- data_class |>
#'   dplyr::filter(NObeyesdad %in% c("Normal_Weight", "Overweight_Level_I", "Overweight_Level_II"))
#'
#' # 7/3 Split into training and test sets
#' set.seed(123)
#'
#' train_index <- createDataPartition(data_class2$NObeyesdad, p = 0.7, list = FALSE)
#' train_data <- data_class2[train_index, ]
#' test_data <- data_class2[-train_index, ]
#'
#' # Train Random Forest model
#' rf_model <- train_model(
#'   x = train_data[, -which(names(train_data) == "NObeyesdad")],
#'   y = train_data$NObeyesdad,
#'   method = "rf",
#'   task = "classification",
#'   tune = TRUE
#' )
#'
#' # Make predictions on test set
#' predictions <- predict_model(
#'   model = rf_model,
#'   newdata = test_data[, -which(names(test_data) == "NObeyesdad")])
#'
#' # Get class probabilities
#' prob_predictions <- predict_model(
#'   model = rf_model,
#'   newdata = test_data[, -which(names(test_data) == "NObeyesdad")],
#'   type = "prob")
#'
#' # Evaluate performance
#' confusionMatrix(predictions, factor(test_data$NObeyesdad))
#'
#' # View probability predictions for first 5 samples
#' head(prob_predictions, 5)
#'
#'
#' set.seed(123)
#' library(caret)
#'
#' # Split regression data (assuming 'data_reg' has 'price' as target)
#' train_index <- createDataPartition(data_reg$price, p = 0.7, list = FALSE)
#' train_reg <- data_reg[train_index, ]
#' test_reg <- data_reg[-train_index, ]
#'
#' # Train Random Forest regression model
#' rf_model <- train_model(
#'   x = train_reg[, -which(names(train_reg) == "price")],
#'   y = train_reg$price,
#'   method = "rf",
#'   task = "regression",
#'   tune = TRUE
#' )
#'
#' # Make predictions and evaluate
#' reg_predictions <- predict_model(rf_model, test_reg[, -which(names(test_reg) == "price")])
#' postResample(reg_predictions, test_reg$price)
#'
#' # View first 5 predictions
#' head(reg_predictions, 5)
#'
#' }
#'
#' @export
#'
predict_model <- function(model, newdata, type = c("raw", "prob", "link")) {

  type <- match.arg(type)

  # Check model type
  if (is.null(model$training_params)) {
    stop("Invalid model object: missing training metadata")
  }

  task <- model$training_params$task
  method <- model$training_params$method

  # LightGBM prediction
  if (inherits(model, "lgbm.caret")) {
    if (!is.matrix(newdata)) {newdata <- as.matrix(newdata)}

    # pred <- lightgbm:::predict.lgb.Booster(
    #   object = model$lgb_model,
    #   newdata = newdata
    # )

    pred <- predict(
      object = model$lgb_model,
      newdata = newdata
    )

    if (task == "classification") {
      if (type == "raw") {
        pred <- factor(
          max.col(matrix(pred, ncol = length(model$training_params$classes))) - 1,
          levels = seq_along(model$training_params$classes),
          labels = model$training_params$classes
        )
      } else if (type == "prob") {
        pred <- matrix(pred, ncol = length(model$training_params$classes))
        colnames(pred) <- model$training_params$classes
      }
    }
    return(pred)
  }

  # CatBoost prediction
  if (inherits(model, "catboost.Model")) {
    pool <- catboost::catboost.load_pool(newdata)
    if (task == "classification") {
      if (type == "prob") {
        pred <- catboost::catboost.predict(model, pool, prediction_type = "Probability")
        colnames(pred) <- levels(model$training_params$classes)
      } else {
        pred <- catboost::catboost.predict(model, pool, prediction_type = "Class")
        pred <- factor(pred, labels = levels(model$training_params$classes))
      }
    } else {
      pred <- catboost::catboost.predict(model, pool)
    }
    return(pred)
  }

  # Standard caret model prediction
  if (type == "prob" && task != "classification") {
    stop("Probability predictions are only available for classification models")
  }

  if (type == "link" && !method %in% c("glm", "glmnet")) {
    stop("Linear predictor values are only available for GLM models")
  }

  predict_args <- list(
    object = model,
    newdata = newdata,
    type = switch(type,
                  "raw" = "raw",
                  "prob" = "prob",
                  "link" = "link")
  )

  do.call(stats::predict, predict_args)
}
