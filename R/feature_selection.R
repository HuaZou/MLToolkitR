#' @title Advanced Feature Selection Toolkit
#'
#' @description
#' Unified interface for multiple feature selection algorithms:
#' - Regularization: Lasso, Elastic Net
#' - Wrapper Methods: RFE, Boruta
#' - Statistical: Monte Carlo FS
#' - Embedded: XGBoost Importance
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param x Feature matrix/data.frame
#' @param y Response vector
#' @param method Selection method:
#'   \itemize{
#'     \item "lasso" (L1 regularization)
#'     \item "elastic" (L1+L2 regularization)
#'     \item "boruta" (All-relevant feature selection)
#'     \item "rfe" (Recursive Feature Elimination)
#'     \item "mc" (Monte Carlo Feature Selection)
#'     \item "xgb" (XGBoost Importance)
#'   }
#' @param task "classification" or "regression"
#' @param n_features Target number of features (for RFE/MC)
#' @param cv_folds Cross-validation folds (default: 5)
#' @param boruta_max_runs Max runs for Boruta (default: 100)
#' @param mc_iterations MC iterations (default: 500)
#' @param random_state Random seed
#' @param verbose Show progress messages
#'
#' @importFrom glmnet cv.glmnet
#' @importFrom Boruta Boruta
#' @importFrom caret rfeControl rfFuncs
#' @importFrom xgboost xgboost
#' @import ggplot2
#' @importFrom grDevices recordPlot
#' @importFrom utils modifyList
#' @importFrom stats IQR aggregate coef density median na.omit quantile reorder setNames var
#'
#'
#' @return List containing:
#' \itemize{
#'   \item `selected_features`: Character vector of selected features
#'   \item `importance_scores`: Named numeric vector of feature importance
#'   \item `plot`: ggplot2 importance plot
#'   \item `time_elapsed`: Execution time in seconds
#' }
#'
#' @examples
#' \dontrun{
#' # Lasso selection for regression
#' fs_result <- feature_selection(
#'   x = mtcars[, -1],
#'   y = mtcars$mpg,
#'   method = "lasso",
#'   task = "regression"
#' )
#'
#' # Boruta for classification
#' fs_result <- feature_selection(
#'   x = iris[, -5],
#'   y = iris$Species,
#'   method = "boruta",
#'   task = "classification"
#' )}
#'
#' @export
#'
feature_selection <- function(
    x,
    y,
    method = c("lasso", "elastic", "boruta", "rfe", "mc", "xgb"),
    task = c("classification", "regression"),
    n_features = NULL,
    cv_folds = 5,
    boruta_max_runs = 100,
    mc_iterations = 500,
    random_state = 42,
    verbose = TRUE) {

  start_time <- Sys.time()

  method <- match.arg(method)
  task <- match.arg(task)
  if (task == "classification" && !is.factor(y)) {
    y <- as.factor(y)
  }

  # --- Enhanced Algorithm Execution ---
  result <- switch(method,
                   "lasso" = {
                     if (verbose) message("Running Lasso (L1 regularization)...")

                     family <- if (task == "regression") "gaussian" else
                       if (length(levels(y)) > 2) "multinomial" else "binomial"

                     cv_model <- glmnet::cv.glmnet(
                       x = as.matrix(x),
                       y = y,
                       alpha = 1,
                       nfolds = cv_folds,
                       family = family
                     )

                     coefs <- if (family == "multinomial") {
                       rowMeans(sapply(stats::coef(cv_model, s = "lambda.1se"), function(z) abs(z[-1, 1])))
                     } else {
                       abs(stats::coef(cv_model, s = "lambda.1se")[-1, 1])
                     }

                     selected <- names(coefs)[abs(coefs) > 0]

                     # Generate plots
                     imp_plot <- plot_importance(names(coefs), abs(coefs), method)
                     path_plot <- plot_lasso_path(cv_model)

                     list(
                       features = selected,
                       scores = stats::setNames(abs(coefs), names(coefs)),
                       model = cv_model,
                       plots = list(importance = imp_plot, path = path_plot)
                     )
                   },
                   "elastic" = {

                     family <- if (task == "regression") "gaussian" else
                       if (length(levels(y)) > 2) "multinomial" else "binomial"

                     cv_model <- glmnet::cv.glmnet(
                       x = as.matrix(x),
                       y = y,
                       alpha = 0.5,
                       nfolds = cv_folds,
                       family = family
                     )
                     coefs <- if (family == "multinomial") {
                       rowMeans(sapply(coef(cv_model, s = "lambda.1se"), function(z) abs(z[-1, 1])))
                     } else {
                       abs(coef(cv_model, s = "lambda.1se")[-1, 1])
                     }

                     selected <- names(coefs)[abs(coefs) > 0]

                     # Generate plots
                     imp_plot <- plot_importance(names(coefs), abs(coefs), method)
                     path_plot <- plot_lasso_path(cv_model) +
                       labs(title = "Elastic Net Regularization Path")

                     list(
                       features = selected,
                       scores = stats::setNames(abs(coefs), names(coefs)),
                       model = cv_model,
                       plot = list(importance = imp_plot, path = path_plot)  # Reuse lasso plot for elastic net
                     )
                   },
                   "boruta" = {
                     if (!requireNamespace("Boruta", quietly = TRUE)) {
                       stop("Boruta package required. Install with install.packages('Boruta')")
                     }
                     if (verbose) message("Running Boruta (all-relevant feature selection)...")
                     boruta_model <- Boruta::Boruta(x, y, maxRuns = boruta_max_runs, doTrace = ifelse(verbose, 1, 0))
                     dec <- boruta_model$finalDecision
                     selected <- names(dec)[dec == "Confirmed"]
                     att_stats <- Boruta::attStats(boruta_model)
                     scores <- stats::setNames(att_stats$meanImp, rownames(att_stats))

                     # Generate plots
                     imp_plot <- plot_importance(names(scores), scores, method)
                     boruta_plot <- plot(boruta_model, cex.axis = 0.7)

                     list(
                       features = selected,
                       scores = scores,
                       model = boruta_model,
                       plots = list(importance = imp_plot, decision = grDevices::recordPlot()) # Capture Boruta plot
                     )
                   },
                   "rfe" = {
                     if (verbose) message("Running Recursive Feature Elimination (RFE)...")
                     ctrl <- caret::rfeControl(
                       functions = if (task == "classification") caret::rfFuncs else caret::lmFuncs,
                       method = "cv",
                       number = cv_folds,
                       allowParallel = FALSE
                     )

                     n_features <- ncol(x)
                     if (is.null(n_features) || n_features < 1) {
                       stop("Invalid number of features. Check input data.")
                     }

                     rfe_model <- caret::rfe(
                       x = x,
                       y = y,
                       sizes = seq_len(n_features),
                       rfeControl = ctrl,
                       metric = ifelse(task == "classification", "Accuracy", "RMSE")
                     )

                     imp_data <- rfe_model$variables
                     avg_imp <- stats::aggregate(Overall ~ var, data = imp_data, mean)

                     imp_plot <- ggplot(avg_imp, aes(x = stats::reorder(var, Overall), y = Overall)) +
                       geom_col(fill = "#4E79A7", width = 0.7) +
                       coord_flip() +
                       labs(title = "RFE Feature Importance",
                            x = NULL, y = "Importance Score") +
                       theme_minimal() +
                       theme(plot.title = element_text(hjust = 0.5, face = "bold"),
                             axis.title = element_text(face = "bold"))

                     perf_plot <- ggplot(rfe_model, metric = ifelse(task == "classification", "Accuracy", "RMSE")) +
                       geom_line(color = "#E15759", linewidth = 1.2) +
                       geom_point(color = "#E15759", size = 3) +
                       labs(title = "Performance vs Number of Features",
                            y = ifelse(task == "classification", "Accuracy", "RMSE")) +
                       theme_minimal() +
                       theme(plot.title = element_text(hjust = 0.5, face = "bold"),
                             axis.title = element_text(face = "bold"))

                     list(
                       features = predictors(rfe_model),
                       scores = stats::setNames(avg_imp$Overall, avg_imp$var),
                       model = rfe_model,
                       plots = list(importance = imp_plot, performance = perf_plot)
                     )
                   },
                   "mc" = {
                     if (verbose) message("Running Monte Carlo Feature Selection...")
                     mc_result <- monte_carlo_fs(
                       x = x,
                       y = y,
                       n_iter = mc_iterations,
                       task = task
                     )

                     imp_plot <- ggplot(
                       data.frame(
                         Feature = names(mc_result$importance),
                         Importance = mc_result$importance
                       ),
                       aes(x = stats::reorder(Feature, Importance), y = Importance)
                     ) +
                       geom_bar(stat = "identity", fill = "#4E79A7", width = 0.7) +
                       coord_flip() +
                       labs(
                         title = "Monte Carlo Feature Importance",
                         x = "Feature",
                         y = "Importance Score"
                       ) +
                       theme_minimal() +
                       theme(plot.title = element_text(hjust = 0.5, face = "bold"),
                             axis.title = element_text(face = "bold"))

                     stability_plot <- ggplot(
                       data.frame(
                         Feature = names(mc_result$importance),
                         Importance = mc_result$importance
                       ),
                       aes(x = stats::reorder(Feature, Importance), y = Importance)
                     ) +
                       geom_boxplot(fill = "#76B7B2", alpha = 0.7) +
                       coord_flip() +
                       labs(title = "Monte Carlo Feature Importance Stability",
                            x = NULL, y = "Importance Score") +
                       theme_minimal() +
                       theme(plot.title = element_text(hjust = 0.5, face = "bold"),
                             axis.title = element_text(face = "bold"))

                     list(
                       features = mc_result$selected,
                       scores = mc_result$importance,
                       plots = list(importance = stability_plot)
                     )
                   },
                   "xgb" = {
                     if (verbose) message("Running XGBoost Feature Importance...")
                     xgb_result <- xgboost_fs(
                       x = x,
                       y = y,
                       task = task,
                       cv_folds = cv_folds
                     )

                     imp_plot <- ggplot(
                       data.frame(
                         Feature = names(xgb_result$importance),
                         Gain = xgb_result$importance
                       ),
                       aes(x = stats::reorder(Feature, Gain), y = Gain)
                     ) +
                       geom_col(fill = "#4E79A7", width = 0.7) +
                       coord_flip() +
                       labs(title = "XGBoost Feature Importance (Gain)",
                            x = NULL, y = "Gain") +
                       theme_minimal() +
                       theme(
                         plot.title = element_text(hjust = 0.5, face = "bold"),
                         axis.title = element_text(face = "bold"))

                     if ("shap_values" %in% names(xgb_result)) {
                       shap_plot <- ggplot(
                         xgb_result$shap_values,
                         aes(x = value, y = shap_value, color = shap_value)
                       ) +
                         geom_point(alpha = 0.5) +
                         facet_wrap(~feature, scales = "free") +
                         scale_color_gradient2(low = "#D55E00", high = "#0072B2", mid = "white") +
                         labs(title = "XGBoost SHAP Dependence Plots") +
                         theme_minimal()

                       list(
                         features = xgb_result$selected,
                         scores = xgb_result$importance,
                         plots = list(importance = imp_plot, shap = shap_plot),
                         model = xgb_result$model
                       )
                     } else {
                       list(
                         features = xgb_result$selected,
                         scores = xgb_result$importance,
                         plots = list(importance = imp_plot),
                         model = xgb_result$model
                       )
                     }
                   },
                   stop("Unknown method")
  )

  end_time <- Sys.time()
  elapsed <- end_time - start_time


  # --- Enhanced Output ---
  list(
    selected_features = result$features,
    importance_scores = sort(result$scores, decreasing = TRUE),
    plots = list(
      importance = imp_plot,
      algorithm_specific = result$plot  # Method-specific diagnostic plot
    ),
    time_elapsed = elapsed,
    method = method,
    model = if (!is.null(result$model)) result$model else NULL
  )
}

#' Monte Carlo Feature Selection
#' @keywords internal
monte_carlo_fs <- function(x, y, n_iter = 500, task = "regression") {

  if (task == "classification") {
    y <- as.factor(y)
    if (length(levels(y)) < 2) stop("Need at least 2 classes for classification.")
  }

  # Initialize importance scores
  imp_scores <- stats::setNames(rep(0, ncol(x)), colnames(x))

  # no parallel
  no_parallel <- caret::trainControl(allowParallel = FALSE)

  for (i in seq_len(n_iter)) {
    # Randomly sample 80% of data
    train_idx <- sample(nrow(x), size = floor(0.8 * nrow(x)))
    x_train <- x[train_idx, ]
    y_train <- y[train_idx]

    # Train model (logistic/multinom regression for classification, linear for regression)
    model <- tryCatch({
      if (task == "classification") {
        if (length(levels(y_train)) == 2) {
          caret::train(x_train, y_train,
                       method = "glm",
                       family = "binomial",
                       trControl = no_parallel)
        } else {
          caret::train(x_train, y_train,
                       method = "multinom",
                       trControl = no_parallel,
                       trace = FALSE)
        }
      } else {
        caret::train(x_train, y_train,
                     method = "lm",
                     trControl = no_parallel)
      }
    }, error = function(e) NULL)

    # Update importance scores
    if (!is.null(model)) {
      imp <- caret::varImp(model)$importance
      imp_scores <- imp_scores +
        if (task == "classification" && length(levels(y)) > 2) {
          rowMeans(imp)
        } else {
          imp$Overall
        }
    }

  }

  # Normalize importance
  imp_scores <- imp_scores / n_iter
  threshold <- quantile(imp_scores, 0.75)  # Top 25% as selected

  list(
    selected = names(imp_scores)[imp_scores >= threshold],
    importance = imp_scores
  )
}

#' XGBoost Feature Importance
#' @keywords internal
xgboost_fs <- function(
    x, y,
    task = c("regression", "classification"),
    n_iter = 100,
    nrounds = 50,
    cv_folds = 5,
    verbose = FALSE) {

  task <- match.arg(task)

  if (task == "classification") {
    y <- as.factor(y)
    num_class <- length(levels(y))
    y_label <- as.integer(y) - 1

    objective <- ifelse(num_class == 2, "binary:logistic", "multi:softprob")
    eval_metric <- ifelse(num_class == 2, "logloss", "mlogloss")
  } else {
    objective <- "reg:squarederror"
    eval_metric <- "rmse"
    num_class <- NULL
  }

  importance_scores <- stats::setNames(rep(0, ncol(x)), colnames(x))

  for (i in seq_len(n_iter)) {
    if (task == "classification") {
      train_idx <- caret::createDataPartition(y, p = 0.8, list = FALSE)
    } else {
      train_idx <- sample(nrow(x), size = floor(0.8 * nrow(x)))
    }

    x_train <- x[train_idx, , drop = FALSE]
    y_train <- if (task == "classification") y_label[train_idx] else y[train_idx]

    dtrain <- xgboost::xgb.DMatrix(
      data = as.matrix(x_train),
      label = y_train
    )

    cv_params <- list(
      objective = objective,
      eval_metric = eval_metric,
      num_class = num_class,
      verbose = ifelse(verbose, 1, 0),
      early_stopping_rounds = 10,
      nthread = parallel::detectCores() - 2
    )

    cv_model <- xgboost::xgb.cv(
      params = cv_params,
      data = dtrain,
      nfold = cv_folds,
      nrounds = nrounds,
      showsd = FALSE
    )

    best_nrounds <- if (!is.null(cv_model$best_iteration)) {
      cv_model$best_iteration
    } else {
      message("No early stopping triggered. Using all ", nrounds, " rounds.")
      nrounds
    }

    params <- cv_params[!names(cv_params) %in% c("nfold", "early_stopping_rounds")]

    final_model <- xgboost::xgb.train(
      params = params,
      data = dtrain,
      nrounds = best_nrounds
    )

    imp <- xgboost::xgb.importance(
      feature_names = colnames(x),
      model = final_model
    )

    if (nrow(imp) > 0) {
      imp_df <- merge(data.frame(Feature = colnames(x)), imp, by = "Feature", all.x = TRUE)
      imp_df$Gain[is.na(imp_df$Gain)] <- 0
      importance_scores <- importance_scores + imp_df$Gain
    }
  }

  importance_scores <- importance_scores / n_iter

  threshold <- quantile(importance_scores, 0.75, na.rm = TRUE)
  selected <- names(importance_scores)[importance_scores >= threshold & !is.na(importance_scores)]

  list(
    selected = selected,
    importance = importance_scores,
    cv_folds = cv_folds
  )
}


#' Generate Lasso Path Plot
#' @keywords internal
plot_lasso_path <- function(cv_model) {

  is_multinomial <- is.list(cv_model$glmnet.fit$beta)

  if (is_multinomial) {
    beta_list <- cv_model$glmnet.fit$beta
    plot_data <- do.call(rbind, lapply(names(beta_list), function(cls) {
      beta <- as.matrix(beta_list[[cls]])
      df <- reshape2::melt(beta)
      colnames(df) <- c("Feature", "Step", "Coefficient")
      df$Class <- cls
      df
    }))
    plot_data$Lambda <- rep(log(cv_model$lambda), each = nrow(beta_list[[1]]))
  } else {
    plot_data <- reshape2::melt(as.matrix(cv_model$glmnet.fit$beta))
    colnames(plot_data) <- c("Feature", "Step", "Coefficient")
    plot_data$Lambda <- rep(log(cv_model$lambda), each = nrow(cv_model$glmnet.fit$beta))
    plot_data$Class <- "All"
  }

  lambda_min <- log(cv_model$lambda.min)
  lambda_1se <- log(cv_model$lambda.1se)

  ggplot(plot_data, aes(x = Lambda, y = Coefficient, color = Feature, linetype = Class)) +
    geom_line(linewidth = 0.8) +
    geom_vline(xintercept = lambda_1se, linetype = "dashed", color = "red") +
    annotate("text", x = lambda_1se, y = max(plot_data$Coefficient),
             label = "Lambda.1SE", hjust = -0.1, color = "red") +
    labs(
      title = "Lasso Regularization Path",
      x = "log(Lambda)",
      y = "Coefficient Value",
      linetype = "Class"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold"),
      plot.subtitle = element_text(hjust = 0.5),
      axis.title = element_text(face = "bold"),
      legend.position = "right")
}

#' Plot Feature Importance (Internal)
#' @keywords internal
plot_importance <- function(features, importance, method) {
  df <- data.frame(
    Feature = factor(features, levels = features[order(importance)]),
    Importance = importance
  )

  ggplot(df, aes(x = Feature, y = Importance)) +
    geom_col(fill = "#4E79A7", width = 0.7) +
    coord_flip() +
    labs(
      title = paste("Feature Importance by", toupper(method)),
      x = NULL,
      y = "Importance Score"
    ) +
    theme_minimal() +
    theme(
      panel.grid.major.y = element_blank(),
      plot.title = element_text(face = "bold", hjust = 0.5),
      axis.title = element_text(face = "bold")
    )
}
