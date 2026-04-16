#' Automated Machine Learning Pipeline with Configurable Steps
#'
#' @description
#' This function provides a complete end-to-end machine learning pipeline that can handle both
#' classification and regression tasks. It integrates all steps from data exploration to model
#' explanation, with the flexibility to skip specific steps as needed.
#'
#' @details
#' The pipeline consists of 8 modular phases that can be independently enabled or disabled:
#' \enumerate{
#'   \item Data Exploration: Class distribution, feature correlations, and statistical summaries
#'   \item Data Preprocessing: Normalization, outlier handling, and imbalance correction
#'   \item Feature Selection: Automatic feature selection using specified method
#'   \item Data Splitting: Train-test split (always executed)
#'   \item Model Training: Training with cross-validation
#'   \item Model Evaluation: Performance metrics on test set
#'   \item Performance Visualization: Graphical representation of results
#'   \item Model Explanation: SHAP values for interpretability
#' }
#'
#' The function automatically handles task-specific configurations (classification vs regression)
#' including appropriate metric selection and preprocessing steps.
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param data Input dataframe containing both features and target variable
#' @param target_name Character string specifying the name of target column
#' @param task_type Either "classification" or "regression" (default: "classification")
#' @param execute_steps Named list controlling which pipeline steps to execute.
#'        All steps are TRUE by default. Example: `list(feature_select = FALSE)`
#' @param train_ratio Numeric value between 0 and 1 for train-test split (default: 0.7)
#' @param fs_method Feature selection method. For classification: "rf","lasso","boruta".
#'        For regression: "lasso","rf","elastic" (default: "rf" for classification, "lasso" for regression)
#' @param model_type Model type: "rf" (random forest), "xgb" (XGBoost), "logreg" (logistic regression),
#'        "svm" (support vector machine), "lm" (linear regression) (default: "xgb")
#' @param n_folds Number of cross-validation folds (default: 5)
#' @param explore_top_n Number of top features for correlation plot (default: 10)
#'
#' @importFrom caret createDataPartition
#' @importFrom utils sessionInfo modifyList
#'
#' @return An object of class `ml_pipeline_results` containing:
#' \itemize{
#'   \item exploration: Results from data exploration phase
#'   \item preprocessing: Processed data and transformations
#'   \item feature_selection: Selected features and importance scores
#'   \item model: Trained model object
#'   \item evaluation: Performance metrics on test set
#'   \item performance_plots: List of ggplot objects for visualization
#'   \item explanation: SHAP values and interpretation plots
#'   \item execution_summary: Metadata about the pipeline run
#' }
#'
#' @examples
#' \dontrun{
#' # Classification example (Iris dataset)
#' library(MLToolkitR)
#'
#' # Full pipeline execution
#' cla_results <- ML_full_pipeline(
#'   data = data_class,
#'   target_name = "NObeyesdad",
#'   task_type = "classification",
#'   model_type = "rf"
#' )
#'
#' # Regression example (data_reg) with some steps skipped
#' reg_results <- ML_full_pipeline(
#'   data = data_reg,
#'   target_name = "price",
#'   task_type = "regression",
#'   execute_steps = list(
#'     explore = FALSE,      # Skip exploration
#'     preprocess = FALSE,   # Skip exploration
#'     explain = FALSE       # Skip SHAP explanation
#'   ),
#'   fs_method = "boruta",   # Use elastic net for feature selection
#'   model_type = "rf"       # Use boruta
#' )
#' }
#'
#' @export
#'
ML_full_pipeline <- function(
    data,
    target_name,
    task_type = c("classification", "regression"),
    execute_steps = list(
      explore = TRUE,
      preprocess = TRUE,
      feature_select = TRUE,
      train_model = TRUE,
      evaluate = TRUE,
      visualize = TRUE,
      explain = TRUE
      ),
    train_ratio = 0.7,
    fs_method = NULL,
    model_type = "xgb",
    n_folds = 5,
    explore_top_n = 10) {

  default_steps <- list(
    explore = TRUE,
    preprocess = TRUE,
    feature_select = TRUE,
    train_model = TRUE,
    evaluate = TRUE,
    visualize = TRUE,
    explain = TRUE
  )

  if (!is.null(execute_steps)) {
    execute_steps <- utils::modifyList(default_steps, execute_steps)
  } else {
    execute_steps <- default_steps
  }

  # Validate inputs
  task_type <- match.arg(task_type)
  if (!is.list(execute_steps)) {
    stop("execute_steps must be a named list of logical values")
  }

  # Set default feature selection method if not specified
  if (is.null(fs_method)) {
    fs_method <- ifelse(task_type == "classification", "rf", "lasso")
  }

  # Initialize results list
  results <- list()
  results$parameters <- list(
    target_name = target_name,
    task_type = task_type,
    train_ratio = train_ratio,
    fs_method = fs_method,
    model_type = model_type,
    n_folds = n_folds
  )

  set.seed(123)

  # 1. Data Exploration
  if (isTRUE(execute_steps$explore)) {
    cat("\n=== Phase 1: Data Exploration ===\n")
    results$exploration <- list()

    tryCatch({
      # Class distribution plot (for classification only)
      if (task_type == "classification") {
        results$exploration$class_distribution_plot <-
          plot_class_distribution(data, class_col = target_name)
      }

      # Feature correlation plot
      numeric_data <- data[, sapply(data, is.numeric)]
      if (ncol(numeric_data) > 1) {
        results$exploration$correlation_plot <-
          plot_feature_correlation(numeric_data, top_n = explore_top_n)
      }

      # Statistical summary
      results$exploration$statistical_summary <-
        summarize_data_statistics(data)

    }, error = function(e) {
      warning("Data exploration failed: ", e$message)
    })
  } else {
    results$exploration <- "Skipped"
  }

  # Prepare clean data for next steps
  current_data <- if (isTRUE(execute_steps$explore) &&
                      !is.null(results$exploration$clean_data)) {
    results$exploration$clean_data
  } else {
    data
  }

  # 2. Data Preprocessing
  if (isTRUE(execute_steps$preprocess)) {
    cat("\n=== Phase 2: Data Preprocessing ===\n")
    results$preprocessing <- tryCatch({
      # Prepare parameters for preprocessing
      preprocess_params <- list(
        data = current_data[, setdiff(names(current_data), target_name)],
        center = TRUE,
        scale = TRUE,
        impute = TRUE,
        impute_method = "median",
        remove_collinear = TRUE,
        collinear_cutoff = 0.9,
        check_imbalance = (task_type == "classification"),
        target = if (task_type == "classification") current_data[[target_name]] else NULL,
        verbose = TRUE
      )

      # Call preprocess_data with proper parameters
      preprocessed <- do.call(preprocess_data, preprocess_params)

      # Return processed data in expected format
      list(
        features = preprocessed$data,
        target = if (task_type == "classification") {
          factor(current_data[[target_name]])
        } else {
          current_data[[target_name]]
        },
        log = preprocessed$log
      )
    }, error = function(e) {
      warning("Data preprocessing failed: ", e$message)
      NULL
    })
  } else {
    results$preprocessing <- "Skipped"
  }

  # Prepare processed data for next steps
  processed_data <- if (isTRUE(execute_steps$preprocess) &&
                        !is.null(results$preprocessing$features)) {
    list(
      features = results$preprocessing$features,
      target = results$preprocessing$target
    )
  } else {
    list(
      features = current_data[, setdiff(names(current_data), target_name)],
      target = current_data[[target_name]]
    )
  }

  # 3. Feature Selection
  if (isTRUE(execute_steps$feature_select)) {
    cat("\n=== Phase 3: Feature Selection ===\n")
    results$feature_selection <- tryCatch({
      feature_selection(
        x = processed_data$features,
        y = processed_data$target,
        method = fs_method,
        task = task_type,
        cv_folds = n_folds
      )
    }, error = function(e) {
      warning("Feature selection failed: ", e$message)
      NULL
    })
  } else {
    results$feature_selection <- "Skipped"
  }

  # Prepare selected features
  selected_features <- if (isTRUE(execute_steps$feature_select) &&
                           !is.null(results$feature_selection$selected_features)) {
    results$feature_selection$selected_features
  } else {
    colnames(processed_data$features)
  }

  # 4. Train-Test Split
  cat("\n=== Phase 4: Data Splitting ===\n")
  split_index <- createDataPartition(processed_data$target, p = train_ratio, list = FALSE)
  train_data <- processed_data$features[split_index, selected_features, drop = FALSE]
  test_data <- processed_data$features[-split_index, selected_features, drop = FALSE]
  train_target <- processed_data$target[split_index]
  test_target <- processed_data$target[-split_index]

  # 5. Model Training
  if (isTRUE(execute_steps$train_model)) {
    cat("\n=== Phase 5: Model Training ===\n")
    results$model <- tryCatch({
      train_model(
        x = train_data,
        y = train_target,
        model_type = model_type,
        task = task_type,
        cv_folds = n_folds,
        tune_length = 3
      )
    }, error = function(e) {
      warning("Model training failed: ", e$message)
      NULL
    })
  } else {
    results$model <- "Skipped"
  }

  # 6. Model Evaluation
  if (isTRUE(execute_steps$evaluate) && !is.null(results$model)) {
    cat("\n=== Phase 6: Model Evaluation ===\n")
    results$evaluation <- tryCatch({
      evaluate_model(
        model = results$model,
        newdata = test_data,
        y_true = test_target
      )
    }, error = function(e) {
      warning("Model evaluation failed: ", e$message)
      NULL
    })
  } else {
    results$evaluation <- "Skipped"
  }

  # 7. Performance Visualization
  if (isTRUE(execute_steps$visualize) && !is.null(results$evaluation)) {
    cat("\n=== Phase 7: Performance Visualization ===\n")
    results$performance_plots <- tryCatch({
      visualize_model(
        model = results$model,
        newdata = test_data,
        y_true = test_target,
        save_plots = FALSE  # Set to TRUE if you want to save plots to files
      )
    }, error = function(e) {
      warning("Performance visualization failed: ", e$message)
      NULL
    })
  } else {
    results$performance_plots <- "Skipped"
  }

  # 8. Model Interpretation
  if (isTRUE(execute_steps$explain) && !is.null(results$model)) {
    cat("\n=== Phase 8: Model Explanation ===\n")
    results$explanation <- tryCatch({
      explain_model(
        model = results$model,
        data = train_data,  # Using training data for explanation
        nsim = min(100, nrow(train_data)),  # Adjust sample size based on data
        top_features = 5,  # Show top 5 features
        save_plots = FALSE,  # Set to TRUE if you want to save plots
        seed = 42  # For reproducibility
      )
    }, error = function(e) {
      warning("Model explanation failed: ", e$message)
      NULL
    })
  } else {
    results$explanation <- "Skipped"
  }

  # Add execution information
  results$execution_summary <- list(
    steps_executed = execute_steps,
    timestamp = Sys.time(),
    session_info = sessionInfo()
  )

  class(results) <- "ml_pipeline_results"
  return(results)
}
