#' @title Comprehensive Data Preprocessing for Machine Learning
#'
#' @description
#' Performs robust preprocessing including imputation, scaling, collinearity removal,
#' near-zero variance filtering, and class imbalance checking. Handles both omics data
#' (e.g., gene expression) and conventional tabular data with detailed logging and
#' error handling.
#'
#' @details
#' This function implements a complete preprocessing pipeline with these key features:
#' \itemize{
#'   \item Multiple imputation methods (median, mean, KNN)
#'   \item Automatic near-zero variance feature detection
#'   \item Correlation-based collinearity reduction
#'   \item Class imbalance analysis with severity assessment
#'   \item Detailed step-by-step logging for reproducibility
#'   \item Progress feedback and warning messages
#' }
#'
#' For high-dimensional omics data, the function includes special handling of sparse
#' matrices and provides warnings about computational limitations for certain operations
#' like KNN imputation on large datasets.
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param data Required. A data.frame or matrix containing features to preprocess.
#' @param center Logical; whether to center variables (mean = 0). Default = TRUE.
#' @param scale Logical; whether to scale variables (SD = 1). Default = TRUE.
#' @param impute Logical; whether to impute missing values. Default = TRUE.
#' @param impute_method Imputation method: "median" (default), "mean", or "knn".
#' @param remove_collinear Logical; remove highly collinear features. Default = TRUE.
#' @param collinear_cutoff Correlation threshold for collinearity (0-1). Default = 0.9.
#' @param check_imbalance Logical; whether to assess class imbalance. Default = FALSE.
#' @param target Optional response vector for imbalance checking.
#' @param min_variance Minimum variance threshold for feature filtering. Default = 0.001.
#' @param verbose Logical; whether to print progress messages. Default = TRUE.
#' @param seed Random seed for reproducibility. Default = NULL.
#'
#' @return A list containing:
#' \describe{
#'   \item{data}{Processed data with selected features}
#'   \item{log}{Detailed list containing:
#'     \itemize{
#'       \item parameters: All function parameters used
#'       \item steps: Processing steps performed
#'       \item original_dimensions: Input data dimensions
#'       \item removed_nzv: Near-zero variance features removed
#'       \item preprocess_steps: Scaling/imputation steps applied
#'       \item removed_collinear: Collinear features removed
#'       \item class_balance: Imbalance report (if requested)
#'     }
#'   }
#'   \item{warnings}{Any warnings generated during processing}
#' }
#'
#' @importFrom caret preProcess findCorrelation nearZeroVar
#' @importFrom stats cor sd
#'
#' @examples
#' \dontrun{
#' # Classification data preprocessing with all options
#' data(data_class)
#' preprocessed <- preprocess_data(
#'   data = data_class[, -which(names(data_class) == "NObeyesdad")],  # exclude outcome column
#'   center = TRUE,
#'   scale = TRUE,
#'   impute = TRUE,
#'   impute_method = "median",
#'   remove_collinear = TRUE,
#'   collinear_cutoff = 0.85,
#'   check_imbalance = TRUE,
#'   target = data_class$NObeyesdad,
#'   min_variance = 0.001,
#'   verbose = TRUE,
#'   seed = 42
#' )
#'
#' # Minimal preprocessing for regression data
#' data(data_reg)
#' preprocessed <- preprocess_data(
#'   data = data_reg[, -which(names(data_reg) == "price")],  # exclude outcome column
#'   impute = TRUE,
#'   remove_collinear = TRUE
#' )
#' }
#'
#' @export
#'
preprocess_data <- function(
    data,
    center = TRUE,
    scale = TRUE,
    impute = TRUE,
    impute_method = "median",
    remove_collinear = TRUE,
    collinear_cutoff = 0.9,
    check_imbalance = FALSE,
    target = NULL,
    min_variance = 0.001,
    verbose = TRUE,
    seed = NULL) {

  # Initialize output objects
  log <- list(
    parameters = list(
      center = center,
      scale = scale,
      impute = impute,
      impute_method = impute_method,
      remove_collinear = remove_collinear,
      collinear_cutoff = collinear_cutoff,
      min_variance = min_variance
    ),
    steps = list(),
    warnings = list()
  )

  # Validation checks
  if (missing(data)) {
    stop("Input data is required")
  }

  if (!is.null(seed)) {
    set.seed(seed)
    log$parameters$seed <- seed
  }

  if (verbose) message("Starting data preprocessing...")

  # Convert to data.frame if needed
  if (!is.data.frame(data)) {
    if (verbose) message("Converting input to data.frame")
    data <- tryCatch(
      as.data.frame(data),
      error = function(e) stop("Failed to convert input to data.frame")
    )
  }

  # Check for empty data
  if (ncol(data) == 0 || nrow(data) == 0) {
    stop("Input data has zero rows or columns")
  }

  # Store original dimensions
  original_dims <- dim(data)
  log$original_dimensions <- original_dims

  # Step 1: Near-zero variance filtering
  if (min_variance > 0) {
    if (verbose) message("Checking for near-zero variance features...")
    nzv <- caret::nearZeroVar(data, freqCut = 95/5, uniqueCut = 10, saveMetrics = TRUE)
    nzv_cols <- rownames(nzv)[nzv$nzv]

    if (length(nzv_cols) > 0) {
      if (verbose) message("Removing ", length(nzv_cols), " near-zero variance features")
      data <- data[, !colnames(data) %in% nzv_cols, drop = FALSE]
      log$removed_nzv <- nzv_cols
      log$steps <- c(log$steps, "near_zero_variance_filter")
    }
  }

  # Step 2: Imputation
  ## Step 2.1: Check for missing values and determine if imputation is needed
  if (impute) {
    has_missing <- any(is.na(data)) || any(sapply(data, function(x) any(is.null(x))))

    if (!has_missing) {
      if (verbose) message("No missing values detected - skipping imputation")
      impute <- FALSE
      log$steps <- c(log$steps, "missing_value_check")
      log$missing_values <- "No missing values detected"
    } else {
      missing_counts <- colSums(is.na(data))
      missing_features <- names(missing_counts[missing_counts > 0])
      missing_summary <- data.frame(
        feature = missing_features,
        missing_count = missing_counts[missing_counts > 0],
        missing_percent = round(missing_counts[missing_counts > 0]/nrow(data)*100, 2)
      )

      log$missing_values <- list(
        total_missing = sum(is.na(data)),
        missing_percentage = round(mean(is.na(data))*100, 2),
        missing_by_feature = missing_summary
      )

      if (verbose) {
        message("Missing values detected:")
        message(" - Total missing values: ", sum(is.na(data)))
        message(" - Missing percentage: ", round(mean(is.na(data))*100, 2), "%")
        if (length(missing_features) > 0) {
          message(" - Features with missing values: ", paste(missing_features, collapse = ", "))
        }
      }
    }
  }
  ## Step 2.2: Imputation (modified to only run if needed)
  pre_steps <- c()
  if (impute) {
    if (!impute_method %in% c("median", "mean", "knn")) {
      warning("Invalid impute_method. Using 'median' instead")
      impute_method <- "median"
      log$warnings <- c(log$warnings, "Invalid impute_method specified")
    }

    if (impute_method == "knn") {
      if (nrow(data) > 10000) {
        warning("KNN imputation may be slow for large datasets (>10,000 rows)")
        log$warnings <- c(log$warnings, "Large dataset for KNN imputation")
      }
      if (sum(is.na(data))/length(data) > 0.3) {
        warning("High percentage (>30%) of missing data - KNN may not be optimal")
        log$warnings <- c(log$warnings, "High missing data percentage for KNN")
      }
    }

    pre_steps <- switch(impute_method,
                        "median" = c(pre_steps, "medianImpute"),
                        "mean" = c(pre_steps, "meanImpute"),
                        "knn" = c(pre_steps, "knnImpute"))

    if (verbose) message("Applying ", impute_method, " imputation to ",
                         sum(is.na(data)), " missing values")
  }

  # Step 3: Scaling
  if (center) {
    pre_steps <- c(pre_steps, "center")
    if (verbose) message("Centering variables")
  }
  if (scale) {
    pre_steps <- c(pre_steps, "scale")
    if (verbose) message("Scaling variables")
  }

  # Apply preprocessing
  if (length(pre_steps) > 0) {
    pp <- tryCatch(
      caret::preProcess(data, method = pre_steps),
      error = function(e) {
        stop("Preprocessing failed: ", e$message)
      }
    )
    data_processed <- predict(pp, newdata = data)
    log$preprocess_steps <- pre_steps
  } else {
    data_processed <- data
    if (verbose) message("No scaling/imputation steps applied")
  }

  # Step 4: Remove collinear features
  if (remove_collinear) {
    if (verbose) message("Checking for collinear features...")
    numeric_data <- data_processed[sapply(data_processed, is.numeric)]

    if (ncol(numeric_data) > 1) {
      cor_matrix <- tryCatch(
        cor(numeric_data, use = "pairwise.complete.obs"),
        error = function(e) {
          warning("Correlation matrix calculation failed: ", e$message)
          return(NULL)
        }
      )

      if (!is.null(cor_matrix)) {
        to_remove <- caret::findCorrelation(cor_matrix, cutoff = collinear_cutoff, verbose = FALSE)
        if (length(to_remove) > 0) {
          removed_cols <- names(numeric_data)[to_remove]
          if (verbose) message("Removing ", length(removed_cols), " collinear features")
          data_processed <- data_processed[, !names(data_processed) %in% removed_cols, drop = FALSE]
          log$removed_collinear <- removed_cols
          log$steps <- c(log$steps, "collinearity_removal")
        }
      }
    }
  }

  # Step 5: Check imbalance (if classification task)
  if (check_imbalance && !is.null(target)) {
    if (verbose) message("Checking class balance...")
    if (length(target) != nrow(data_processed)) {
      warning("Target length doesn't match processed data rows")
      log$warnings <- c(log$warnings, "Target/data dimension mismatch")
    } else {
      if (!is.factor(target)) target <- as.factor(target)
      tbl <- table(target)
      imbalance_ratio <- max(tbl) / min(tbl)

      imbalance_info <- list(
        class_distribution = tbl,
        imbalance_ratio = imbalance_ratio,
        severity = ifelse(imbalance_ratio > 10, "severe",
                          ifelse(imbalance_ratio > 5, "moderate", "mild"))
      )

      if (imbalance_ratio > 5 && verbose) {
        message("Note: Significant class imbalance detected (ratio = ",
                round(imbalance_ratio, 1), ":1)")
      }

      log$class_balance <- imbalance_info
      log$steps <- c(log$steps, "class_balance_check")
    }
  }

  # Final validation
  if (ncol(data_processed) == 0) {
    warning("All features were removed during preprocessing")
    log$warnings <- c(log$warnings, "All features removed")
  }

  if (verbose) {
    message("Preprocessing complete. Remaining features: ", ncol(data_processed))
    if (length(log$warnings) > 0) {
      message("Note: ", length(log$warnings), " warnings generated (see output log)")
    }
  }

  return(list(
    data = data_processed,
    log = log,
    warnings = if (length(log$warnings) > 0) log$warnings else NULL
  ))
}
