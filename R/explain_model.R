#' @title Comprehensive Model Interpretation Toolkit
#'
#' @description
#' Performs exhaustive model interpretability analysis including:
#' \itemize{
#'   \item SHAP values (global/local importance)
#'   \item DALEX-based explanations (permutation importance, PDP, ALE)
#'   \item LIME for local explanations
#'   \item Counterfactual explanations
#'   \item Surrogate decision trees
#'   \item Interaction detection
#'   \item Rule-based explanations
#' }
#'
#' @details
#' Key features:
#' \itemize{
#'   \item \strong{Global Explanations}:
#'   \itemize{
#'     \item Feature importance (SHAP/Permutation)
#'     \item Partial Dependence Plots (PDP)
#'     \item Accumulated Local Effects (ALE)
#'     \item Surrogate decision trees
#'   }
#'   \item \strong{Local Explanations}:
#'   \itemize{
#'     \item SHAP force plots
#'     \item LIME explanations
#'     \item Counterfactual examples
#'     \item Individual conditional expectations (ICE)
#'   }
#'   \item \strong{Advanced Diagnostics}:
#'   \itemize{
#'     \item Feature interactions
#'     \item Rule extraction (via ruleFit)
#'     \item Model fairness metrics
#'   }
#' }
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param model A trained model object (caret, tidymodels, or raw model)
#' @param data Dataframe of features (no outcome needed)
#' @param y Optional outcome vector (required for non-caret models)
#' @param task "classification" or "regression"
#' @param nsim Number of simulations for SHAP/LIME (default: 100)
#' @param top_features Number of top features to analyze (default: 2)
#' @param explainer_type Type of explainers to run (default: all):
#' \itemize{
#'   \item "shap" - SHAP values
#'   \item "dalex" - DALEX explainers
#'   \item "lime" - LIME explanations
#'   \item "counterfactuals" - What-if analysis
#'   \item "rules" - Rule-based explanations
#' }
#' @param save_plots Logical to save plots (default: FALSE)
#' @param save_dir Directory for saved plots (default: "model_explanations")
#' @param seed Random seed (default: 123)
#' @param parallel Logical for parallel processing (default: TRUE)
#' @param n_cores Number of cores for parallel (default: detectCores()-1)
#' @param color_palette Custom color settings (see examples)
#'
#' @return A list containing:
#' \itemize{
#'   \item Global explanations (SHAP, feature importance, PDP/ALE)
#'   \item Local explanations (LIME, counterfactuals)
#'   \item Diagnostic plots
#'   \item Metadata about the analysis
#' }
#'
#' @importFrom iml Predictor Shapley
#' @importFrom DALEX model_parts model_profile predict_parts
#' @importFrom lime lime
#' @importFrom ggplot2 ggplot aes geom_col coord_flip labs theme_minimal
#' @importFrom utils modifyList
#' @importFrom parallel detectCores makeCluster stopCluster
#' @importFrom doParallel registerDoParallel
#' @importFrom foreach foreach %dopar%
#'
#' @examples
#' \dontrun{
#' library(caret)
#' library(randomForest)
#'
#' data(iris)
#' # For caret models
#' model <- train(Species ~ ., data = iris, method = "rf")
#' expl <- explain_model(model, iris[, -5], task = "classification")
#'
#' # For non-caret models
#' rf <- randomForest(Species ~ ., data = iris)
#' expl <- explain_model(rf, iris[, -5], y = iris$Species, task = "classification")
#' }
#'
#' @export
#'
explain_model <- function(
    model,
    data,
    y = NULL,
    task = c("classification", "regression"),
    nsim = 100,
    top_features = 2,
    explainer_type = c("shap", "dalex", "lime", "counterfactuals", "rules"),
    save_plots = FALSE,
    save_dir = "model_explanations",
    seed = 123,
    parallel = TRUE,
    n_cores = max(parallel::detectCores() - 1, 1),
    color_palette = list()) {

  # ================== Initial Setup ================== #
  task <- match.arg(task)
  explainer_type <- match.arg(explainer_type, several.ok = TRUE)
  set.seed(seed)

  # Default color palette
  default_colors <- list(
    shap_imp = "#4E79A7",
    shap_high = "#D55E00",
    shap_low = "#0072B2",
    dalex_imp = "#F28E2B",
    pdp_line = "#E15759",
    ale_line = "#76B7B2",
    lime_pos = "#59A14F",
    lime_neg = "#E15759",
    cf_positive = "#4E79A7",
    cf_negative = "#F28E2B"
  )
  colors <- utils::modifyList(default_colors, color_palette)

  # Create output directory if needed
  if (save_plots && !dir.exists(save_dir)) {
    dir.create(save_dir, recursive = TRUE)
  }

  # ================== Model Wrapper ================== #
  # Handle different model types (caret, tidymodels, raw models)
  model_info <- setup_model_wrapper(model, data, y, task)
  X <- model_info$X
  y <- model_info$y
  predict_fun <- model_info$predict_fun
  model_class <- model_info$model_class

  # ================== SHAP Analysis ================== #
  results <- list()
  if ("shap" %in% explainer_type) {
    message("Running SHAP analysis...")
    results$shap <- tryCatch({
      shap_analysis(
        model = model,
        X = X,
        y = y,
        predict_fun = predict_fun,
        nsim = nsim,
        top_features = top_features,
        colors = colors,
        parallel = parallel,
        n_cores = n_cores
      )
    }, error = function(e) {
      warning("SHAP analysis failed: ", e$message)
      list(error = e$message)
    })
  }

  # ================== DALEX Analysis ================== #
  if ("dalex" %in% explainer_type) {
    message("Running DALEX analysis...")
    results$dalex <- tryCatch({
      dalex_analysis(
        model = model,
        X = X,
        y = y,
        predict_fun = predict_fun,
        task = task,
        top_features = top_features,
        colors = colors
      )
    }, error = function(e) {
      warning("DALEX analysis failed: ", e$message)
      list(error = e$message)
    })
  }

  # ================== LIME Analysis ================== #
  if ("lime" %in% explainer_type) {
    message("Running LIME analysis...")
    results$lime <- tryCatch({
      lime_analysis(
        model = model,
        X = X,
        predict_fun = predict_fun,
        task = task,
        nsim = nsim,
        top_features = top_features,
        colors = colors
      )
    }, error = function(e) {
      warning("LIME analysis failed: ", e$message)
      list(error = e$message)
    })
  }

  # ================== Counterfactuals ================== #
  if ("counterfactuals" %in% explainer_type && task == "classification") {
    message("Generating counterfactual explanations...")
    results$counterfactuals <- tryCatch({
      counterfactual_analysis(
        model = model,
        X = X,
        y = y,
        predict_fun = predict_fun,
        task = task,
        colors = colors
      )
    }, error = function(e) {
      warning("Counterfactual analysis failed: ", e$message)
      list(error = e$message)
    })
  }

  # ================== Rule Extraction ================== #
  if ("rules" %in% explainer_type) {
    message("Extracting interpretable rules...")
    results$rules <- tryCatch({
      rule_extraction(
        model = model,
        X = X,
        y = y,
        task = task
      )
    }, error = function(e) {
      warning("Rule extraction failed: ", e$message)
      list(error = e$message)
    })
  }

  # ================== Save Outputs ================== #
  if (save_plots) {
    message("Saving plots to ", save_dir)
    save_interpretation_plots(results, save_dir)
  }

  # ================== Return Results ================== #
  structure(
    list(
      explanations = results,
      metadata = list(
        model_class = model_class,
        task = task,
        top_features = if(!is.null(results$shap$top_features)) {
          results$shap$top_features
        } else if (!is.null(results$dalex$top_features)) {
          results$dalex$top_features
        } else {
          NULL
        },
        timestamp = Sys.time(),
        call = match.call()
      )
    ),
    class = "model_explanation"
  )
}

# ================== Core Analysis Functions ================== #

#' SHAP Analysis
#'
#' @description
#' Computes SHAP (SHapley Additive exPlanations) values using the `iml` package for global
#' and local interpretability. Outputs include global feature importance, value distributions,
#' and dependence plots.
#'
#' @param model A trained model object.
#' @param X Feature matrix or data frame used to compute SHAP values.
#' @param y Target outcome vector.
#' @param predict_fun A custom prediction function returning numeric predictions or probabilities.
#' @param nsim Number of Monte Carlo simulations per instance (default: user-specified).
#' @param top_features Number of top features to include in plots.
#' @param colors Named list of color values used in visualizations.
#' @param parallel Logical indicating whether to use parallel processing (default: TRUE).
#' @param n_cores Number of CPU cores to use if parallel is TRUE.
#'
#' @return A list containing:
#' \itemize{
#'   \item \code{values} - SHAP value data frame with phi, feature, and sample ID.
#'   \item \code{summary_plot} - Global importance bar plot.
#'   \item \code{beeswarm_plot} - Distribution plot of SHAP values per feature.
#'   \item \code{dependence_plots} - A list of feature-wise dependence plots.
#'   \item \code{top_features} - Character vector of top N features by mean absolute SHAP value.
#' }
#'
#' @importFrom iml Predictor
#' @importFrom ggplot2 ggplot aes geom_col coord_flip labs theme_minimal geom_point geom_smooth
#'
#' @keywords internal
#'
shap_analysis <- function(model, X, y, predict_fun, nsim, top_features,
                          colors, parallel, n_cores) {

  predictor <- iml::Predictor$new(
    model = model,
    data = X,
    y = y,
    predict.fun = predict_fun
  )

  # Compute SHAP values
  shap_values <- compute_shap(
    predictor = predictor,
    X = X,
    nsim = nsim,
    parallel = parallel,
    n_cores = n_cores
  )

  # Global importance
  shap_imp <- aggregate(abs(phi) ~ feature, data = shap_values, FUN = mean)
  top_features <- head(shap_imp[order(-shap_imp$`abs(phi)`), "feature"], top_features)

  # Summary plot
  summary_plot <- ggplot(shap_imp, aes(x = reorder(feature, `abs(phi)`), y = `abs(phi)`)) +
    geom_col(fill = colors$shap_imp, alpha = 0.8) +
    coord_flip() +
    labs(title = "SHAP Feature Importance",
         x = NULL, y = "Mean(|SHAP value|)") +
    theme_minimal()

  # Beeswarm plot
  beeswarm_plot <- ggplot(shap_values, aes(x = reorder(feature, abs(phi)), y = phi, color = phi)) +
    ggbeeswarm::geom_quasirandom(width = 0.2, alpha = 0.6, size = 1.5) +
    scale_color_gradient2(low = colors$shap_low, mid = "white", high = colors$shap_high) +
    coord_flip() +
    labs(title = "SHAP Value Distribution", x = NULL, y = "SHAP Value") +
    theme_minimal()

  # Dependence plots
  dependence_plots <- lapply(top_features, function(feat) {
    plot_data <- merge(
      shap_values[shap_values$feature == feat, c("phi", "sample_id")],
      X[, feat, drop = FALSE],
      by.x = "sample_id", by.y = "row.names"
    )

    ggplot(plot_data, aes(x = .data[[feat]], y = phi, color = phi)) +
      geom_point(alpha = 0.6) +
      geom_smooth(method = "gam", color = "orange", se = FALSE) + # loess
      scale_color_gradient2(low = colors$shap_low, mid = "white", high = colors$shap_high) +
      labs(title = paste("SHAP Dependence:", feat),
           x = feat, y = "SHAP Value") +
      theme_minimal()
  })
  names(dependence_plots) <- paste0("dependence_", top_features)

  list(
    values = shap_values,
    summary_plot = summary_plot,
    beeswarm_plot = beeswarm_plot,
    dependence_plots = dependence_plots,
    top_features = top_features
  )
}

#' DALEX Analysis
#'
#' @description
#' Provides model explanation using the DALEX framework, including permutation-based feature
#' importance, Partial Dependence Plots (PDP), Accumulated Local Effects (ALE), and 2D interaction plots.
#'
#' @param model A trained model object.
#' @param X Input feature matrix or data frame.
#' @param y Outcome vector.
#' @param predict_fun A function that produces predictions (numeric or probability).
#' @param task Modeling task, either "classification" or "regression".
#' @param top_features Number of top features to analyze.
#' @param colors Named list of colors used for visualizations.
#'
#' @return A list containing:
#' \itemize{
#'   \item \code{explainer} - DALEX explainer object.
#'   \item \code{importance} - Raw importance data frame.
#'   \item \code{importance_plot} - Permutation feature importance plot.
#'   \item \code{pdp_plots} - List of PDP plots for top features.
#'   \item \code{ale_plots} - List of ALE plots for top features.
#'   \item \code{interaction_plot} - 2D interaction PDP plot (if applicable).
#'   \item \code{top_features} - Character vector of most important features.
#' }
#'
#' @importFrom DALEX model_parts model_profile
#' @importFrom ggplot2 ggplot aes geom_line labs theme_minimal
#'
#' @keywords internal
#'
dalex_analysis <- function(model, X, y, predict_fun, task, top_features, colors) {

  explainer <- DALEX::explain(
    model = model,
    data = X,
    y = y,
    predict_function = predict_fun,
    label = class(model)[1],
    verbose = FALSE
  )

  # Feature importance
  vi <- DALEX::model_parts(explainer, B = 10)  # 10 permutations for speed
  # Remove baseline and full_model rows
  vi_clean <- vi[!vi$variable %in% c("_baseline_", "_full_model_"), ]
  vi_unique <- vi_clean[order(-vi_clean$dropout_loss), ]
  top_features <- unique(vi_unique$variable)[1:top_features]

  imp_plot <- plot(vi) +
    scale_fill_manual(values = colors$dalex_imp) +
    labs(title = "Permutation Feature Importance") +
    theme_minimal()

  # Partial dependence
  pdp_plots <- lapply(top_features, function(feat) {
    pd <- DALEX::model_profile(explainer, variables = feat, type = "partial")
    p <- plot(pd) +
      labs(title = paste("Partial Dependence:", feat)) +
      theme_minimal()
    return(p)
  })
  names(pdp_plots) <- paste0("pdp_", top_features)

  # ALE plots
  ale_plots <- lapply(top_features, function(feat) {
    ale <- DALEX::model_profile(explainer, variables = feat, type = "accumulated")
    p <- plot(ale) +
      labs(title = paste("Accumulated Local Effects:", feat)) +
      theme_minimal()
    return(p)
  })
  names(ale_plots) <- paste0("ale_", top_features)

  # Interactions
  if (length(top_features) >= 2) {
    interact <- DALEX::model_profile(
      explainer,
      variables = top_features[1:2],
      type = "partial"
    )
    interact_plot <- plot(interact) +
      labs(title = "Feature Interaction") +
      theme_minimal()
  } else {
    interact_plot <- NULL
  }

  list(
    explainer = explainer,
    importance = vi,
    importance_plot = imp_plot,
    pdp_plots = pdp_plots,
    ale_plots = ale_plots,
    interaction_plot = interact_plot,
    top_features = top_features
  )
}

#' LIME Analysis for Local Interpretability
#'
#' @description
#' Applies Local Interpretable Model-Agnostic Explanations (LIME) to explain individual predictions
#' by approximating the model locally with an interpretable surrogate (usually linear) model.
#'
#' @param model A trained model object (e.g., caret, randomForest, etc.)
#' @param X A data frame or matrix of input features used to generate explanations.
#' @param predict_fun A custom prediction function that returns class probabilities or numeric values.
#' @param task Type of modeling task: "classification" or "regression".
#' @param nsim Number of permutations to generate perturbed samples (default: user-defined).
#' @param top_features Number of top features to include in each explanation.
#' @param colors A named list of colors used in the LIME explanation plots (e.g., `lime_pos`, `lime_neg`).
#'
#' @return A list containing:
#' \itemize{
#'   \item \strong{explainer} - The fitted `lime` explainer object.
#'   \item \strong{explanations} - A data frame of explanation results for each instance.
#'   \item \strong{plot} - A `ggplot2` visualization showing feature contributions for selected instances.
#' }
#'
#' @details
#' LIME works by generating synthetic data points in the vicinity of a given observation
#' and fitting a simple, interpretable model to approximate the complex model's behavior locally.
#' This function samples 5 random instances to explain and plots the top `n` features contributing to predictions.
#'
#' @importFrom lime lime plot_explanations
#' @importFrom ggplot2 scale_fill_gradient2 labs theme_minimal element_text
#'
#' @examples
#' \dontrun{
#' library(lime)
#' model <- train(Species ~ ., data = iris, method = "rf")
#' lime_result <- lime_analysis(model, iris[, -5], predict_fun, "classification", 100, 5, colors)
#' print(lime_result$plot)
#' }
#'
#' @keywords internal
lime_analysis <- function(model, X, predict_fun, task, nsim, top_features, colors) {

  # Sample instances to explain
  cases_to_explain <- X[sample(nrow(X), min(5, nrow(X))), ]

  # Run LIME
  explainer <- lime::lime(
    x = X,
    model = model,
    predict_function = predict_fun
  )

  explanations <- lime::explain(
    cases_to_explain,
    explainer = explainer,
    n_features = top_features,
    n_permutations = nsim,
    dist_fun = "gower",
    n_labels = 1
  )

  # Plot explanations
  lime_plot <- lime::plot_explanations(explanations) +
    scale_fill_gradient2(
      low = colors$lime_neg,   # Negative contributions
      mid = "white",
      high = colors$lime_pos,  # Positive contributions
      midpoint = 0
    ) +
    labs(title = "LIME Explanations") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = .5, face = "bold"),
      axis.title = element_text(face = "bold"))

  list(
    explainer = explainer,
    explanations = explanations,
    plot = lime_plot
  )
}

#' Counterfactual Analysis for Classification Models
#'
#' @description
#' Automatically searches for and visualizes counterfactual instances for a given classification model
#' using the `WhatIf` package. A counterfactual is a nearby data point that would result in a different prediction.
#'
#' @param model A fitted model object (e.g., `randomForest`, `caret::train`, etc.).
#' @param X A data frame or matrix of input features (predictors).
#' @param y A vector of true labels (used for classification validation if needed).
#' @param predict_fun A custom prediction function returning class probabilities or numeric predictions.
#' @param task Type of task; must be `"classification"` for counterfactual generation.
#' @param colors A named list of color values for plotting (e.g., `cf_positive`, `cf_negative`).
#' @param max_attempts Maximum number of candidate samples to try when searching for counterfactuals (default: 30).
#'
#' @return A list containing:
#' \itemize{
#'   \item \strong{original_case} - The original instance selected for counterfactual search.
#'   \item \strong{counterfactuals} - A data frame of found counterfactuals with predicted classes and distances.
#'   \item \strong{plot} - A `ggplot2` scatter plot comparing original and counterfactuals in 2D space (if possible).
#'   \item \strong{metadata} - Raw output from `WhatIf::whatif()` function.
#'   \item \strong{error} - Optional message if no counterfactuals found.
#' }
#'
#' @details
#' This function samples random cases from `X`, then uses the `WhatIf` package to identify
#' nearby data points that cross the decision boundary of the model (i.e., would be classified differently).
#' If successful, it returns the counterfactual examples and an optional 2D plot (first two features).
#'
#' @importFrom ggplot2 ggplot aes_string geom_point scale_color_manual labs theme_minimal
#'
#' @keywords internal
#'
counterfactual_analysis <- function(
    model,
    X,
    y,
    predict_fun,
    task,
    colors,
    max_attempts = 30
) {
  if (task != "classification") {
    return(list(error = "Counterfactuals only supported for classification"))
  }

  # ---- Automatic counterfactual search loop ----
  for (i in seq_len(max_attempts)) {
    case_idx <- sample(seq_len(nrow(X)), 1)
    original_case <- X[case_idx, , drop = FALSE]

    cf <- tryCatch({
      WhatIf::whatif(
        formula = NULL,
        data = X,
        cfact = original_case,
        mc.cores = 1
      )
    }, error = function(e) NULL)

    if (!is.null(cf) && length(cf$counterfactual.idx) > 0) {
      if (nrow(X[cf$counterfactual.idx, , drop = FALSE]) == 0) next

      counterfactuals <- X[cf$counterfactual.idx, , drop = FALSE]
      counterfactuals$predicted_class <- apply(
        predict_fun(model, counterfactuals), 1,
        function(x) names(which.max(x))
      )
      counterfactuals$distance <- cf$distance[cf$counterfactual.idx]

      # ---- Basic 2D visualization if at least 2 features ----
      if (ncol(X) >= 2) {
        plot_data <- rbind(
          cbind(original_case, type = "Original"),
          cbind(counterfactuals[, colnames(X), drop = FALSE], type = "Counterfactual")
        )
        plot_data$type <- factor(plot_data$type, levels = c("Original", "Counterfactual"))

        cf_plot <- ggplot(plot_data, aes_string(
          x = colnames(X)[1], y = colnames(X)[2], color = "type")) +
          geom_point(size = 3) +
          scale_color_manual(values = c("Original" = colors$cf_positive,
                                        "Counterfactual" = colors$cf_negative)) +
          labs(title = "Counterfactual Examples") +
          theme_minimal()
      } else {
        cf_plot <- NULL
      }

      return(list(
        original_case = original_case,
        counterfactuals = counterfactuals,
        plot = cf_plot,
        metadata = cf
      ))
    }
  }

  warning("No counterfactuals found after ", max_attempts, " attempts.")
  return(list(error = "No valid counterfactuals found."))
}

#' Rule Extraction and Visualization from Random Forest Models
#'
#' @description
#' Extracts human-interpretable decision rules from a trained `randomForest` model
#' (or a `caret::train` object wrapping one), evaluates their importance,
#' and generates a visual summary of the most frequent rules.
#'
#' @param model A fitted model. Must be either a `randomForest` object or a `caret::train` object with a `randomForest` as the final model.
#' @param X A data frame or matrix of predictor variables.
#' @param y A factor vector of outcome labels for classification tasks.
#' @param task Task type. Currently only `"classification"` is supported.
#' @param top_n Number of most frequent rules to visualize (default: 10).
#'
#' @return A named list containing:
#' \itemize{
#'   \item \strong{rules} - A simplified set of extracted rules.
#'   \item \strong{importance} - A data frame of rule metrics including frequency and error.
#'   \item \strong{plot} - A `ggplot2` bar plot showing the top frequent rules.
#' }
#'
#' @details
#' The function uses the `inTrees` package to extract rules from a fitted random forest.
#' It automatically replaces abstract variable expressions (like `X[,3]`) with actual feature names
#' to improve interpretability. A horizontal bar plot visualizes rule frequency.
#'
#' @importFrom ggplot2 ggplot aes geom_col coord_flip labs theme_minimal
#' @importFrom inTrees RF2List extractRules getRuleMetric presentRules
#'
#' @keywords internal
#'
rule_extraction <- function(model, X, y, task, top_n = 10) {
  # Handle caret::train or raw randomForest
  if (inherits(model, "train") && inherits(model$finalModel, "randomForest")) {
    rf_model <- model$finalModel
  } else if (inherits(model, "randomForest")) {
    rf_model <- model
  } else {
    return(list(error = "Only randomForest models or caret::train wrapping randomForest are supported."))
  }

  if (task != "classification") {
    return(list(error = "rule_extraction only supports classification tasks."))
  }

  y <- as.factor(y)

  # Extract rules from RF
  surrogate <- inTrees::RF2List(rf_model)
  rules <- inTrees::extractRules(surrogate, X)
  rule_metrics <- inTrees::getRuleMetric(rules, X, y)
  simplified <- inTrees::presentRules(rule_metrics, colnames(X))

  # Rule importance plot
  rule_metrics <- as.data.frame(rule_metrics) |>
    dplyr::mutate(len = as.numeric(len),
                  freq = as.numeric(freq),
                  err = as.numeric(err)) |>
    dplyr::arrange(desc(freq))

  # Translate rule conditions to use feature names instead of X[,i]
  translate_conditions <- function(conditions, colnames_X) {
    for (i in seq_along(colnames_X)) {
      # Replace X[,i] with the corresponding feature name using regex
      conditions <- gsub(
        pattern = paste0("X\\[,", i, "\\]"),
        replacement = colnames_X[i],
        x = conditions,
        fixed = FALSE
      )
    }
    return(conditions)
  }
  rule_metrics$condition <- translate_conditions(rule_metrics$condition, colnames(X))
  top_rules <- rule_metrics[order(-rule_metrics$freq), ][1:min(top_n, nrow(rule_metrics)), ]
  top_rules$Rule <- factor(top_rules$condition, levels = rev(unique(top_rules$condition)))

  rule_plot <-
    ggplot2::ggplot(top_rules, ggplot2::aes(x = Rule, y = freq)) +
      ggplot2::geom_col(fill = "#4E79A7") +
      ggplot2::coord_flip() +
      ggplot2::labs(
        title = "Top Interpretable Rules",
        x = "Rule",
        y = "Frequency"
      ) +
      ggplot2::theme_minimal(base_size = 12)

  return(list(
    rules = simplified,
    importance = rule_metrics,
    plot = rule_plot
  ))
}

# ================== Helper Functions ================== #

#' Model Wrapper Setup for Interpretability
#'
#' @description
#' Standardizes input model structure and prediction interface for use with
#' interpretability frameworks (e.g., SHAP, LIME, DALEX). Supports caret,
#' tidymodels, and raw models including `randomForest`, `xgboost`, and others.
#'
#' @param model A trained model object. Supported types: `caret::train`, `workflow`, or raw models like `randomForest`.
#' @param data A dataframe or matrix of predictors used for modeling.
#' @param y (Optional) Outcome vector. Required for raw models.
#' @param task Task type: either `"classification"` or `"regression"`.
#'
#' @return A named list with components:
#' \itemize{
#'   \item \strong{X} - Predictor matrix (features)
#'   \item \strong{y} - Target variable (response)
#'   \item \strong{predict_fun} - A unified prediction function (returns numeric matrix)
#'   \item \strong{model_class} - String describing the model type ("caret", "tidymodels", or raw class name)
#' }
#'
#' @details
#' The returned `predict_fun` is guaranteed to return a numeric matrix,
#' making it compatible with tools like `iml`, `DALEX`, and `lime`.
#'
#' @keywords internal
#'
setup_model_wrapper <- function(model, data, y, task) {

  # Helper: standardize prediction output
  sanitize_prediction <- function(pred) {
    if (is.data.frame(pred)) pred <- as.matrix(pred)
    if (is.factor(pred) || is.character(pred)) {
      stop("Prediction output must be numeric for interpretability tools.")
    }
    if (!is.matrix(pred)) pred <- as.matrix(pred)
    if (!is.numeric(pred)) pred <- apply(pred, 2, as.numeric)
    return(pred)
  }

  # Extract data from caret/tidymodels objects
  if (inherits(model, "train")) {
    # Caret model
    y <- model$trainingData$.outcome
    X <- model$trainingData[, setdiff(colnames(model$trainingData), ".outcome"), drop = FALSE]
    predict_fun <- function(object, newdata) {
      pred <- if (task == "classification") {
        predict(object, newdata, type = "prob")
      } else {
        predict(object, newdata)
      }
      sanitize_prediction(pred)
    }
    model_class <- "caret"

  } else if (inherits(model, "workflow")) {
    # Tidymodels workflow
    target <- all.vars(model$pre$actions$recipe$recipe$var_info$variable)
    y <- data[[target]]
    X <- data[, setdiff(colnames(data), target)]
    predict_fun <- function(object, newdata) {
      pred <- if (task == "classification") {
        predict(object, newdata, type = "prob")
      } else {
        predict(object, newdata)
      }
      sanitize_prediction(pred)
    }
    model_class <- "tidymodels"

  } else {
    # Raw model object
    if (is.null(y)) stop("y must be provided for non-caret models")
    X <- data
    predict_fun <- function(object, newdata) {
      pred <- if (inherits(object, "randomForest")) {
        if (task == "classification") {
          predict(object, newdata, type = "prob")
        } else {
          predict(object, newdata)
        }
      } else if (inherits(object, "xgb.Booster")) {
        if (task == "classification") {
          matrix(predict(object, as.matrix(newdata)), ncol = length(unique(y)))
        } else {
          predict(object, as.matrix(newdata))
        }
      } else {
        predict(object, newdata)
      }
      sanitize_prediction(pred)
    }
    model_class <- class(model)[1]
  }

  list(
    X = X,
    y = y,
    predict_fun = predict_fun,
    model_class = model_class
  )
}

#' Save Interpretation Plots
#'
#' @keywords internal
save_interpretation_plots <- function(results, save_dir) {
  if (!is.null(results$shap)) {
    ggsave(file.path(save_dir, "shap_summary.png"),
           results$shap$summary_plot, width = 8, height = 6)
    ggsave(file.path(save_dir, "shap_beeswarm.png"),
           results$shap$beeswarm_plot, width = 8, height = 6)

    for (feat in names(results$shap$dependence_plots)) {
      ggsave(file.path(save_dir, paste0("shap_", feat, ".png")),
             results$shap$dependence_plots[[feat]], width = 7, height = 5)
    }
  }

  if (!is.null(results$dalex)) {
    ggsave(file.path(save_dir, "dalex_importance.png"),
           results$dalex$importance_plot, width = 8, height = 6)

    for (plot_type in c("pdp", "ale")) {
      plots <- results$dalex[[paste0(plot_type, "_plots")]]
      for (feat in names(plots)) {
        ggsave(file.path(save_dir, paste0(plot_type, "_", feat, ".png")),
               plots[[feat]], width = 7, height = 5)
      }
    }

    if (!is.null(results$dalex$interaction_plot)) {
      ggsave(file.path(save_dir, "dalex_interaction.png"),
             results$dalex$interaction_plot, width = 8, height = 6)
    }
  }

  if (!is.null(results$lime$plot)) {
    ggsave(file.path(save_dir, "lime_explanations.png"),
           results$lime$plot, width = 8, height = 6)
  }

  if (!is.null(results$counterfactuals$plot)) {
    ggsave(file.path(save_dir, "counterfactuals.png"),
           results$counterfactuals$plot, width = 8, height = 6)
  }
}


#' Fast SHAP Computation with Parallel Processing
#'
#' @param predictor iml Predictor object
#' @param X Feature data (data.frame or matrix)
#' @param nsim Number of simulations per sample
#' @param sample_frac Fraction of samples to compute (0-1)
#' @param parallel Logical, whether to use parallel processing
#' @param n_cores Number of cores for parallel (default: detectCores - 1)
#' @param seed Random seed for reproducibility
#'
#' @importFrom foreach %dopar%
#'
#' @return data.frame with SHAP values and sample IDs
#'
#' @keywords internal
#'
compute_shap <- function(
    predictor,
    X,
    nsim = 100,
    sample_frac = 0.2,
    parallel = TRUE,
    n_cores = max(parallel::detectCores() - 1, 1),
    seed = 123) {

  set.seed(seed)

  sample_ids <- sample(seq_len(nrow(X)),
                       size = round(nrow(X) * sample_frac),
                       replace = FALSE)

  pb <- progress::progress_bar$new(
    format = "Computing SHAP [:bar] :percent (:eta remaining)",
    total = length(sample_ids)
  )

  compute_one <- function(i) {
    pb$tick()
    res <- iml::Shapley$new(
      predictor,
      x.interest = X[i, , drop = FALSE],
      sample.size = nsim
    )$results
    res$sample_id <- i
    res$feature_value <- X[i, res$feature, drop = TRUE]
    res
  }

  if (parallel && n_cores > 1) {
    cl <- parallel::makeCluster(n_cores)
    doSNOW::registerDoSNOW(cl)
    shap_list <- foreach::foreach(
      i = sample_ids,
      .packages = "iml",
      .combine = rbind
    ) %dopar% compute_one(i)
    parallel::stopCluster(cl)
  } else {
    shap_list <- lapply(sample_ids, compute_one) |>
      dplyr::bind_rows()
  }

  return(shap_list)
}
