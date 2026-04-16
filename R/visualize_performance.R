#' @title Visualize Model Performance and Characteristics
#'
#' @description
#' Generates diagnostic and performance plots for trained models, including:
#' \itemize{
#'   \item For classification: ROC curves, precision-recall curves, confusion matrices
#'   \item For regression: Actual vs predicted plots, residual diagnostics
#'   \item Model-agnostic: Feature importance, partial dependence plots (when available)
#' }
#'
#' @details
#' Key visualizations:
#' \itemize{
#'   \item \strong{Classification}:
#'   \itemize{
#'     \item Enhanced confusion matrix with proportions
#'     \item Multi-class ROC curves (one-vs-rest)
#'     \item Probability calibration plots
#'   }
#'   \item \strong{Regression}:
#'   \itemize{
#'     \item Prediction error plots with confidence bands
#'     \item Residual distribution diagnostics
#'     \item Heteroscedasticity checks
#'   }
#'   \item \strong{Feature Analysis}:
#'   \itemize{
#'     \item Interactive importance plots (when ggplotly available)
#'     \item Partial dependence plots for key features
#'   }
#' }
#'
#' @author Created by Hua Zou (2025-04-29, Shanghai, China)
#'
#' @param model A trained model object from `train_model()`
#' @param newdata Dataframe/matrix of features for prediction
#' @param y_true True labels (factor) or numeric values
#' @param save_plots Logical indicating whether to save plots to files
#' @param save_dir Directory path for saving plots (default: "model_plots")
#' @param n_features Number of top features to show in importance plot (default: 15)
#'
#' @return A named list of ggplot objects (invisibly returned)
#'
#' @import ggplot2
#' @importFrom pROC roc ggroc multiclass.roc
#' @importFrom caret varImp
#' @importFrom DALEX model_profile
#' @importFrom scales percent
#'
#' @examples
#' # Classification example
#' \dontrun{
#' library(caret)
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
#' plots <- visualize_model(
#'   model = rf_model,
#'   newdata = test_data[, -which(names(train_data) == "NObeyesdad")],
#'   y_true = test_data$NObeyesdad
#' )
#' print(plots$confusion_matrix)
#' }
#'
#' # Regression example
#' \dontrun{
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
#'
#' plots <- visualize_model(reg_model, test_reg[, -which(names(train_reg) == "price")], test_reg$price)
#' print(plots$actual_vs_predicted)
#' }
#'
#' @export
#'
visualize_model <- function(
    model,
    newdata,
    y_true,
    save_plots = FALSE,
    save_dir = "model_plots",
    n_features = 15) {

  if (!inherits(model, "train")) {
    stop("Model must be a caret-trained object")
  }

  outcome <- model$trainingData$.outcome
  is_classification <- is.factor(outcome)
  is_regression <- is.numeric(outcome)

  plots <- list()

  if (is_classification) {
    y_pred <- predict_model(model, newdata, type = "raw")
    probs <- predict_model(model, newdata, type = "prob")
    y_true <- factor(y_true, levels = levels(outcome))

    # Enhanced Confusion Matrix
    cm <- caret::confusionMatrix(y_pred, y_true)
    cm_df <- as.data.frame(cm$table)
    # cm_df$Percent <- cm_df$Freq / sum(cm_df$Freq)
    row_totals <- cm_df |>
      dplyr::group_by(Reference) |>
      dplyr::summarise(RowTotal = sum(Freq))
    cm_df <- cm_df |>
      dplyr::left_join(row_totals, by = "Reference") |>
      dplyr::mutate(Percent = Freq / RowTotal)

    plots$confusion_matrix <- ggplot(cm_df, aes(x = Prediction, y = Reference, fill = Freq)) +
      geom_tile(color = "white") +
      geom_text(aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent*100)),
                color = "black", size = 3.5) +
      scale_fill_gradient(low = "white", high = "#0072B2", name = "Count") +
      theme_minimal(base_size = 12) +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            panel.grid = element_blank()) +
      labs(title = "Confusion Matrix",
           subtitle = "Count (Percentage)",
           x = "Predicted Class",
           y = "Actual Class")

    # ROC Curve (handles multi-class)
    if (nlevels(y_true) == 2) {
      roc_obj <- pROC::roc(y_true, probs[, 2])
      plots$roc_curve <- ggroc(roc_obj, size = 1) +
        geom_abline(slope = 1, intercept = 1, linetype = "dashed") +
        ggtitle(sprintf("ROC Curve (AUC = %.3f)", pROC::auc(roc_obj))) +
        theme_minimal() +
        coord_equal()
    } else {

      tryCatch({
        roc_multiclass <- pROC::multiclass.roc(y_true, probs)
        plots$roc_curve <- plot_multiclass_roc(roc_multiclass)
        if (is.null(plots$roc_curve)) {
          warning("ROC curve generation failed - plotting individual classes instead")
          plots$roc_curve <- plot_individual_rocs(y_true, probs)
        }
      }, error = function(e) {
        warning("Failed to create ROC plot: ", e$message)
        plots$roc_curve <- NULL
      })

    }
    # Precision-Recall Curve
    if (nlevels(y_true) == 2) {
      fg <- probs[y_true == levels(y_true)[2], 2]
      bg <- probs[y_true != levels(y_true)[2], 2]
      pr <- PRROC::pr.curve(scores.class0 = fg, scores.class1 = bg, curve = TRUE)
      plots$pr_curve <- ggplot(data.frame(recall = pr$curve[, 1],
                                          precision = pr$curve[, 2]),
                               aes(recall, precision)) +
        geom_line(color = "#D55E00", size = 1) +
        theme_minimal() +
        labs(title = sprintf("Precision-Recall Curve (AUC = %.3f)", pr$auc.integral),
             x = "Recall", y = "Precision")
    }

    # Probability Calibration Plot
    plots$calibration_curve <- plot_calibration_curve(y_true, probs)

  } else if (is_regression) {
    y_pred <- predict_model(model, newdata, type = "raw")
    y_true <- as.numeric(y_true)

    # Enhanced Actual vs Predicted Plot
    pred_df <- data.frame(Actual = y_true, Predicted = y_pred)
    corr <- cor(y_true, y_pred)

    plots$actual_vs_predicted <- plot_actual_vs_predicted(
      y_true = as.numeric(y_true),
      y_pred = as.numeric(y_pred),
      alpha = 0.7,
      annot_pos = c(0.05, 0.95)
    )

    # Residual Diagnostics
    residuals <- y_true - y_pred
    resid_df <- data.frame(Predicted = y_pred, Residuals = residuals)

    plots$residual_plot <- ggplot(resid_df, aes(Predicted, Residuals)) +
      geom_point(alpha = 0.6, color = "#0072B2") +
      geom_hline(yintercept = 0, linetype = "dashed", color = "#D55E00") +
      geom_smooth(method = "loess", se = TRUE, color = "#E69F00") +
      theme_minimal() +
      labs(title = "Residual Diagnostics",
           x = "Predicted Values", y = "Residuals")

    # Residual Distribution
    plots$residual_distribution <- ggplot(resid_df, aes(Residuals)) +
      geom_histogram(aes(y = after_stat(density)), bins = 30,
                     fill = "#56B4E9", alpha = 0.7) +
      geom_density(color = "#D55E00", size = 1) +
      theme_minimal() +
      labs(title = "Residual Distribution",
           x = "Residuals", y = "Density")
  }

  # Feature Importance Plot
  plots$feature_importance <- plot_feature_importance(model, n_features)

  # Partial Dependence Plots (for top 3 features)
  tryCatch({
    imp <- caret::varImp(model)$importance
    top_features <- rownames(imp)[order(-imp[,1])][1:min(3, nrow(imp))]
    plots$partial_dependence <- plot_partial_dependence(model, newdata, top_features)
  }, error = function(e) {
    message("Partial dependence plots not available: ", e$message)
  })

  # Save plots if requested
  if (save_plots) {
    if (!dir.exists(save_dir)) dir.create(save_dir, recursive = TRUE)
    for (name in names(plots)) {
      try({
        ggsave(filename = file.path(save_dir, paste0(name, ".png")),
               plot = plots[[name]],
               width = 8, height = 6, dpi = 300)
      })
    }
  }

  invisible(plots)
}

#' Plot Feature Importance
#'
#' Generates a ggplot2 visualization of feature importance scores from a trained model.
#'
#' @description
#' This function takes a model object (typically from caret), extracts variable importance scores,
#' and creates an ordered bar plot of the top N most important features.
#'
#' @param model A trained model object that supports `caret::varImp()`
#' @param n_features Number of top features to display (default: 15)
#'
#' @return A ggplot2 object showing feature importance in descending order
#'
#' @details
#' The function handles:
#' \itemize{
#'   \item Extraction of importance scores via `caret::varImp()`
#'   \item Automatic selection of top N features
#'   \item Visual styling with ggplot2
#' }
#'
#' @importFrom caret varImp
#' @import ggplot2
#'
#' @examples
#' \dontrun{
#' # After training a model with train_model()
#' model <- train_model(iris[, -5], iris$Species, method = "rf")
#' plot_feature_importance(model, n_features = 3)
#' }
#'
#' @keywords internal
#'
plot_feature_importance <- function(model, n_features = 15) {

  imp <- tryCatch({
    caret::varImp(model)$importance
  }, error = function(e) {
    return(NULL)
  })

  if (is.null(imp)) return(NULL)

  imp_df <- data.frame(
    Feature = factor(rownames(imp)),
    Importance = imp[, 1],
    stringsAsFactors = FALSE
    )

    imp_df <- imp_df[order(-imp_df$Importance), ]
    if (nrow(imp_df) > n_features) {
      imp_df <- imp_df[1:n_features, ]
    }

    ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
      geom_col(fill = "#56B4E9", alpha = 0.8) +
      coord_flip() +
      theme_minimal() +
      labs(title = "Feature Importance",
           x = "",
           y = "Relative Importance") +
      theme(plot.title = element_text(hjust = 0.5))
}

#' Plot Probability Calibration Curve
#'
#' @description
#' Creates a calibration plot comparing predicted probabilities to actual observed frequencies.
#' Perfect calibration would follow the 45-degree line. Points above/below indicate over/under-confidence.
#'
#' @param y_true True class labels (factor)
#' @param probs Matrix of predicted probabilities (n_samples × n_classes)
#' @return ggplot object showing calibration curve
#'
#' @details
#' Implementation:
#' 1. Bins predicted probabilities into quantile bins
#' 2. Calculates mean predicted probability and actual fraction positive per bin
#' 3. Plots with confidence bands using binomial CI
#'
#' @importFrom dplyr mutate group_by summarise
#' @importFrom stats qnorm
#' @importFrom scales percent
#'
#' @keywords internal
#'
plot_calibration_curve <- function(y_true, probs) {

  if (ncol(probs) != 2) {
    message("Calibration curve only implemented for binary classification")
    return(NULL)
  }

  # Prepare data
  y_true <- as.numeric(y_true) - 1  # Convert to 0/1
  prob_df <- data.frame(
    true_class = y_true,
    pred_prob = probs[, 2]  # Use positive class probability
  )

  # Bin probabilities
  calib_data <- prob_df |>
    mutate(prob_bin = cut(pred_prob,
                          breaks = quantile(pred_prob, seq(0, 1, 0.1)),
                          include.lowest = TRUE)) |>
    group_by(prob_bin) |>
    summarise(
      mean_pred = mean(pred_prob),
      mean_actual = mean(true_class),
      n = n(),
      se = sqrt(mean_actual * (1 - mean_actual) / n),
      lower = pmax(0, mean_actual - qnorm(0.975) * se),
      upper = pmin(1, mean_actual + qnorm(0.975) * se)
    )

  # Create plot
  ggplot(calib_data, aes(x = mean_pred, y = mean_actual)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "skyblue", alpha = 0.3) +
    geom_point(size = 3, color = "#E69F00") +
    geom_line(color = "#56B4E9", size = 1) +
    scale_x_continuous(labels = scales::percent, limits = c(0, 1)) +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1)) +
    theme_minimal() +
    labs(title = "Probability Calibration Curve",
         subtitle = "Error bars show 95% binomial confidence intervals",
         x = "Mean Predicted Probability",
         y = "Fraction of Positives") +
    coord_equal()
}

#' Plot Multiclass ROC Curves
#'
#' @description
#' Creates ROC plots for multiclass classification with robust error handling.
#' Handles cases where pROC::multiclass.roc() doesn't return sensitivities/specificities.
#'
#' @details
#' Key improvements:
#' - Gracefully handles missing sensitivity/specificity values
#' - Falls back to individual class ROC curves when micro-average unavailable
#' - Clear warning messages about what data is available
#'
#' @param roc_obj A multiclass.roc object from pROC
#' @param colors Optional named vector of colors for classes
#' @param smooth Logical indicating whether to smooth curves
#' @param alpha Line transparency (0-1)
#'
#' @return ggplot object or NULL if plotting not possible
#'
#' @importFrom purrr map_dfr compact
#' @importFrom pROC auc
#'
#' @keywords internal
#'
plot_multiclass_roc <- function(
  roc_obj,
  colors = NULL,
  smooth = FALSE,
  alpha = 0.8
  ) {

  # Check if we have individual class curves
  if (is.null(roc_obj$rocs) || length(roc_obj$rocs) == 0) {
    warning("No ROC curves available in multiclass.roc object")
    return(NULL)
  }

  # Extract class names
  classes <- names(roc_obj$rocs)

  # Set default colors if not provided
  if (is.null(colors)) {
    colors <- scales::hue_pal()(length(classes))
    names(colors) <- classes
    colors["Micro-avg"] <- "black"  # Default micro-average color
  }

  # Extract individual class curves
  curves <- purrr::map_dfr(names(roc_obj$rocs), function(cls) {
    if (is.null(roc_obj$rocs[[cls]][[1]]$sensitivities)) {
      return(NULL)
    }
    data.frame(
      Class = cls,
      Sensitivity = roc_obj$rocs[[cls]][[1]]$sensitivities,
      Specificity = roc_obj$rocs[[cls]][[1]]$specificities,
      AUC = round(pROC::auc(roc_obj$rocs[[cls]][[1]]), 3),
      stringsAsFactors = FALSE
    )
  })

  curves <- purrr::compact(curves)

  if (nrow(curves) == 0) {
    warning("No valid class ROC curves found")
    return(NULL)
  }

  # Initialize plot data
  plot_data <- curves
  line_types <- rep("solid", nrow(curves))
  line_sizes <- rep(0.6, nrow(curves))

  # Add micro-average if available
  has_micro <- FALSE
  if (!is.null(roc_obj$sensitivities) &&
      !is.null(roc_obj$specificities) &&
      length(roc_obj$sensitivities) > 0) {
    micro_avg <- data.frame(
      Class = "Micro-avg",
      Sensitivity = roc_obj$sensitivities,
      Specificity = roc_obj$specificities,
      AUC = if (!is.null(roc_obj$auc)) round(roc_obj$auc, 3) else NA,
      stringsAsFactors = FALSE
    )
    plot_data <- rbind(plot_data, micro_avg)
    line_types <- c(line_types, "dashed")
    line_sizes <- c(line_sizes, 1.2)

    has_micro <- TRUE
  }

  # Create the plot
  p <- ggplot(plot_data, aes(x = 1 - Specificity, y = Sensitivity, color = Class)) +
    geom_line(alpha = alpha, linetype = 1, size = 1) +
    geom_abline(slope = 1, intercept = 0,
                linetype = "dotted", color = "gray50", size = 0.5) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    coord_equal() +
    theme_minimal(base_size = 12) +
    labs(title = "Multiclass ROC Curves",
         x = "False Positive Rate (1 - Specificity)",
         y = "True Positive Rate (Sensitivity)") +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold"),
      legend.position = c(1, 0.15),
      legend.justification = c("right", "bottom"),  # Right-bottom anchor
      legend.background = element_blank(),
      legend.box.background = element_blank(),
      panel.grid.minor = element_blank(),
      plot.margin = margin(10, 10, 10, 10)
    ) +
    guides(
      color = guide_legend(title = "Multi-Class (AUC)"),
      linetype = "none",
      size = "none"
    )

  # Apply custom colors and line types
  if (has_micro) {
    p <- p +
      scale_color_manual(
        values = colors,
        labels = function(x) {
          auc_val <- ifelse(x == "Micro-avg",
                            round(roc_obj$auc, 3),
                            curves$AUC[curves$Class == x][1])
          sprintf("%s (%.3f)", x, auc_val)
        }
      ) +
      scale_linetype_manual(values = setNames(line_types, plot_data$Class)) +
      scale_size_manual(values = setNames(line_sizes, plot_data$Class))
  } else {
    p <- p +
      scale_color_manual(
        values = colors[classes],
        labels = function(x) sprintf("%s (%.3f)", x, curves$AUC[curves$Class == x][1])
      )
  }

  return(p)
}


#' Plot Partial Dependence
#'
#' @description
#' Creates partial dependence plots for understanding feature effects
#'
#' @param model Trained model object
#' @param data New data for prediction
#' @param features Vector of feature names to plot
#' @return List of ggplot objects (one per feature)
#'
#' @importFrom DALEX model_profile
#' @import ggplot2
#'
#' @keywords internal
#'
plot_partial_dependence <- function(model, data, features) {
  tryCatch({
    # Create explainer
    explainer <- DALEX::explain(
      model,
      data = data,
      y = data[[1]],  # Dummy y, not actually used
      label = "Model"
    )

    # Calculate profiles
    profiles <- DALEX::model_profile(
      explainer,
      variables = features,
      type = "partial"
    )

    # Convert to ggplot
    plots <- plot(profiles) +
      theme_minimal() +
      labs(title = "Partial Dependence Plots",
           y = "Predicted Value") +
      theme(plot.title = element_text(hjust = 0.5, face = "bold"))

    return(plots)
  }, error = function(e) {
    warning("Failed to create partial dependence plots: ", e$message)
    return(NULL)
  })
}

#' Plot Individual ROC Curves for Multiclass Problems
#'
#' @description
#' Creates separate ROC curves for each class with customizable colors and optimized
#' legend placement. The legend is positioned at the bottom-right corner by default
#' for better visualization.
#'
#' @param y_true True class labels (factor or character vector)
#' @param probs Matrix of predicted probabilities (n_samples × n_classes)
#' @param colors Optional vector of colors for each class. If NULL, uses a default palette.
#' @param smooth Logical indicating whether to smooth ROC curves
#'
#' @return A combined ggplot object with ROC curves
#'
#' @importFrom pROC roc auc ggroc
#' @import ggplot2
#'
#' @examples
#' \dontrun{
#' data(iris)
#' probs <- matrix(runif(150*3), ncol=3)
#' probs <- probs / rowSums(probs)
#' colnames(probs) <- levels(iris$Species)
#'
#' # Custom colors
#' plot_individual_rocs(iris$Species, probs,
#'                     colors = c("setosa" = "blue",
#'                               "versicolor" = "red",
#'                               "virginica" = "green"))
#' }
#'
#' @keywords internal
#'
plot_individual_rocs <- function(
    y_true,
    probs,
    colors = NULL,
    smooth = FALSE) {

  # Input validation
  if (is.null(colnames(probs))) {
    warning("Probability matrix must have column names matching class levels")
    return(NULL)
  }

  classes <- colnames(probs)
  plot_list <- list()

  # Set default colors if not provided
  if (is.null(colors)) {
    colors <- scales::hue_pal()(length(classes))
    names(colors) <- classes
  }

  # Generate ROC plots
  for (cls in classes) {
    tryCatch({
      response <- as.numeric(y_true == cls)

      if (sum(response) == 0) {
        warning(sprintf("Skipping class '%s': no positive samples", cls))
        next
      }

      roc_obj <- pROC::roc(response, probs[, cls], smooth = smooth)

      # Create the plot with customized styling
      plot_list[[cls]] <-
        ggroc(roc_obj, legacy.axes = TRUE, color = colors[cls]) +
        geom_abline(slope = 1, intercept = 0,
                    linetype = "dashed", color = "gray60") +
        labs(
          title = sprintf("%s (AUC = %.3f)", cls, pROC::auc(roc_obj)),
          x = "False Positive Rate",
          y = "True Positive Rate"
        ) +
        scale_color_manual(values = colors[cls]) +
        theme_minimal(base_size = 11) +
        theme(
          plot.title = element_text(size = 10, face = "bold"),
          aspect.ratio = 1,
          legend.position = "none",
          panel.grid.minor = element_blank()
        ) +
        coord_equal()

    }, error = function(e) {
      warning(sprintf("ROC failed for class '%s': %s", cls, e$message))
      NULL
    })
  }

  # Combine plots with legend in bottom-right
  if (length(plot_list) > 0) {
    combined <- ggpubr::ggarrange(
      plotlist = plot_list,
      ncol = min(2, length(plot_list)),
      common.legend = TRUE
    )

    force_combine_plots <- function(plot_list) {
      if (inherits(plot_list, "gg")) return(plot_list)
      if (all(sapply(plot_list, inherits, "gg"))) {
        return(patchwork::wrap_plots(plot_list))
      }
      stop("Cannot combine plots")
    }

    # Add overall legend
    legend_df <- data.frame(
      Class = names(colors),
      Color = unname(colors)
    )

    combined <- force_combine_plots(combined)

    combined <- combined +
      guides(color = guide_legend(
        title = "Classes",
        override.aes = list(size = 2),
        nrow = 1
      )) +
      theme(
        plot.title = element_text(hjust = 0.5, face = "bold"),
        legend.position = c(1, 0.15),
        legend.justification = c("right", "bottom"),
        legend.background = element_blank(),
        legend.box.background = element_blank()
      )

    return(combined)
  } else {
    warning("No valid ROC curves generated")
    return(NULL)
  }
}


#' Enhanced Actual vs Predicted Plot for Regression
#'
#' @description
#' Creates an enhanced actual vs predicted plot with:
#' - Correlation coefficient (rho) and p-value annotation
#' - Confidence band around regression line
#' - Improved visual styling
#'
#' @param y_true Actual values (numeric vector)
#' @param y_pred Predicted values (numeric vector)
#' @param alpha Transparency level (0-1)
#' @param point_size Size of data points
#' @param annot_pos Position of statistics annotation (x, y coordinates)
#'
#' @return ggplot object
#'
#' @import ggplot2
#' @importFrom stats cor.test
#'
#' @keywords internal
#'
plot_actual_vs_predicted <- function(
    y_true,
    y_pred,
    alpha = 0.6,
    point_size = 2,
    annot_pos = c(0.95, 0.2)) {

  # Calculate correlation statistics
  cor_test <- cor.test(y_true, y_pred)
  rho <- round(cor_test$estimate, 3)
  p_value <- format.pval(cor_test$p.value, digits = 3)

  # Create annotation text
  annot_text <- paste0("rho = ", rho, ", p = ", p_value)

  plot_data <- data.frame(
    Actual = as.numeric(y_true),
    Predicted = as.numeric(y_pred)
  )

  ggplot(plot_data, aes(x = Actual, y = Predicted)) +
    geom_point(alpha = alpha, size = point_size, color = "#0072B2") +
    geom_smooth(method = "lm", formula = y ~ x,
                se = TRUE, color = "#D55E00",
                fill = "grey70", alpha = 0.2) +
    geom_abline(slope = 1, intercept = 0,
                linetype = "dashed", color = "black", linewidth = 0.5) +
    geom_text(
      data = data.frame(
        x = min(plot_data$Actual) + (1 - annot_pos[1]) * diff(range(plot_data$Actual)),
        y = max(plot_data$Predicted) - annot_pos[2] * diff(range(plot_data$Predicted)),
        label = annot_text
      ),
      aes(x = x, y = y, label = label),
      hjust = 1, vjust = 0,
      size = 4.5,
      color = "black",
      inherit.aes = FALSE
    ) +
    labs(
      title = "Actual vs Predicted Values",
      subtitle = "Dashed line represents perfect prediction",
      x = "Actual Values",
      y = "Predicted Values"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold"),
      plot.subtitle = element_text(hjust = 0.5),
      axis.title = element_text(face = "bold"),
      panel.grid.minor = element_blank()
    )
}
