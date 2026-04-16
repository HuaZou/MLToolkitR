#' Plot class distribution
#'
#' Visualizes the number of samples per class in a classification dataset.
#'
#' @param data A data frame, such as `data_class`.
#' @param class_col The name of the column containing class labels (e.g., "NObeyesdad").
#' @return A ggplot bar plot showing the count of each class.
#' @export
#'
#' @examples
#' plot_class_distribution(data_class, class_col = "NObeyesdad")
#'
plot_class_distribution <- function(data, class_col = "Class") {

  ggplot(data, aes_string(x = class_col)) +
    geom_bar(fill = "steelblue", color = "black") +
    geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.5) +
    labs(title = "Sample Count per Class", x = "Class", y = "Count") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold"),
      axis.title = element_text(face = "bold"),
      axis.text.x = element_text(angle = 45, vjust = 0.5))
}

#' Plot correlation heatmap
#'
#' Shows Pearson correlation matrix between numeric features in a data frame.
#'
#' @param data A data frame with only numeric features (e.g., `data_class[, 1:10]` or `data_reg[, 1:10]`).
#' @param top_n Number of top highly variable features to include (default = 10)
#' @param p_cutoff The p-value cutoff for statistical significance of correlations (default = 0.05).
#'        Correlations with a p-value greater than this threshold will be excluded from the heatmap.
#'
#' @return A correlation heatmap
#' @export
#'
#' @examples
#' plot_feature_correlation(data_class[, 1:10])
#'
plot_feature_correlation <- function(data, top_n = 10, p_cutoff = 0.05) {

  numeric_data <- data[, sapply(data, is.numeric)]
  if (top_n < ncol(numeric_data)) {
    vars <- apply(numeric_data, 2, var)
    numeric_data <- numeric_data[, order(vars, decreasing = TRUE)[1:top_n]]
  }

  rcorr_res <- Hmisc::rcorr(as.matrix(numeric_data))
  corr_matrix <- rcorr_res$r
  p_matrix <- rcorr_res$P

  corr_matrix[p_matrix > p_cutoff] <- NA

  corrplot::corrplot(
    corr_matrix,
    method = "color",
    type = "upper",
    tl.cex = 0.6,
    na.label = " ",
    addCoef.col = "black",
    number.cex = 0.5
  )
}

#' Plot feature distributions by group
#'
#' Visualizes the distribution of a numeric feature across different groups/classes.
#'
#' @param data A data frame, e.g., `data_class`.
#' @param feature Feature name (string), e.g., "Height".
#' @param group Grouping variable name (string), e.g., "NObeyesdad".
#' @return A ggplot density plot
#' @export
#'
#' @examples
#' plot_feature_by_group(data_class, feature = "Height", group = "NObeyesdad")
#'
plot_feature_by_group <- function(data, feature, group) {
  ggplot(data, aes_string(x = feature, fill = group)) +
    geom_density(alpha = 0.5) +
    theme_minimal() +
    labs(title = paste("Distribution of", feature, "by", group))
}

#' Summarize data statistics
#'
#' Provides summary statistics (mean, standard deviation, NA count) for numeric features in a dataset.
#'
#' @param data A data frame such as `data_class` or `data_reg`
#' @return A data frame summarizing mean, standard deviation, and missing value count per numeric feature
#' @export
#'
#' @examples
#' summarize_data_statistics(data_reg)
#'
summarize_data_statistics <- function(data) {

  numeric_data <- data[, sapply(data, is.numeric)]

  summary_df <- data.frame(
    Feature = names(numeric_data),
    Mean = sapply(numeric_data, mean, na.rm = TRUE),
    Median = sapply(numeric_data, median, na.rm = TRUE),
    SD = sapply(numeric_data, sd, na.rm = TRUE),
    IQR = sapply(numeric_data, IQR, na.rm = TRUE),
    Min = sapply(numeric_data, min, na.rm = TRUE),
    Max = sapply(numeric_data, max, na.rm = TRUE),
    Range = sapply(numeric_data, function(x) diff(range(x, na.rm = TRUE))),
    NA_Count = sapply(numeric_data, function(x) sum(is.na(x))),
    Zero_Count = sapply(numeric_data, function(x) sum(x == 0, na.rm = TRUE)),
    Unique_Values = sapply(numeric_data, function(x) length(unique(na.omit(x))))
  )

  return(summary_df)
}
