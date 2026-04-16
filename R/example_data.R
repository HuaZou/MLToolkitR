#' Example Multiclass Classification Dataset
#'
#' This dataset include data for the estimation of obesity levels in individuals
#' from the countries of Mexico, Peru and Colombia, based on their eating habits and
#' physical condition. The data contains 17 attributes and 2111 records, the records are
#' labeled with the class variable NObesity (Obesity Level), that allows classification of
#' the data using the values of Insufficient Weight, Normal Weight, Overweight Level I,
#' Overweight Level II, Obesity Type I, Obesity Type II and Obesity Type III.
#'
#'
#' @format A data frame with 2086 rows and 15 columns:
#' \describe{
#'   \item{Height}{predictor variables}
#'   \item{Weight}{predictor variables}
#'   \item{family_history_with_overweight}{predictor variables}
#'   \item{SCC}{predictor variables}
#'   \item{MTRANS_Walking}{predictor variables}
#'   \item{FAVC_z}{predictor variables}
#'   \item{FCVC_minmax}{predictor variables}
#'   \item{NCP_z}{predictor variables}
#'   \item{CAEC_minmax}{predictor variables}
#'   \item{CH2O_minmax}{predictor variables}
#'   \item{FAF_minmax}{predictor variables}
#'   \item{TUE_z}{predictor variables}
#'   \item{CALC_z}{predictor variables}
#'   \item{Age_bin_minmax}{predictor variables}
#'   \item{NObeyesdad}{Factor indicating one of seven classes}
#' }
#' @source from https://www.kaggle.com/
"data_class"

#' Example Regression Dataset
#'
#' A dataset for testing regression algorithms. It includes 1000 samples with
#' 10 numeric predictor features and one continuous price variable.
#'
#' @format A data frame with 1000 rows and 10 columns:
#' \describe{
#'   \item{carat}{predictor variables}
#'   \item{clarity}{predictor variables}
#'   \item{color}{predictor variables}
#'   \item{cut}{predictor variables}
#'   \item{depth}{predictor variables}
#'   \item{table}{predictor variables}
#'   \item{x}{predictor variables}
#'   \item{y}{predictor variables}
#'   \item{z}{predictor variables}
#'   \item{price}{Continuous price variable}
#' }
#' @source from https://www.kaggle.com/
"data_reg"

