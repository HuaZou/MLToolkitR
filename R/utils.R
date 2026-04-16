#' Clean classification labels to caret-friendly names
#' @noRd
#' @keywords internal
clean_labels <- function(y) {
  levels(y) <- make.names(levels(y))
  return(y)
}
