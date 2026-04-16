# build package
roxygen2::roxygenise(getwd())
devtools::check(document = FALSE)
devtools::build(binary = FALSE, manual = TRUE, quiet = FALSE)

# build pkgdown
pkgdown::build_site() # Run to build the website


data_class <- read.csv("inst/extdata/data_class.csv")
data_reg <- read.csv("inst/extdata/data_reg.csv")

save(data_class, file = "data/data_class.rda")
save(data_reg, file = "data/data_reg.rda")
