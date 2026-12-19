suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
dataset <- if (file.exists("record.json")) {
  nirs4all_dataset("record.json")
} else {
  jsonlite::read_json("dataset.json", simplifyVector = TRUE)
}
arguments <- commandArgs(trailingOnly = TRUE)
recipe_path <- if (length(arguments)) arguments[[1L]] else "recipe.json"
result <- nirs4all_run_portable_pipeline(recipe_path, dataset)
jsonlite::write_json(result, "r.json", digits = 17, auto_unbox = TRUE)
