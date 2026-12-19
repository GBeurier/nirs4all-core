suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
dataset <- if (file.exists("record.json")) {
  nirs4all_dataset("record.json")
} else {
  jsonlite::read_json("dataset.json", simplifyVector = TRUE)
}
result <- nirs4all_run_portable_pipeline("recipe.json", dataset)
jsonlite::write_json(result, "r.json", digits = 17, auto_unbox = TRUE)
