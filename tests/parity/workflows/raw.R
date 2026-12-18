suppressPackageStartupMessages(library(nirs4all))
observe <- function(name) {
  model <- tryCatch(nirs4all_multimodal_load(paste0(name, ".json")), error = function(e) {
    if (!grepl("Invalid multimodal predictor", conditionMessage(e))) stop(e)
    e
  })
  if (inherits(model, "error")) return("refused")
  on.exit(n4m::n4m_close(model$native))
  data <- file.path(Sys.getenv("NIRS4ALL_MULTIMODAL_FIXTURE"), "predict.json")
  result <- stats::predict(model, nirs4all_dataset(data))
  jsonlite::write_json(result, paste0("r-", name, ".json"), digits = I(17L))
  model$target_names[[1L]]
}
writeLines(vapply(readLines("cases.txt"), observe, character(1)), "r.txt", useBytes = TRUE)
