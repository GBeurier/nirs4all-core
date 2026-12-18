suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
read_text <- function(name) paste(readLines(name, warn = FALSE), collapse = "\n")
inputs <- list(original = read_text("predict.json"),
               fresh = read_text("predict-fresh.json"))
producers <- c("python", "r", "octave", "node")
models <- lapply(setNames(producers, producers), function(producer) {
  nirs4all_native_multimodal_load(sprintf("selected-%s.json", producer))
})
for (producer in producers) {
  for (cohort in names(inputs)) {
    result <- nirs4all_multimodal_predict(models[[producer]], inputs[[cohort]])
    path <- sprintf("r-from-%s-%s.json", producer, cohort)
    writeBin(charToRaw(attr(result, "native_json")), path)
  }
}

retrained <- nirs4all_multimodal_retrain(models$python, read_text("train.json"),
                                        run_id = "run:retrain:r")
nirs4all_native_multimodal_export(retrained, "retrained-r.json")
