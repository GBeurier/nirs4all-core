library(nirs4all)
setwd(commandArgs(trailingOnly = TRUE)[[1]])
read_json <- function(path) readLines(path, warn = FALSE)
ids <- jsonlite::fromJSON(read_json("names"))
x <- matrix(readBin("probe.bin", "double", n = length(ids) * 8L, endian = "little"),
            nrow = length(ids), byrow = TRUE)
replay <- function(model, path) {
  result <- nirs4all_pipeline_predict(model, x, sample_ids = ids)
  writeLines(attr(result, "native_json"), path)
}
replay(nirs4all_pipeline_load("incoming"), "received")
trained <- nirs4all_run_pipeline(read_json("dataset"), read_json("pipeline"))
nirs4all_pipeline_export(trained, "outgoing")
replay(trained, "local")
