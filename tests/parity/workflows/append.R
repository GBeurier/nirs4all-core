suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
read_text <- function(name) paste(readLines(name, warn = FALSE), collapse = "")
capabilities <- nirs4all_native_workspace_capabilities()
stopifnot(isTRUE(capabilities$operations$query$read_only),
          identical(capabilities$operations$append$read_only, FALSE))
writeLines(attr(capabilities, "native_json"), "r-capabilities.json")
policies <- jsonlite::fromJSON(read_text("policies.json"), simplifyVector = FALSE)
verified <- nirs4all_native_workspace("history", "verify_dataset",
    list(dataset_id = "train.1", artifact = "train.json"), read_only = TRUE)
stopifnot(verified$revision == 4L, verified$result$dataset_id == "train.1")
model <- nirs4all_run_multimodal(read_text("train.json"), read_text("pipeline.json"),
                               policies, run_id = "run:r")
nirs4all_native_multimodal_export(model, "r.json")
receipt <- nirs4all_native_workspace("history", "append",
    list(run_id = "run:r", recipe_id = "recipe.1", dataset_id = "train.1", artifact = "r.json"))
stopifnot(receipt$revision == 5L, receipt$project_id == "fruit")
snapshot <- nirs4all_native_workspace("history", "backup", list(destination = "snapshot"),
                                      read_only = TRUE)
stopifnot(identical(snapshot$workspace_id, receipt$workspace_id), snapshot$revision == 5L)
cat("R appended run:r\n")
