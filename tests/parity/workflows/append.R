suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
read_text <- function(name) paste(readLines(name, warn = FALSE), collapse = "")
policies <- jsonlite::fromJSON(read_text("policies.json"), simplifyVector = FALSE)
model <- nirs4all_run_multimodal(read_text("train.json"), read_text("pipeline.json"),
                               policies, run_id = "run:r")
nirs4all_native_multimodal_export(model, "r.json")
receipt <- nirs4all_native_workspace("history", "append",
    list(run_id = "run:r", recipe_id = "ridge.1", artifact = "r.json"))
stopifnot(receipt$revision == 4L, receipt$project_id == "fruit")
snapshot <- nirs4all_native_workspace("history", "backup", list(destination = "snapshot"),
                                      read_only = TRUE)
stopifnot(identical(snapshot$workspace_id, receipt$workspace_id), snapshot$revision == 4L)
cat("R appended run:r\n")
