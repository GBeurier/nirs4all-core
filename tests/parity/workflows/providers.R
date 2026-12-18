suppressPackageStartupMessages(library(nirs4all))
for (runtime in c("python", "r")) {
  if (runtime == "python") {
    provider <- nirs4all_prepare_python_runtime
    args <- list(python = Sys.getenv("NIRS4ALL_PYTHON_BASE"), uv = Sys.getenv("NIRS4ALL_UV"),
                 wheelhouse = Sys.getenv("NIRS4ALL_WHEELHOUSE"))
  } else {
    provider <- nirs4all_prepare_r_runtime
    args <- list(bundle = Sys.getenv("NIRS4ALL_R_BUNDLE"))
  }
  path <- Sys.getenv(paste0("NIRS4ALL_", toupper(runtime), "_LOCK"))
  args$lock <- paste(readLines(path, warn = FALSE), collapse = "\n")
  prepare <- function(folder, digest = NULL) {
    do.call(provider, c(args, list(destination = folder, restore_inventory_sha256 = digest)))
  }
  first <- prepare("first")
  stopifnot(isTRUE(first$reused))
  failed <- try(prepare("first", strrep("0", 64)), silent = TRUE)
  stopifnot(inherits(failed, "try-error"), grepl("runtime_inventory_mismatch", failed))
  args$lock <- jsonlite::fromJSON(args$lock, simplifyVector = FALSE)
  second <- prepare("second", first$inventory$lock_sha256)
  stopifnot(isTRUE(prepare("second", first$inventory$lock_sha256)$reused))
  writeLines(attr(second, "native_json"), paste0("second-", runtime, ".json"))
}
