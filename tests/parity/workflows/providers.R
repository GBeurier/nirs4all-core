suppressPackageStartupMessages(library(nirs4all))

# Ignore JSON object key order, preserving array order and exact package names.
ordered <- function(value) {
  if (!is.list(value)) return(value)
  if (!is.null(names(value))) value <- value[order(names(value))]
  lapply(value, ordered)
}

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
  lock <- paste(readLines(path, warn = FALSE), collapse = "\n")
  if (runtime == "python") {
    requirements <- jsonlite::fromJSON("requirements.json", simplifyVector = FALSE)
    resolved <- do.call(nirs4all_resolve_python_runtime, c(list(requirements = requirements), args))
    approved <- jsonlite::fromJSON("approved.json", simplifyVector = FALSE)
  } else {
    requirements <- jsonlite::fromJSON("r-requirements.json", simplifyVector = FALSE)
    resolved <- do.call(nirs4all_resolve_r_runtime, c(list(requirements = requirements), args))
    approved <- jsonlite::fromJSON(lock, simplifyVector = FALSE)
  }
  stopifnot(identical(ordered(resolved), ordered(approved)))
  args$lock <- attr(resolved, "native_json")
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

restored <- nirs4all_restore_runtimes("history",
  paste(readLines("restore.json", warn = FALSE), collapse = "\n"), "restored")
stopifnot(length(restored$prepared) == 2L)
writeLines(attr(restored, "native_json"), "restored-r.json")
bound <- nirs4all_bind_training_runtimes("training.json",
  paste(readLines("binding.json", warn = FALSE), collapse = "\n"))
writeLines(attr(bound, "native_json"), "bound-r.json")
