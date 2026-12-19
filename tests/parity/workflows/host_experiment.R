suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
catalog <- nirs4all_native_workspace("project", "list", read_only = TRUE)
entry <- catalog$result$runs[[1L]]
stopifnot(isTRUE(entry$model_retained), entry$host_refit$requirement$runtime == "python")
query <- nirs4all_native_workspace("project", "query",
    list(run_id = entry$run_id, expected_revision = catalog$revision), read_only = TRUE)
stopifnot(query$result$manifest$selected_variant_id == entry$winner_variant_id)
writeLines(attr(catalog, "native_json"), "r-list.json")
writeLines(attr(query, "native_json"), "r-query.json")
backup <- nirs4all_native_workspace("project", "backup",
    list(destination = "snapshot", expected_revision = catalog$revision), read_only = TRUE)
stopifnot(backup$workspace_id == catalog$workspace_id, backup$revision == catalog$revision)
