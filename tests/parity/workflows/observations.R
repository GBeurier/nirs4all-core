suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
for (request in jsonlite::fromJSON("requests.json", simplifyVector = FALSE)) {
    raw <- tryCatch({
        view <- nirs4all_native_workspace("backup", "query_observations", request$fields,
                                           read_only = TRUE)
        attr(view, "native_json")
    }, error = function(e) {
        if (!grepl("revision_conflict", conditionMessage(e), fixed = TRUE)) stop(e)
        '"revision_conflict"'
    })
    writeBin(charToRaw(raw), paste0("r-", request$key, ".json"))
}
