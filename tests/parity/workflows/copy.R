suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
call_workspace <- nirs4all_native_workspace
copy <- call_workspace("project", "copy_sdk_v5",
                       list(project_id = "pilot", source = "source"))
view <- call_workspace("project", "list", read_only = TRUE)
stopifnot(identical(copy$workspace_id, view$workspace_id),
          length(view$result$sdk_attempts) == 2L,
          length(view$result$runs) == 0L,
          is.null(view$result$unavailable[[1]]$missing[[1]]$lock_sha256))
snapshot <- call_workspace("project", "backup", list(destination = "backup"),
                           read_only = TRUE)
stopifnot(identical(copy$revision, snapshot$revision))
