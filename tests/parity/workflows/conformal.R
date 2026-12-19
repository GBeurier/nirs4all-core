suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
model <- nirs4all_load_calibrated("calibrated.n4a")
input <- jsonlite::read_json("input.json", simplifyVector = TRUE)
ids <- input$sample_ids
prediction <- nirs4all_predict_calibrated(model, input$x, ids)
metrics <- nirs4all_conformal_metrics(model, prediction, input$y, ids)
bad <- tryCatch(nirs4all_conformal_metrics(model, prediction, input$y, rev(ids)),
                error = identity)
stopifnot(inherits(bad, "error"), grepl("identities", conditionMessage(bad)))
jsonlite::write_json(list(prediction = prediction, metrics = metrics,
                          refused = "identities"), "r.json", digits = 17, auto_unbox = TRUE)
