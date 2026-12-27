# Fit the BioBench-selected blend through the standard densemlp API.
densemlp_blend <- function(x, y, task = "auto", seed = 1L) {
  shared <- densemlp(x, y, task = task, seed = seed, shared_members = 4L,
                     hidden_units = c(64L, 32L), lr = 0.002, dropout = 0.1)
  linear <- densemlp(x, y, task = task, seed = seed,
                     hidden_units = integer(), lr = 0.01, epochs = 200L)
  scales <- c(shared = 1, linear = 1)
  if (identical(shared$task, "survival")) {
    scales <- vapply(list(shared = shared, linear = linear), function(fit) {
      value <- stats::sd(stats::predict(fit, x))
      if (is.finite(value)) max(1e-8, value) else 1
    }, numeric(1))
  }
  structure(list(shared = shared, linear = linear, scales = scales,
                 task = shared$task), class = "densemlp_blend")
}

predict.densemlp_blend <- function(object, newdata, type = c("response", "prob", "class"), ...) {
  type <- match.arg(type)
  classification <- object$task %in% c("binary", "multiclass")
  member_type <- if (classification) "prob" else type
  deep <- stats::predict(object$shared, newdata, type = member_type, ...)
  linear <- stats::predict(object$linear, newdata, type = member_type, ...)
  out <- 0.25 * deep / object$scales[[1L]] + 0.75 * linear / object$scales[[2L]]
  if (classification && type == "response") {
    if (object$task == "binary") return(as.numeric(out[, 2L]))
    stop("Multiclass predictions require type = class or prob.", call. = FALSE)
  }
  if (classification && type == "class") {
    out <- factor(colnames(out)[max.col(out, ties.method = "first")], levels = colnames(out))
  }
  out
}
