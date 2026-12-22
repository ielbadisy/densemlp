#' Tune a densemlp model over a hyperparameter grid
#'
#' Fits [densemlp()] for every combination in `grid` (each repeated `repeats`
#' times with successive seeds), ranks candidates by their best internal
#' validation loss, and optionally refits the best configuration on the
#' full data.
#'
#' @param x Predictor data.frame or matrix.
#' @param y Outcome vector.
#' @param task `"auto"` infers the task from `y`, as in [densemlp()].
#' @param grid A named list of candidate values. Supported names:
#'   `hidden_units` (a list of integer vectors), `dropout` (a list of
#'   numeric vectors, recycled to `hidden_units` length), `residual`,
#'   `gated`, `ema_decay`, `lr_schedule`, `epochs`, `batch_size`, `lr`,
#'   `weight_decay`, `batch_norm`, `input_projection` (a list of integers or
#'   `NULL`) and `group_penalty` (a list).
#'   Any name omitted falls back to a single-value default. `interaction`
#'   is intentionally not tunable here: it is numerically unstable on
#'   small/wide data (see package NEWS).
#' @param validation Validation fraction used for every candidate fit.
#' @param seed Base random seed.
#' @param repeats Number of repeated seeds per candidate.
#' @param ncores Number of cores used to fit candidates in parallel (see
#'   [densemlp()]'s `ncores`).
#' @param verbose Print per-candidate progress.
#' @param refit Refit the best configuration on the supplied data.
#' @param weights Optional non-negative case weights, one per row, passed to
#'   every [densemlp()] fit; candidates are then ranked by the weighted
#'   validation loss.
#' @param ... Other [densemlp()] arguments, held fixed for every candidate,
#'   for example the survival `loss`, `n_bins`, `offset`, `groups`,
#'   `patience` or `interaction`. Losses are on different scales, so tune one
#'   loss per call. `ensemble` applies to the refit only: candidates are
#'   compared as single networks.
#'
#' @return A list of class `densemlp_tuned` with `results` (one row per
#'   candidate, ranked best first by mean validation loss), `best_config`,
#'   and, when `refit = TRUE`, `best_fit`.
#' @examples
#' set.seed(1)
#' x <- data.frame(a = rnorm(80), b = rnorm(80))
#' y <- x$a - 0.5 * x$b + rnorm(80, sd = 0.1)
#' tuned <- tunedensemlp(
#'   x, y, repeats = 1,
#'   grid = list(hidden_units = list(c(8), c(16, 8)), epochs = c(20))
#' )
#' tuned$best_config
#' @export
tunedensemlp <- function(x, y, task = c("auto", "regression", "binary", "multiclass", "survival", "count"),
                       grid = NULL, validation = 0.2, seed = 1L, repeats = 3L,
                       ncores = 1L, verbose = FALSE, refit = TRUE, weights = NULL, ...) {
  task <- match.arg(task)
  repeats <- as.integer(repeats)
  if (length(repeats) != 1L || is.na(repeats) || repeats < 1L) {
    stop("`repeats` must be a positive integer.", call. = FALSE)
  }

  # list-valued entries hold one vector (or NULL) per candidate value
  defaults <- list(
    hidden_units = list(c(32, 16)), dropout = list(0), residual = FALSE, gated = FALSE,
    ema_decay = 0, lr_schedule = "none", epochs = 100L, batch_size = 32L, lr = 1e-3,
    weight_decay = 0, batch_norm = TRUE, input_projection = list(NULL), group_penalty = list(0)
  )
  listed <- names(defaults)[vapply(defaults, is.list, logical(1))]
  fixed <- list(...)
  for (nm in intersect(names(fixed), names(defaults))) {
    defaults[[nm]] <- if (nm %in% listed) list(fixed[[nm]]) else fixed[[nm]]
  }
  fixed <- fixed[setdiff(names(fixed), names(defaults))]
  if (!is.null(grid)) {
    if (is.null(names(grid)) || any(names(grid) == "")) {
      stop("`grid` must be a named list.", call. = FALSE)
    }
    unknown <- setdiff(names(grid), names(defaults))
    if (length(unknown) > 0L) {
      stop(sprintf("Unsupported `grid` name(s): %s.", paste(unknown, collapse = ", ")), call. = FALSE)
    }
    for (nm in names(grid)) defaults[[nm]] <- grid[[nm]]
  }

  index <- expand.grid(lapply(defaults, seq_along), KEEP.OUT.ATTRS = FALSE)
  config <- function(i) stats::setNames(lapply(names(defaults), function(nm) defaults[[nm]][[index[i, nm]]]), names(defaults))
  label <- function(v) if (length(v) == 1L) v else paste(v, collapse = "-")
  fit_one <- function(cfg, seed, fixed) {
    do.call(function(...) densemlp(x = x, y = y, task = task, validation = validation, seed = seed,
                                   verbose = FALSE, weights = weights, ...), c(cfg, fixed))
  }
  # candidates are single networks: an ensemble has no validation loss of its own
  single <- fixed[setdiff(names(fixed), c("ensemble", "ensemble_bootstrap"))]

  fit_candidate <- function(i) {
    cfg <- config(i)
    rep_scores <- vapply(seq_len(repeats), function(rep_idx) {
      fit <- fit_one(cfg, seed + (i - 1L) * repeats + rep_idx - 1L, single)
      fit$valid_history[fit$best_epoch]
    }, numeric(1))
    if (isTRUE(verbose)) {
      message(sprintf("Candidate %d/%d: valid_loss = %.4f (+/- %.4f)",
                       i, nrow(index), mean(rep_scores), stats::sd(rep_scores)))
    }
    lab <- lapply(cfg, label)
    lab[listed] <- lapply(cfg[listed], function(v) if (is.null(v)) "none" else paste(v, collapse = "-"))
    data.frame(lab, score = mean(rep_scores), score_sd = stats::sd(rep_scores), repeats = repeats,
               stringsAsFactors = FALSE)
  }

  results <- densemlp_parallel_lapply(seq_len(nrow(index)), fit_candidate, ncores)
  results_df <- do.call(rbind, results)
  ord <- order(results_df$score)
  results_df <- results_df[ord, , drop = FALSE]
  rownames(results_df) <- NULL
  best_row <- results_df[1, , drop = FALSE]
  best_fit <- if (isTRUE(refit)) fit_one(config(ord[1L]), seed, fixed) else NULL

  structure(
    list(results = results_df, best_config = best_row, best_fit = best_fit, metric = "valid_loss"),
    class = "densemlp_tuned"
  )
}

#' @export
print.densemlp_tuned <- function(x, ...) {
  cat("densemlp hyperparameter tuning (ranked by valid_loss, lower is better)\n\n")
  print(utils::head(x$results, 5), row.names = FALSE)
  cat("\nBest config:\n")
  print(x$best_config, row.names = FALSE)
  invisible(x)
}
