#' Predict from a fitted densemlp model
#'
#' @param object A fitted `densemlp` object.
#' @param newdata New predictor data, in the same representation used to fit.
#' @param type `"response"` (regression: unscaled prediction; binary:
#'   predicted probability of the second factor level; count: predicted
#'   mean; survival: a risk score, higher = riskier: the network output
#'   for `loss = "cox"`, `"rank"`, `"cindex"` and `"aft"`, and minus the restricted mean survival time up to
#'   the last grid time (area under the predicted survival curve) for
#'   `loss = "brier"` and `"survacc"`), `"class"`
#'   (classification only: predicted factor label), `"prob"`
#'   (classification only: a matrix of class probabilities), or
#'   `"survival"` (survival only: a matrix of survival probabilities, one row
#'   per subject and one column per time). For `loss = "cox"` the curve is
#'   \eqn{S(t \mid x) = \exp\{-H_0(t) e^{\eta(x)}\}}, with the Breslow
#'   estimate of \eqn{H_0} stored at fit time from the training risk scores.
#'   For `loss = "brier"` and `"survacc"` it is the discrete-time step curve
#'   on the `n_bins` grid. Not available for the other losses. Ensembles average the members' curves.
#' @param offset Offset for `newdata`, in the same form as in [densemlp()].
#'   `NULL` (default) uses zero. Supply it whenever the model was fitted
#'   with an offset.
#' @param groups Grouping factor(s) for `newdata`, in the same form as in
#'   [densemlp()]. Levels not seen in training, and every row when `groups`
#'   is `NULL`, get a zero intercept (a population-level prediction).
#' @param times For `type = "survival"`: times at which to evaluate the curve.
#'   `NULL` (default) uses the distinct training event times for `loss =
#'   "cox"` and the `n_bins` grid for `loss = "brier"`. Required for a Brier
#'   ensemble, whose members may use different grids.
#' @param ... Unused.
#' @return A numeric vector (`"response"`), a factor (`"class"`), or a
#'   matrix (`"prob"` or `"survival"`).
#' @export
predict.densemlp <- function(object, newdata, type = c("response", "class", "prob", "survival"),
                             offset = NULL, groups = NULL, times = NULL, ...) {
  type <- match.arg(type)
  if (identical(type, "survival") && object$task_code != 3L) {
    stop("`type = \"survival\"` is only defined for `task = \"survival\"`.", call. = FALSE)
  }
  if (identical(type, "survival") && object$loss %in% c("rank", "cindex", "aft")) {
    stop("`type = \"survival\"` is not available for `loss = \"", object$loss, "\"` (risk score only).", call. = FALSE)
  }
  if (!is.null(object$members)) {
    if (object$task_code %in% c(0L, 4L)) {
      if (type != "response") stop("`type` must be \"response\" for regression and count.", call. = FALSE)
      predictions <- lapply(object$members, stats::predict, newdata = newdata, offset = offset, groups = groups, type = "response")
      return(Reduce(`+`, predictions) / length(predictions))
    }
    if (object$task_code == 3L) {
      if (type == "survival") {
        if (is.null(times)) {
          if (!identical(object$loss, "cox")) {
            stop("A discrete-time (Brier or SurvAcc loss) ensemble needs `times` (members may use different grids).", call. = FALSE)
          }
          times <- sort(unique(unlist(lapply(object$members, function(m) m$baseline$time))))
        }
        curves <- lapply(object$members, stats::predict, newdata = newdata, offset = offset, groups = groups,
                         type = "survival", times = times)
        return(Reduce(`+`, curves) / length(curves))
      }
      predictions <- lapply(object$members, stats::predict, newdata = newdata, offset = offset, groups = groups, type = "response")
      return(Reduce(`+`, predictions) / length(predictions))
    }
    if (object$task_code == 1L) {
      probabilities <- lapply(object$members, stats::predict, newdata = newdata, offset = offset, groups = groups, type = "response")
      prob1 <- Reduce(`+`, probabilities) / length(probabilities)
      prob_mat <- cbind(1 - prob1, prob1)
      colnames(prob_mat) <- object$levels
      if (type == "prob") return(prob_mat)
      if (type == "response") return(prob1)
      return(factor(object$levels[ifelse(prob1 >= 0.5, 2L, 1L)], levels = object$levels))
    }
    if (type == "response") {
      stop("`type = \"response\"` is not defined for multiclass; use \"class\" or \"prob\".", call. = FALSE)
    }
    probabilities <- lapply(object$members, stats::predict, newdata = newdata, offset = offset, groups = groups, type = "prob")
    prob_mat <- Reduce(`+`, probabilities) / length(probabilities)
    if (type == "prob") return(prob_mat)
    return(factor(object$levels[max.col(prob_mat, ties.method = "first")], levels = object$levels))
  }

  xmat <- densemlp_apply_blueprint(object$blueprint, newdata)
  residual_weights <- object$residual_weights
  residual_biases <- object$residual_biases
  if (is.null(residual_weights)) {
    residual_weights <- lapply(object$gamma, function(x) matrix(numeric(), 0, 0))
    residual_biases <- lapply(object$gamma, function(x) numeric())
  }
  gate_weights <- object$gate_weights
  gate_biases <- object$gate_biases
  if (is.null(gate_weights)) {
    gate_weights <- lapply(object$gamma, function(x) matrix(numeric(), 0, 0))
    gate_biases <- lapply(object$gamma, function(x) numeric())
  }
  interaction_weights <- object$interaction_weights
  interaction_biases <- object$interaction_biases
  if (is.null(interaction_weights)) {
    interaction_weights <- numeric()
    interaction_biases <- numeric()
  }
  proj_weights <- object$proj_weights
  proj_biases <- object$proj_biases
  if (is.null(proj_weights)) {
    proj_weights <- matrix(numeric(), 0, 0)
    proj_biases <- numeric()
  }
  n_new <- nrow(xmat)
  output_dim <- ncol(object$weights[[length(object$weights)]])
  offset_mat <- matrix(numeric(), 0, 0)
  if (!is.null(offset)) {
    offset_mat <- densemlp_offset_matrix(offset, n_new, output_dim, expand = object$task_code == 3L)
    if (object$task_code == 0L) offset_mat <- offset_mat / object$y_scale
  }
  group_weights <- if (is.null(object$group_weights)) list() else unname(object$group_weights)
  group_codes <- densemlp_group_codes(object, groups, n_new)
  batch_norm <- if (is.null(object$batch_norm)) TRUE else isTRUE(object$batch_norm)
  input_projection <- if (is.null(object$input_projection)) 0L else as.integer(object$input_projection)
  predict_raw <- function(x, weights, biases) densemlp_predict_cpp(
    x, weights, biases,
    object$gamma, object$beta, object$running_mean, object$running_var,
    residual_weights, residual_biases,
    gate_weights, gate_biases, interaction_weights, interaction_biases,
    proj_weights, proj_biases,
    object$task_code, isTRUE(object$residual), isTRUE(object$gated),
    isTRUE(object$interaction), batch_norm, input_projection,
    offset_mat, group_weights, group_codes
  )

  if (is.null(object$shared_heads)) {
    raw <- predict_raw(xmat, object$weights, object$biases)
  } else {
    weights <- object$weights
    biases <- object$biases
    last <- length(weights)
    members <- ncol(object$shared_modulation)
    for (m in seq_len(members)) {
      weights[[last]] <- matrix(object$shared_heads[, , m], nrow = nrow(weights[[last]]))
      biases[[last]] <- object$shared_biases[, m]
      member <- predict_raw(sweep(xmat, 2L, object$shared_modulation[, m], "*"), weights, biases)
      raw <- if (m == 1L) member else raw + member
    }
    raw <- raw / members
  }

  if (object$task_code == 0L) {
    if (type != "response") stop("`type` must be \"response\" for regression.", call. = FALSE)
    return(as.numeric(raw[, 1]) * object$y_scale + object$y_center)
  }

  if (object$task_code == 4L) {
    if (type != "response") stop("`type` must be \"response\" for count.", call. = FALSE)
    return(as.numeric(raw[, 1]))
  }

  if (object$task_code == 3L) {
    if (object$loss %in% c("cox", "rank", "cindex", "aft")) {
      if (type == "survival") {
        if (is.null(times)) times <- object$baseline$time
        surv <- densemlp_cox_survival(object$baseline, as.numeric(raw[, 1]), times)
        colnames(surv) <- sprintf("t=%.4g", times)
        return(surv)
      }
      if (type != "response") stop("`type` must be \"response\" or \"survival\" for a Cox-loss survival model.", call. = FALSE)
      return(as.numeric(raw[, 1]))
    }
    # Brier-loss discrete-time head: `raw` holds per-bin hazard logits;
    # sigmoid + cumulative product gives the (monotonically non-increasing)
    # survival curve S(t_k | x).
    hazard <- 1 / (1 + exp(-raw))
    surv <- t(apply(1 - hazard, 1, cumprod))
    colnames(surv) <- sprintf("t=%.4g", object$survival_breaks)
    if (type == "survival") {
      if (is.null(times)) return(surv)
      surv <- cbind(1, surv)[, findInterval(times, object$survival_breaks) + 1L, drop = FALSE]
      colnames(surv) <- sprintf("t=%.4g", times)
      return(surv)
    }
    if (type != "response") stop("`type` must be \"response\" or \"survival\" for a Brier-loss survival model.", call. = FALSE)
    # Risk score: minus the restricted mean survival time up to the last
    # grid time, i.e. the area under the predicted step curve. Using only the
    # last bin (S near 0, driven by large IPCW weights) gave a poor ranking.
    breaks <- object$survival_breaks
    widths <- diff(c(0, breaks))
    s_left <- cbind(1, surv[, -ncol(surv), drop = FALSE])
    return(-as.numeric(s_left %*% widths))
  }

  if (object$task_code == 1L) {
    prob1 <- as.numeric(raw[, 1])
    prob_mat <- cbind(1 - prob1, prob1)
    colnames(prob_mat) <- object$levels
    if (type == "prob") return(prob_mat)
    if (type == "response") return(prob1)
    return(factor(object$levels[ifelse(prob1 >= 0.5, 2L, 1L)], levels = object$levels))
  }

  prob_mat <- raw
  colnames(prob_mat) <- object$levels
  if (type == "prob") return(prob_mat)
  if (type == "response") stop("`type = \"response\"` is not defined for multiclass; use \"class\" or \"prob\".", call. = FALSE)
  factor(object$levels[max.col(prob_mat, ties.method = "first")], levels = object$levels)
}

#' @rdname densemlp
#' @param x A `densemlp` object.
#' @param ... Unused.
#' @export
print.densemlp <- function(x, ...) {
  cat("<densemlp>\n", sep = "")
  cat("  task: ", x$task, "\n", sep = "")
  if (identical(x$task, "survival")) {
    cat("  survival loss: ", if (is.null(x$loss)) "cox" else x$loss, "\n", sep = "")
  }
  cat("  hidden_units: ", if (length(x$hidden_units)) paste(x$hidden_units, collapse = "-") else "none (linear)", "\n", sep = "")
  cat("  ensemble: ", if (is.null(x$ensemble)) 1L else x$ensemble, "\n", sep = "")
  cat("  batch_norm: ", if (is.null(x$batch_norm)) TRUE else isTRUE(x$batch_norm), "\n", sep = "")
  cat("  input_projection: ", if (is.null(x$input_projection)) "none" else x$input_projection, "\n", sep = "")
  cat("  residual: ", isTRUE(x$residual), "\n", sep = "")
  cat("  gated: ", isTRUE(x$gated), "\n", sep = "")
  cat("  interaction: ", isTRUE(x$interaction), "\n", sep = "")
  cat("  dropout: ", if (length(x$dropout)) paste(x$dropout, collapse = "-") else 0, "\n", sep = "")
  cat("  EMA decay: ", if (is.null(x$ema_decay)) 0 else x$ema_decay, "\n", sep = "")
  cat("  lr schedule: ", if (is.null(x$lr_schedule)) "none" else x$lr_schedule, "\n", sep = "")
  if (!is.null(x$members)) {
    cat("  epochs run: ", paste(x$epochs_run, collapse = ", "), " (members)\n", sep = "")
    return(invisible(x))
  }
  cat("  epochs run: ", x$epochs_run, if (x$epochs_run < x$epochs) " (early stopped)" else "", "\n", sep = "")
  cat("  best epoch: ", x$best_epoch, "\n", sep = "")
  cat("  final train loss: ", utils::tail(x$train_history, 1), "\n", sep = "")
  if (isTRUE(x$validation > 0)) cat("  final valid loss: ", utils::tail(x$valid_history, 1), "\n", sep = "")
  invisible(x)
}
