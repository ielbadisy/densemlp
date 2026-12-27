# Run with Rscript biobench.R <DenseMLP library path> <control|candidate>.
# Install the unchanged and candidate packages into separate R libraries.
# Use BioBench 0.4.1 to reproduce the confirmation dataset snapshot.
args <- commandArgs(TRUE)

score <- function(d, target, task, seed, config, drop = character()) {
  y <- if (task == "survival") survival::Surv(d[[target[1]]], d[[target[2]]]) else d[[target]]
  if (task == "binary") y <- factor(y)
  x <- d[setdiff(names(d), c(target, drop))]
  set.seed(seed)
  strata <- if (task == "binary") y else if (task == "survival") y[, 2L] else rep(1L, nrow(x))
  test <- sort(unlist(lapply(split(seq_len(nrow(x)), strata), function(rows) {
    rows[sample.int(length(rows), max(1L, floor(0.2 * length(rows))))]
  })))
  slice <- function(i) if (task == "survival") y[i, , drop = FALSE] else y[i]
  train <- setdiff(seq_len(nrow(x)), test)
  estimator <- if (identical(config, list(blend = TRUE))) densemlp_blend else densemlp
  if (identical(config, list(blend = TRUE))) config <- list()
  fit_time <- system.time(fit <- do.call(estimator, c(list(x = x[train, , drop = FALSE],
    y = slice(train), task = task, seed = seed), config)))[["elapsed"]]
  xx <- x[test, , drop = FALSE]
  p <- predict(fit, xx, type = if (task == "binary") "prob" else "response")
  latency <- system.time(for (i in seq_len(30L)) predict(fit, xx))[["elapsed"]] / 30
  loss <- switch(task, regression = sqrt(mean((p - slice(test))^2)),
    binary = -mean(log(pmax(1e-15, p[cbind(seq_along(test), match(as.character(y[test]), colnames(p)))]))),
    survival = 1 - survival::concordance(slice(test) ~ as.numeric(p), reverse = TRUE)$concordance)
  c(loss = loss, fit_seconds = fit_time, predict_seconds = latency, model_bytes = length(serialize(fit, NULL)))
}
datasets <- list(
  pima2 = list(d = biobench::pima2, target = "diabetes", task = "binary"),
  breastcancer = list(d = biobench::breastcancer, target = "Class", task = "binary", drop = "Id"),
  birthwt = list(d = biobench::birthwt, target = "bwt", task = "regression", drop = "low"),
  gbsg2 = list(d = biobench::gbsg2, target = c("time", "cens"), task = "survival"))
stopifnot(length(args) == 2L, args[2] %in% c("control", "candidate"))
library(densemlp, lib.loc = args[1])
configs <- if (args[2] == "control") {
  list(current_default = list(), current_ensemble = list(ensemble = 4L))
} else {
  list(candidate = list(blend = TRUE))
}
datasets <- c(datasets, list(
  glow500 = list(d = biobench::glow500, target = "fracture", task = "binary",
                 drop = c("sub_id", "site_id", "phy_id")),
  anorexia = list(d = biobench::anorexia, target = "Postwt", task = "regression"),
  veteran = list(d = biobench::veteran, target = c("time", "status"), task = "survival")))
seeds <- c(179209L, 197221L, 221227L, 251251L, 283303L)
for (name in names(datasets)) {
  for (seed in seeds) {
    for (config in names(configs)) {
      result <- do.call(score, c(datasets[[name]], list(seed = seed, config = configs[[config]])))
      cat(paste(c(name, seed, config, result), collapse = intToUtf8(9)), intToUtf8(10), sep = "")
    }
  }
}
