# every advanced option must change the fit and give finite, useful risk scores under every survival loss
test_that("all network options work with all survival losses", {
  set.seed(5); n <- 300
  x <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n)); site <- factor(sample(letters[1:4], n, TRUE))
  e <- rexp(n, exp(x$a - 0.7 * x$b)); u <- rexp(n, 0.3); y <- cbind(time = pmin(e, u), event = as.integer(e <= u))
  OPT <- list(residual = list(residual = TRUE), gated = list(gated = TRUE), dropout = list(dropout = 0.2),
    no_bn = list(batch_norm = FALSE), projection = list(input_projection = 4L), interaction = list(interaction = TRUE),
    ema = list(ema_decay = 0.9), cosine = list(lr_schedule = "cosine", validation = 0), step = list(lr_schedule = "step", validation = 0),
    decay = list(weight_decay = 0.05), weights = list(weights = runif(n, 0.2, 2)), ensemble = list(ensemble = 2L),
    deep = list(hidden_units = c(8, 8, 4)), no_stop = list(validation = 0),
    groups = list(groups = site, group_penalty = 0.1), offset = list(offset = 0.5 * x$c))
  for (l in c("cox", "brier", "rank", "cindex", "aft", "survacc")) {
    fit <- function(o) do.call(densemlp, utils::modifyList(list(x = x, y = y, task = "survival", loss = l,
      hidden_units = c(8, 8), epochs = 25L, batch_size = 100L, lr = 0.01, n_bins = 5L), o))
    p0 <- predict(fit(list()), x)
    # compared without validation: the best epoch may precede the first learning-rate step
    p1 <- predict(fit(list(validation = 0)), x)
    for (k in names(OPT)) {
      o <- OPT[[k]]
      p <- predict(fit(o), x, offset = o$offset, groups = o$groups)
      expect_true(all(is.finite(p)), info = paste(l, k))
      expect_false(isTRUE(all.equal(p, if (k %in% c("cosine", "step")) p1 else p0)), info = paste(l, k))
      expect_gt(concordance_index(y[, 1], y[, 2], p), 0.6)
    }
  }
})

test_that("offset and group intercepts match their survival models", {
  set.seed(6); n <- 2000
  x <- data.frame(a = rnorm(n)); off <- rnorm(n); g <- rep(c("u", "v"), n / 2)
  e <- rexp(n, exp(0.8 * x$a + off + 1.2 * (g == "v"))); y <- cbind(pmin(e, 2), as.integer(e <= 2))
  f <- densemlp(x, y, task = "survival", offset = off, groups = g, hidden_units = integer(0), validation = 0,
                batch_size = n, epochs = 1500L, lr = 0.01, lr_schedule = "cosine")
  cf <- coef(survival::coxph(survival::Surv(y[, 1], y[, 2]) ~ x$a + (g == "v") + offset(off)))
  expect_equal(unname(diff(groupeffects(f)$group)), unname(cf[2]), tolerance = 0.01)
  p <- predict(f, data.frame(a = c(0, 1)))
  expect_equal(diff(p), unname(cf[1]), tolerance = 0.01)
  b <- densemlp(x, y, task = "survival", loss = "brier", offset = off, groups = g, n_bins = 5L, epochs = 5L)
  expect_equal(dim(groupeffects(b)$group), c(2L, length(b$survival_breaks)))
})

test_that("tuning and cross-validation reach every survival loss", {
  set.seed(7); n <- 200; x <- data.frame(a = rnorm(n), b = rnorm(n)); g <- rep(1:4, n / 4)
  y <- cbind(rexp(n, exp(x$a)), rbinom(n, 1, 0.8))
  for (l in c("cox", "brier", "rank", "cindex", "aft", "survacc")) {
    tn <- tunedensemlp(x, y, task = "survival", loss = l, epochs = 10L, repeats = 1L, ensemble = 2L, groups = g,
                       grid = list(weight_decay = c(0, 0.1), input_projection = list(NULL, 2L)))
    expect_equal(nrow(tn$results), 4L)
    expect_identical(c(tn$best_fit$loss, tn$best_fit$ensemble), c(l, "2"))
    cv <- cvdensemlp(x, y, task = "survival", loss = l, epochs = 10L, folds = 2L, groups = g, offset = x$b)
    expect_true(all(is.finite(cv$summary$mean)))
  }
})

test_that("a linear network can be ensembled", {
  set.seed(8); x <- data.frame(a = rnorm(100))
  f <- densemlp(x, x$a + rnorm(100), hidden_units = integer(0), ensemble = 2L, epochs = 5L)
  expect_length(f$members, 2L)
})
