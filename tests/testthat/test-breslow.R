sim <- function(n, seed) {
  set.seed(seed)
  d <- data.frame(x1 = rnorm(n), x2 = rbinom(n, 1, 0.4))
  tt <- rexp(n, 0.2 * exp(0.6 * d$x1 + 0.5 * d$x2)); cc <- runif(n, 0, 8)
  d$time <- round(pmin(tt, cc), 1) + 0.1   # rounding creates ties
  d$status <- as.integer(tt <= cc)
  d
}

# reference H0 at lp = 0 (basehaz() re-centres an offset-only model at the mean offset)
h0 <- function(ref, times) -log(summary(survival::survfit(ref, newdata = data.frame(lp = 0)), times = times)$surv)

test_that("Cox-loss baseline equals the survival package Breslow estimate with the fitted risk score as offset", {
  d <- sim(300, 1)
  f <- densemlp(survival::Surv(time, status) ~ x1 + x2, data = d, epochs = 20L)
  lp <- predict(f, d[c("x1", "x2")])
  ref <- survival::coxph(survival::Surv(time, status) ~ offset(lp), data = d, ties = "breslow")
  expect_equal(f$baseline$cumhaz * exp(-f$baseline$center), h0(ref, f$baseline$time), tolerance = 1e-10)
  S <- predict(f, d[1:5, c("x1", "x2")], type = "survival", times = c(0.05, 1, 3, 100))
  expect_equal(unname(S[, 2:3]), exp(-outer(exp(lp[1:5]), h0(ref, c(1, 3)))), tolerance = 1e-10)
  expect_equal(unname(S[, 1]), rep(1, 5))
  expect_equal(dim(predict(f, d[1:5, c("x1", "x2")], type = "survival")), c(5L, length(f$baseline$time)))
})

test_that("case weights enter the Breslow estimator", {
  d <- sim(200, 2); w <- runif(200, 0.5, 2)
  f <- densemlp(survival::Surv(time, status) ~ x1 + x2, data = d, epochs = 10L, weights = w)
  lp <- predict(f, d[c("x1", "x2")])
  ref <- survival::coxph(survival::Surv(time, status) ~ offset(lp), data = d, weights = w, ties = "breslow")
  expect_equal(f$baseline$cumhaz * exp(-f$baseline$center), h0(ref, f$baseline$time), tolerance = 1e-10)
})

test_that("survival curves for ensembles and Brier fits at requested times", {
  d <- sim(200, 3); nd <- d[1:4, c("x1", "x2")]
  e <- densemlp(survival::Surv(time, status) ~ x1 + x2, data = d, epochs = 10L, ensemble = 2L)
  S <- predict(e, nd, type = "survival", times = 1:5)
  expect_equal(S, (predict(e$members[[1]], nd, type = "survival", times = 1:5) +
                   predict(e$members[[2]], nd, type = "survival", times = 1:5)) / 2)
  expect_true(all(diff(t(S)) <= 0))
  b <- densemlp(survival::Surv(time, status) ~ x1 + x2, data = d, loss = "brier", n_bins = 5L, epochs = 10L)
  full <- predict(b, nd, type = "survival"); br <- b$survival_breaks
  expect_equal(unname(predict(b, nd, type = "survival", times = c(0, br[2], br[2] + 1e-8))),
               unname(cbind(1, full[, 2], full[, 2])))
  eb <- densemlp(survival::Surv(time, status) ~ x1 + x2, data = d, loss = "brier", epochs = 5L, ensemble = 2L)
  expect_error(predict(eb, nd, type = "survival"), "needs `times`")
  expect_equal(dim(predict(eb, nd, type = "survival", times = 1:3)), c(4L, 3L))
})
