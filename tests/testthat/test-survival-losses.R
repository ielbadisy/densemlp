CODE <- c(cox = 0L, brier = 1L, rank = 2L, cindex = 3L, aft = 4L, survacc = 5L)
set.seed(1); n <- 40
tt <- sample(1:15, n, TRUE); ev <- rbinom(n, 1, 0.6); w <- sample(1:3, n, TRUE)
br <- c(3, 6, 10); km <- densemlp_censoring_km(tt, ev, br, NULL)
arg <- function(l, i = seq_len(n)) if (l %in% c("brier", "survacc"))
  list(Z = matrix(sin(1:(3 * n)), n)[i, ], Y = cbind(tt, ev, km$at_time)[i, ]) else
  list(Z = matrix(sin(1:n), n)[i, , drop = FALSE], Y = cbind(if (l == "aft") log(tt) - 1 else tt, ev)[i, ])
sl <- function(Z, Y, w, l) densemlp_survloss_cpp(Z, Y, w, CODE[[l]], br, km$grid)

test_that("survival loss gradients match finite differences", {
  for (l in names(CODE)) {
    a <- arg(l)
    num <- vapply(seq_along(a$Z), function(k) {
      h <- replace(0 * a$Z, k, 1e-5)
      (sl(a$Z + h, a$Y, w, l)$loss - sl(a$Z - h, a$Y, w, l)$loss) / 2e-5
    }, 0)
    expect_equal(as.numeric(sl(a$Z, a$Y, w, l)$grad), num, tolerance = 1e-6, info = l)
  }
})

test_that("the new losses equal their definitions and integer weights equal repeated rows", {
  k <- rep(seq_len(n), w)
  for (l in names(CODE)) {
    if (l %in% c("cox", "rank", "cindex")) next # cox: tied times; pairs: checked below
    a <- arg(l); b <- arg(l, k)
    expect_equal(sl(a$Z, a$Y, w, l)$loss, sl(b$Z, b$Y, rep(1, length(k)), l)$loss, tolerance = 1e-10, info = l)
  }
  s <- sin(1:n)
  ok <- outer(1:n, 1:n, function(i, j) ev[i] == 1 & (tt[i] < tt[j] | (tt[i] == tt[j] & ev[j] == 0)))
  W <- outer(w, w) * ok; D <- outer(-s, s, "+")
  a <- arg("rank")
  expect_equal(sl(a$Z, a$Y, w, "rank")$loss, sum(W * log1p(exp(D))) / sum(W), tolerance = 1e-12)
  expect_equal(sl(a$Z, a$Y, w, "cindex")$loss, sum(W * plogis(D)) / sum(W), tolerance = 1e-12)
  expect_equal(1 - sl(1e7 * a$Z, a$Y, w, "cindex")$loss, concordance_index(tt, ev, s, w), tolerance = 1e-10)
  a <- arg("survacc"); S <- t(apply(1 - plogis(a$Z), 1, cumprod)); r <- sqrt(S^2 + (1 - S)^2)
  L <- sapply(1:3, function(j) sum(w * ifelse(tt > br[j], (1 - S[, j] / r[, j]) / km$grid[j],
    ifelse(ev == 1, (1 - (1 - S[, j]) / r[, j]) / km$at_time, 0))) / sum(w))
  expect_equal(sl(a$Z, a$Y, w, "survacc")$loss, mean(L), tolerance = 1e-10)
})

test_that("a linear aft fit agrees with survreg and every loss ranks held-out subjects", {
  skip_if_not_installed("survival")
  set.seed(2); m <- 600
  x <- data.frame(a = rnorm(m), b = rnorm(m), c = rnorm(m))
  e <- exp(1 - x$a + 0.5 * x$b + rlogis(m, scale = 0.7)); u <- rexp(m, 0.1)
  y <- survival::Surv(pmin(e, u), as.integer(e <= u)); i <- 1:400
  ref <- survival::survreg(y ~ 1, dist = "loglogistic")
  expect_equal(densemlp_aft_logtime(y[, 1], y[, 2]), unname((log(y[, 1]) - coef(ref)) / ref$scale), tolerance = 1e-4)
  f <- densemlp(x, y, task = "survival", loss = "aft", hidden_units = integer(0), epochs = 2000, batch_size = 10000L,
                validation = 0, lr = 1e-2, batch_norm = FALSE)
  sr <- survival::survreg(y ~ a + b + c, x, dist = "loglogistic", scale = ref$scale)
  p <- -predict(f, x); q <- (predict(sr, type = "lp") - coef(ref)) / ref$scale
  expect_equal(unname(p), unname(q), tolerance = 1e-3)
  for (l in names(CODE)) {
    f <- densemlp(x[i, ], y[i], task = "survival", loss = l, epochs = 60, batch_size = 128L, lr = 5e-3, ensemble = 2L)
    p <- predict(f, x[-i, ])
    expect_gt(concordance_index(y[-i, 1], y[-i, 2], p), 0.7)
    if (l %in% c("rank", "cindex", "aft")) expect_error(predict(f, x[-i, ], type = "survival"), "risk score only")
  }
})

test_that("aft scaling uses the training rows only", {
  i <- 1:30; a <- densemlp_aft_logtime(tt, ev, w, i)
  expect_equal(a[i], densemlp_aft_logtime(tt[i], ev[i], w[i]), tolerance = 1e-8)
  expect_equal(densemlp_aft_logtime(replace(tt, 31:40, 500), ev, w, i)[i], a[i])
})

test_that("every survival loss trains with shared members", {
  set.seed(3); m <- 400; x <- data.frame(a = rnorm(m), b = rnorm(m)); e <- rexp(m, exp(x$a)); u <- rexp(m, 0.3)
  y <- cbind(pmin(e, u), as.integer(e <= u))
  for (l in names(CODE)) {
    f <- densemlp(x, y, task = "survival", loss = l, epochs = 40, batch_size = 128L, lr = 5e-3, shared_members = 3L)
    expect_gt(concordance_index(y[, 1], y[, 2], predict(f, x)), 0.7, label = l)
  }
})
