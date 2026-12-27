test_that("validation rows do not determine numeric encoding or outcome scaling", {
  x <- data.frame(a = c(1:10, 1000, NA))
  y <- c(1:10, 1000, 2000)
  fit <- densemlp(x, y, validation = 11:12, numeric_bins = 4L,
                  missing_indicators = TRUE, epochs = 3L)
  expect_equal(fit$y_center, mean(1:10))
  expect_equal(range(fit$blueprint$numeric$a$knots), c(1, 10))
  expect_false(fit$blueprint$numeric$a$has_missing)
})

test_that("shared ensembles preserve predictions through serialization", {
  x <- iris[1:4]
  fit <- densemlp(x, iris$Species, shared_members = 3L, epochs = 5L,
                  ema_decay = 0.9, numeric_bins = 3L)
  p <- predict(fit, x, type = "prob")
  expect_equal(dim(p), c(150L, 3L))
  expect_equal(unname(rowSums(p)), rep(1, 150L))
  expect_equal(predict(unserialize(serialize(fit, NULL)), x, type = "prob"), p)
  expect_true(any(abs(abs(fit$shared_modulation) - 1) > 1e-6))
})

test_that("the blend follows DenseMLP binary prediction conventions", {
  d <- iris[1:100, ]
  m <- densemlp_blend(d[1:4], droplevels(d$Species))
  p <- predict(m, d[1:5, 1:4], type = "prob")
  expect_equal(predict(m, d[1:5, 1:4]), unname(p[, 2L]))
  expect_equal(unname(rowSums(p)), rep(1, 5))
})
