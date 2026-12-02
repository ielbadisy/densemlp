\name{densemlp_blend}
\alias{densemlp_blend}
\alias{predict.densemlp_blend}
\title{Blend a linear model and a shared-weight neural network}
\usage{densemlp_blend(x, y, task = "auto", seed = 1L)
\method{predict}{densemlp_blend}(object, newdata, type = c("response", "prob", "class"), ...)}
\arguments{
  \item{x, y, task, seed}{See \code{\link{densemlp}}.}
  \item{object}{A fitted blend.}
  \item{newdata}{Predictors for new observations.}
  \item{type}{Response, class probabilities, or class labels.}
  \item{...}{Additional prediction arguments forwarded to both members.}
}
\description{Fit a linear DenseMLP and a four-member shared-weight DenseMLP.
Prediction weights are 0.75 and 0.25, respectively. For survival, risk
scores are scaled by their training standard deviations before averaging.}
\value{The fit returns a \code{densemlp_blend} object. Prediction returns
a numeric response, a probability matrix, or a factor of class labels.}
