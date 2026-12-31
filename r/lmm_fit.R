# Mixed model from the parameters of the music to the rating, fitted on the rows with train == 1.
# y ~ X_* + (1 + X_* || subject) + (1 | audio_id), REML, bobyqa, predictors standardized on the training rows.
# For every column y_* returns: means and SDs of the predictors, fixed effects and their covariance (standardized
# scale), random effects per subject, SD of the audio and of the residual. Predictions are computed in Python.
# Usage: Rscript lmm_fit.R <data.csv> <out.json>
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE); d <- d[d$train == 1, ]
ys <- grep("^y_", names(d), value = TRUE); fx <- grep("^X_", names(d), value = TRUE)
X <- d[, fx, drop = FALSE]; mu <- sapply(X, mean); sdv <- sapply(X, sd); sdv[!is.finite(sdv) | sdv == 0] <- 1
Z <- as.data.frame(scale(X, center = mu, scale = sdv)); Z$subject <- d$subject; Z$audio_id <- d$audio_id
ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.conv.singular = "ignore")
f <- as.formula(paste("y ~", paste(fx, collapse = " + "), "+ (1 +", paste(fx, collapse = " + "), "|| subject) + (1 | audio_id)"))
res <- list(mu = as.list(mu), sd = as.list(sdv))
for (yc in ys) {
  Z$y <- d[[yc]]
  m <- lmer(f, data = Z, REML = TRUE, control = ctl)
  re <- ranef(m)$subject
  vc <- as.data.frame(VarCorr(m))
  res[[yc]] <- list(fixef = as.list(fixef(m)), vcov = as.matrix(vcov(m)), names = names(fixef(m)), subject = rownames(re), ranef = as.list(re),
                    sd_audio = vc[vc$grp == "audio_id", "sdcor"][1], sd_res = vc[vc$grp == "Residual", "sdcor"][1], singular = isSingular(m))
}
write_json(res, args[2], auto_unbox = TRUE, digits = NA)
