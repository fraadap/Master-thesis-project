# Mixed models of the EEG indices (lmerTest, REML, Satterthwaite degrees of freedom).
# Every model: resp ~ terms + (1 | subject) + (1 | audio), on the complete rows (and on the subset, if given).
# Usage: Rscript index_models.R <data.csv> <spec.json> <out.json>
suppressPackageStartupMessages({library(lme4); library(lmerTest); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
spec <- fromJSON(args[2], simplifyVector = FALSE)
ctl <- lmerControl(optimizer = "bobyqa", calc.derivs = FALSE, check.conv.singular = "ignore")
d$subject <- factor(d$subject); d$audio <- factor(d$audio); d$phase <- factor(d$phase)
res <- list()
for (m in spec$models) {
  need <- unique(c(m$resp, unlist(m$terms), "subject", "audio"))
  S <- which(complete.cases(d[, need, drop = FALSE]))
  if (!is.null(m$subset)) S <- intersect(S, which(d[[m$subset]] == 1))
  ds <- droplevels(d[S, ])
  terms <- unlist(m$terms)
  if (nlevels(ds$phase) < 2) terms <- setdiff(terms, "phase")
  f <- as.formula(paste(m$resp, "~", paste(c(terms, "(1 | subject) + (1 | audio)"), collapse = " + ")))
  fit <- tryCatch(lmerTest::lmer(f, data = ds, REML = TRUE, control = ctl), error = function(e) NULL)
  if (is.null(fit)) { res[[m$name]] <- list(error = TRUE, n = length(S)); next }
  cf <- summary(fit)$coefficients
  out <- list(n = length(S), n_subjects = nlevels(ds$subject), n_audio = nlevels(ds$audio), singular = isSingular(fit), coefs = list())
  for (cn in unlist(m$coefs)) {
    out$coefs[[cn]] <- list(est = cf[cn, "Estimate"], se = cf[cn, "Std. Error"], df = cf[cn, "df"], t = cf[cn, "t value"], p = cf[cn, "Pr(>|t|)"])
  }
  vc <- as.data.frame(VarCorr(fit))
  out$sd <- as.list(setNames(vc$sdcor, vc$grp))
  res[[m$name]] <- out
}
write_json(res, args[3], auto_unbox = TRUE, digits = NA)
