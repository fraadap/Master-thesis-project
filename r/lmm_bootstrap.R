# Two-way bootstrap of the mixed model from the parameters of the music to the rating.
# Same model as lmm_fit.R: y ~ X_* + (1 + X_* || subject) + (1 | audio_id), REML, bobyqa, with the predictors
# standardized with the means and SDs of the model fitted on all rows, so the fixed effects are comparable across draws.
# In every draw subjects and pieces are resampled with replacement and independently; a row enters as many times as the
# copies of its subject times the copies of its piece, and every copy gets a new label (crossed).
# Usage: Rscript lmm_bootstrap.R <data.csv> <mu.csv> <out.json> <n_boot> <seed>
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE); mu <- read.csv(args[2], stringsAsFactors = FALSE)
out <- args[3]; B <- as.integer(args[4]); seed <- as.integer(args[5])
fx <- mu$col
Z <- as.data.frame(scale(d[, fx, drop = FALSE], center = mu$mu, scale = mu$sd)); Z$y <- d$y; Z$subject <- d$subject; Z$audio_id <- d$audio_id
ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), calc.derivs = FALSE, check.conv.singular = "ignore")
f <- as.formula(paste("y ~", paste(fx, collapse = " + "), "+ (1 +", paste(fx, collapse = " + "), "|| subject) + (1 | audio_id)"))
sda <- function(m) { vc <- as.data.frame(VarCorr(m)); vc[vc$grp == "audio_id", "sdcor"][1] }
m0 <- lmer(f, data = Z, REML = TRUE, control = ctl)
set.seed(seed)
subs <- sort(unique(Z$subject)); auds <- sort(unique(Z$audio_id))
rows_s <- split(seq_len(nrow(Z)), factor(Z$subject, levels = subs))
FE <- matrix(NA_real_, B, length(fx) + 1); SA <- rep(NA_real_, B)
for (b in seq_len(B)) {
  ds <- sample(seq_along(subs), length(subs), replace = TRUE)
  ac <- tabulate(sample(seq_along(auds), length(auds), replace = TRUE), nbins = length(auds))
  parts <- lapply(seq_along(ds), function(i) {
    r <- rows_s[[ds[i]]]
    k <- ac[match(Z$audio_id[r], auds)]
    r2 <- rep(r, k); cp <- unlist(lapply(k[k > 0], seq_len))
    if (!length(r2)) return(NULL)
    x <- Z[r2, ]; x$subject <- paste0(x$subject, "_", i); x$audio_id <- paste0(x$audio_id, "_", cp); x
  })
  dd <- do.call(rbind, parts)
  fit <- tryCatch(lmer(f, data = dd, REML = TRUE, control = ctl), error = function(e) { message("boot ", b, ": ", conditionMessage(e)); NULL })
  if (!is.null(fit)) { FE[b, ] <- fixef(fit)[c("(Intercept)", fx)]; SA[b] <- sda(fit) }
}
write_json(list(cols = fx, mu = mu$mu, sd = mu$sd, point = as.list(fixef(m0)), sd_audio_point = sda(m0), fixef = FE, sd_audio = SA),
           out, auto_unbox = TRUE, digits = NA)
