# Battery of injected signals for the tests of one index and axis.
# Noise = real index minus the BLUP of the piece (null model, no labels), permuted within participant x run (the same
# permutation for every index: common seed per replicate), plus a new effect of the piece ~ N(0, sigma2_piece).
# Injection: y = noise + sign * a * c, with c standardized within session on the rows of the test and
# a = s / sqrt(1 - s^2) * SD(noise). Strengths: per test (t$strengths) if given, otherwise the common ones.
# Every test is an lme4 model built once (response = noise of replicate 0) and refitted with refit(); the p value comes
# from the t statistic with the Satterthwaite degrees of freedom of the template model (lmerTest), fixed per test.
# Usage: Rscript battery_indices.R <data.csv> <spec.json> <out.json>
suppressPackageStartupMessages({library(lme4); library(lmerTest); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
spec <- fromJSON(args[2], simplifyVector = FALSE)
ctl <- lmerControl(optimizer = "bobyqa", calc.derivs = FALSE, check.conv.singular = "ignore")
d$subject <- factor(d$subject); d$audio <- factor(d$audio); d$phase <- factor(d$phase)
grp <- interaction(d$subject, d$run_id, drop = TRUE)

zsess <- function(v, sess) {  # z-score within session (rows of the test)
  m <- ave(v, sess, FUN = function(x) mean(x, na.rm = TRUE)); s <- ave(v, sess, FUN = function(x) sd(x, na.rm = TRUE))
  out <- (v - m) / s; out[!is.finite(out)] <- 0; out
}

noise_maker <- function(resp) {  # closure: noise of replicate b for the response column `resp`
  ok <- is.finite(d[[resp]])
  dd <- d[ok, ]
  m0 <- lmer(as.formula(paste(resp, "~ 1 + (1 | subject) + (1 | audio)")), data = dd, REML = TRUE, control = ctl)
  re <- ranef(m0)$audio
  blup <- re[as.character(dd$audio), 1]; blup[is.na(blup)] <- 0
  r0 <- dd[[resp]] - blup
  sa <- as.data.frame(VarCorr(m0))
  sig_a <- sa$sdcor[sa$grp == "audio"]
  g <- droplevels(grp[ok]); aud <- droplevels(dd$audio)
  rows <- which(ok)
  list(sig_a = sig_a, sig_res = sigma(m0), make = function(b) {
    set.seed(spec$seed + b)  # common permutation across indices
    perm <- seq_along(r0)
    for (ix in split(seq_along(r0), g)) if (length(ix) > 1) perm[ix] <- ix[sample.int(length(ix))]
    set.seed(spec$seed + 100000L * spec$job_id + b)
    na <- rnorm(nlevels(aud), 0, sig_a)
    v <- rep(NA_real_, nrow(d)); v[rows] <- r0[perm] + na[as.integer(aud)]; v
  })
}

nm <- list()
for (t in spec$tests) if (is.null(nm[[t$resp]])) nm[[t$resp]] <- noise_maker(t$resp)

res <- list()
for (t in spec$tests) {
  need <- unique(c(t$resp, unlist(t$terms), "subject", "audio"))
  S <- which(complete.cases(d[, setdiff(need, t$resp), drop = FALSE]) & is.finite(d[[t$resp]]))
  if (!is.null(t$subset)) S <- intersect(S, which(d[[t$subset]] == 1))
  ds <- d[S, ]
  sess <- ds$sess
  ds$y <- nm[[t$resp]]$make(0)[S]
  f <- as.formula(paste("y ~", paste(c(unlist(t$terms), "(1 | subject) + (1 | audio)"), collapse = " + ")))
  tmpl <- lme4::lmer(f, data = ds, REML = TRUE, control = ctl)
  tl <- lmerTest::lmer(f, data = ds, REML = TRUE, control = ctl)
  coefs <- t$coefs
  cn <- vapply(coefs, function(x) x$name, "")
  df <- summary(tl)$coefficients[cn, "df"]
  encs <- t$encodings
  out <- list(n_rows = length(S), df = as.list(setNames(df, cn)), conditions = list())
  conds <- list(list(enc = "none", s = 0))
  st <- if (!is.null(t$strengths)) unlist(t$strengths) else unlist(spec$strengths)
  for (e in names(encs)) for (s in st) conds[[length(conds) + 1]] <- list(enc = e, s = s)
  C <- lapply(encs, function(col) zsess(ds[[col]], sess))
  succ <- matrix(0L, length(conds), length(cn)); est <- matrix(0, length(conds), length(cn)); nval <- rep(0L, length(conds))
  for (b in seq_len(spec$n_reps)) {
    nz <- nm[[t$resp]]$make(b)[S]
    sdn <- sd(nz)
    for (k in seq_along(conds)) {
      cd <- conds[[k]]
      y <- if (cd$enc == "none") nz else nz + spec$sign * cd$s / sqrt(1 - cd$s^2) * sdn * C[[cd$enc]]
      fit <- tryCatch(refit(tmpl, newresp = y), error = function(e) NULL)
      if (is.null(fit)) next
      cf <- summary(fit)$coefficients
      for (j in seq_along(cn)) {
        tv <- cf[cn[j], "t value"]; b1 <- cf[cn[j], "Estimate"]
        p <- 2 * pt(-abs(tv), df[j])
        ok <- if (isTRUE(spec$two_sided)) p < coefs[[j]]$alpha else (p < coefs[[j]]$alpha && sign(b1) == spec$sign)
        succ[k, j] <- succ[k, j] + as.integer(ok); est[k, j] <- est[k, j] + b1
      }
      nval[k] <- nval[k] + 1L
    }
  }
  for (k in seq_along(conds)) out$conditions[[k]] <- list(enc = conds[[k]]$enc, s = conds[[k]]$s, n = nval[k],
                                                           rate = as.list(setNames(succ[k, ] / max(nval[k], 1), cn)),
                                                           mean_est = as.list(setNames(est[k, ] / max(nval[k], 1), cn)))
  res[[t$name]] <- out
}
res$noise <- lapply(nm, function(x) list(sig_audio = x$sig_a, sig_res = x$sig_res))
write_json(res, args[3], auto_unbox = TRUE, digits = NA)
