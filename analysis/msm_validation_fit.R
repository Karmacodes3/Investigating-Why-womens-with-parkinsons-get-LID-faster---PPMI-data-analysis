library(msm)
d <- read.csv("msm_val.csv"); d$Y <- I(cbind(d$y1, d$y2))
fitK <- function(K) {
  if (K == 2) {
    Q <- rbind(c(0, .14), c(.11, 0))
    hm <- list(hmmMV(hmmCat(prob=c(.98,.019,.001)), hmmBinom(size=1, prob=.01)),
               hmmMV(hmmCat(prob=c(.16,.61,.23)), hmmBinom(size=1, prob=.6)))
    ip <- c(1, 0)
  } else {
    Q <- rbind(c(0, .18, 0), c(.18, 0, .23), c(0, .17, 0))
    hm <- list(hmmMV(hmmCat(prob=c(.99,.009,.001)), hmmBinom(size=1, prob=.005)),
               hmmMV(hmmCat(prob=c(.40,.55,.05)), hmmBinom(size=1, prob=.35)),
               hmmMV(hmmCat(prob=c(.02,.53,.45)), hmmBinom(size=1, prob=.8)))
    ip <- c(1, 0, 0)
  }
  d$Y[, 2] <- d$Y[, 2] - 1                                   # binomial outcome coded 0/1
  t0 <- Sys.time()
  f <- msm(Y ~ t, subject=PATNO, data=d, qmatrix=Q, hmodel=hm, obstrue=tstate, initprobs=ip,
           control=list(maxit=5000, reltol=1e-12, fnscale=4000))
  cat(sprintf("\nR msm K=%d  -logL %.3f  (%.0f s)\n", K, f$minus2loglik/2, as.numeric(difftime(Sys.time(), t0, units="secs"))))
  print(qmatrix.msm(f, ci="none"))
  print(f$hmodel)
  invisible(f)
}
f2 <- fitK(2); f3 <- fitK(3)
saveRDS(list(f2=f2, f3=f3), "msm_val_fits.rds")
