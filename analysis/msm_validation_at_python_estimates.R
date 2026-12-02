library(msm)
d <- read.csv("msm_val.csv"); d$Y <- I(cbind(d$y1, d$y2 - 1))
# (1) msm likelihood evaluated at the PYTHON estimates (all parameters fixed)
Q <- rbind(c(0, .1814, 0), c(.1824, 0, .2315), c(0, .1697, 0))
hm <- list(hmmMV(hmmCat(prob=c(.9945,.0054,.0001)), hmmBinom(size=1, prob=.0037)),
           hmmMV(hmmCat(prob=c(.4058,.5452,.0490)), hmmBinom(size=1, prob=.3551)),
           hmmMV(hmmCat(prob=c(.0208,.5335,.4457)), hmmBinom(size=1, prob=.8157)))
f <- msm(Y ~ t, subject=PATNO, data=d, qmatrix=Q, hmodel=hm, obstrue=tstate, initprobs=c(1,0,0), fixedpars=TRUE)
cat(sprintf("msm -logL at the Python 3-state estimates (rounded to 4 dp): %.3f\n", f$minus2loglik/2))

# (2) continue msm's own optimisation to convergence with BFGS from those values
t0 <- Sys.time()
g <- msm(Y ~ t, subject=PATNO, data=d, qmatrix=Q, hmodel=hm, obstrue=tstate, initprobs=c(1,0,0),
         method="BFGS", control=list(maxit=2000, reltol=1e-12, fnscale=4000))
cat(sprintf("msm converged? %s  -logL %.3f  (%.0f s)\n", g$opt$convergence == 0, g$minus2loglik/2, as.numeric(difftime(Sys.time(), t0, units="secs"))))
print(qmatrix.msm(g, ci="none")); print(g$hmodel)
saveRDS(g, "msm_val3.rds")
