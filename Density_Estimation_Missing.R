# Dirichlet Process Gaussian Mixture Model for Bivariate Density Estimation
# Implementation using blocked Gibbs sampling (Algorithm 8 from Neal 2000)
library(missForest)
library(mvtnorm)
library(MCMCpack)
library(Rfast)

source("Density_Estimation_Final.R")
source("MHAlgorithm.R")
source("helper.R")

# Simulate from FGM Copula
# Method: Sample U1, then sample U2 | U1 from conditional distribution




# ============================================================
# EXAMPLE: Bivariate mixture of Gaussians
# ============================================================

# set.seed(123)
# 
# # Generate data from a mixture of 3 bivariate Gaussians
# n <- 300
# true_K <- 3
# 
# # Component 1: centered at (-2, -2)
# n1 <- 100
# X1 <- rmvnorm(n1, mean = c(-2, -2), sigma = matrix(c(0.5, 0.2, 0.2, 0.5), 2, 2))
# 
# # Component 2: centered at (2, 2)
# n2 <- 100
# X2 <- rmvnorm(n2, mean = c(2, 2), sigma = matrix(c(0.3, -0.1, -0.1, 0.4), 2, 2))
# 
# # Component 3: centered at (0, 3)
# n3 <- 100
# X3 <- rmvnorm(n3, mean = c(0, 3), sigma = matrix(c(0.4, 0, 0, 0.3), 2, 2))
# 
# # Combine data
# X <- rbind(X1, X2, X3)
# 
# # Plot raw data
# plot(X[,1], X[,2], pch = 20, col = rep(1:3, each = 100),
#      main = "Simulated Data (3 components)",
#      xlab = "X1", ylab = "X2")
# legend("topleft", legend = c("Comp 1", "Comp 2", "Comp 3"), 
#        col = 1:3, pch = 20)

n<-1000
d<-3
set.seed(2)

X<- Rfast::rmvnorm(n, mu = rep(0,d), sigma =  matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T))


vectors <- matrix(c(
  rep(0, d),
  0, 1, rep(0,d-2),
  1, rep(0,d-1)
), nrow = 3, byrow = TRUE)

M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, prob=c(( pnorm(x[1])+pnorm(x[2]))/3, (2-pnorm(x[1]))/3, (1-pnorm(x[2]))/3), replace = TRUE)), ]

X.NA<-X
X.NA[M==1]<-NA


colnames(X)<-NULL
colnames(X)<-paste0("X",1:d)
colnames(X.NA)<-paste0("X",1:d)


tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 200, nburn = 50)

X_new <- sample_posterior_predictive(tmp, n_pred = 5000)

quantile(X_new[,1], probs=0.1)

quantile(rnorm(20900), probs=0.1)

Rfast:::edist(X, X_new)

par(mfrow=c(1,2))
plot(X[,1:2])
plot(X_new[,1:2])

cov(X_new)


#######################################################################

# Simulate from FGM Copula
# Method: Sample U1, then sample U2 | U1 from conditional distribution



n<-1000
d<-3

set.seed(2)

tmp<-uniformexample(n,d)

X<-tmp$X
X.NA<-tmp$X.NA

head(X)
head(X.NA)


tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 200, nburn = 50)

X_new <- sample_posterior_predictive(tmp, n_pred = 2000)

quantile(X_new[,1], probs=0.1)

plot(X_new[,1:2])


Rfast::edist(as.matrix(X), X_new)

# Usage:






