library(mvtnorm)
library(MCMCpack)
library(mice)


n<-1000
d<-3


mustar<-rep(0,d)
Sigmastar<-matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T)

X<- rmvnorm(n, mean = mustar, sigma = Sigmastar )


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




# Set NIW parameters (these would come from your prior/data)
nu0 = 5     # Should satisfy conditions (9.5)-(9.8)
Psi0 = diag(d)  # Inverse-Wishart prio
# Same as in the density estimation case
lambda0=1
mu0=rep(0,d)

# X0<-X.NA[complete.cases(X.NA),]
# n0<-nrow(X0)
# Xbar0<-colMeans(X0)
# S0<-cov(X0)
# 
# nu_n0<-nu0+n0
# lambda_n0<-lambda0+n0
# mu_n0<-(lambda0*mu0 +  n0*Xbar0)/(lambda_n0)
# Psi_n0 <- Psi0 + S0 + ((lambda0*n0)/lambda_n0)*matrix(Xbar0-mu0, ncol=1)%*%matrix(Xbar0-mu0, nrow=1, byrow = T)

# Remove this and use a smart upper bound instead!


# function(data,n_samples,
#          mu_n0, lambda_n0, Psi_n0, nu_n0,
#          M = 2.0,  # Upper bound on density ratio
#          max_attempts = 100000)
# 
# # Run rejection sampling
# samples <- rejection_sampling_posterior(
#   data=X.NA,
#   n_samples = 1000,
#   mu_n0 = mu_n0,
#   lambda_n0 = lambda_n0,
#   Psi_n0 = Psi_n0,
#   nu_n0=nu_n0,
#   M = 1000
# )


# Run rejection sampling joint
samples <- rejection_sampling_posterior(
  data=X.NA,
  n_samples = 100,
  mu_n0 = mu0,
  lambda_n0 = lambda0,
  Psi_n0 = Psi0,
  nu_n0=nu0,
  M = 0.05
)


mu_mean<- colMeans(samples$mu_samples)

Sigma_mean <- apply(samples$Sigma_samples, c(2, 3), mean)



## Run rejection sampling mu!
samples <- rejection_sampling_posterior_mu(
  data=X.NA,
  n_samples = 500,
  mu_n0 = mu0,
  lambda_n0 = lambda0,
  Sigma_prop=Sigmastar,
  M = 0.05
)
(mu_mean<- colMeans(samples$mu_samples))






# ============================================================
# Example usage
# ============================================================

set.seed(123)
n <- 100
d <- 2
K <- 3

# Simulate data
Sigma_true <- matrix(c(1, 0.5, 0.5, 1), 2, 2)
z <- sample(1:K, n, replace = TRUE)
mu_mat <- matrix(rnorm(K * d), K, d)

X <- matrix(0, n, d)
for (i in 1:n) {
  X[i, ] <- rmvnorm(1, mu_mat[z[i], ], Sigma_true)
}

# Prior
Psi0 <- diag(d) * 2
nu0 <- d + 2

# Test rejection sampling
cat("\n=== Testing Rejection Sampling ===\n")
result_reject <- rejection_sample_Sigma(X, z, mu_mat, Psi0, nu0, M = 2.0)
if (result_reject$accepted) {
  cat("Accepted after", result_reject$attempts, "attempts\n")
  cat("Sampled Sigma:\n")
  print(round(result_reject$Sigma, 3))
} else {
  cat("Failed to accept after", result_reject$attempts, "attempts\n")
}

# Test Metropolis-Hastings
cat("\n=== Testing Metropolis-Hastings ===\n")
Sigma_current <- Psi0 / nu0
n_iter <- 1000
Sigma_samples <- array(0, dim = c(n_iter, d, d))
acceptance_rate <- 0

for (iter in 1:n_iter) {
  result_mh <- metropolis_hastings_Sigma(Sigma_current, X, z, mu_mat, 
                                         Psi0, nu0, proposal_scale = 0.05)
  Sigma_current <- result_mh$Sigma
  Sigma_samples[iter, , ] <- Sigma_current
  acceptance_rate <- acceptance_rate + result_mh$accepted
}

acceptance_rate <- acceptance_rate / n_iter
cat("MH Acceptance rate:", acceptance_rate, "\n")

# Posterior mean
Sigma_post_mean <- apply(Sigma_samples[500:n_iter, , ], c(2, 3), mean)
cat("\nPosterior mean Sigma (MH):\n")
print(round(Sigma_post_mean, 3))

cat("\nTrue Sigma:\n")
print(Sigma_true)

# Compare with direct sampling
cat("\n=== Direct Sampling (Conjugate) ===\n")
S_total <- matrix(0, d, d)
for (k in 1:K) {
  idx_k <- which(z == k)
  if (length(idx_k) > 0) {
    X_centered <- X[idx_k, , drop = FALSE] - 
      matrix(mu_mat[k, ], length(idx_k), d, byrow = TRUE)
    S_total <- S_total + crossprod(X_centered)
  }
}

nu_post <- nu0 + n
Psi_post <- Psi0 + S_total

Sigma_direct_samples <- array(0, dim = c(500, d, d))
for (i in 1:500) {
  Sigma_direct_samples[i, , ] <- MCMCpack::riwish(nu_post, Psi_post)
}

Sigma_direct_mean <- apply(Sigma_direct_samples, c(2, 3), mean)
cat("Posterior mean Sigma (Direct):\n")
print(round(Sigma_direct_mean, 3))


# # Using a loop (more explicit)
# n_samples <- dim(samples$Sigma_samples)[1]
# p <- dim(samples$Sigma_samples)[2]
# Sigma_mean <- matrix(0, p, p)
# for (i in 1:n_samples) {
#   Sigma_mean <- Sigma_mean + samples$Sigma_samples[i,,]
# }
# Sigma_mean <- Sigma_mean / n_samples
# 
# # Using Reduce (functional approach)
# Sigma_mean <- Reduce("+", lapply(1:n_samples, function(i) samples$Sigma_samples[i,,])) / n_samples





# Visualize results
par(mfrow = c(2, 2))

# Plot mu samples
plot(samples$mu_samples[,1], samples$mu_samples[,2],
     pch = 20, col = rgb(0,0,1,0.3),
     main = "Posterior Samples of μ",
     xlab = "μ₁", ylab = "μ₂")
points(mu_n0[1], mu_n0[2], pch = 4, col = "red", cex = 3, lwd = 3)

# Plot Sigma_11 vs Sigma_22
Sigma_11 <- sapply(1:nrow(samples$mu_samples), function(i) samples$Sigma_samples[i,1,1])
Sigma_22 <- sapply(1:nrow(samples$mu_samples), function(i) samples$Sigma_samples[i,2,2])
plot(Sigma_11, Sigma_22,
     pch = 20, col = rgb(0,0,1,0.3),
     main = "Posterior Samples of Σ",
     xlab = "Σ₁₁", ylab = "Σ₂₂")

# Plot acceptance rate over time
if (length(samples$acceptance_rate_history) > 0) {
  plot(1:length(samples$acceptance_rate_history), samples$acceptance_rate_history,
       type = "l", col = "blue", lwd = 2,
       main = "Acceptance Rate Over Time",
       xlab = "Iteration (×1000)", ylab = "Acceptance Rate")
  abline(h = samples$acceptance_rate, col = "red", lty = 2)
}

# Histogram of mu_1
hist(samples$mu_samples[,1], breaks = 30,
     main = "Posterior Distribution of μ₁",
     xlab = "μ₁", col = "lightblue", border = "white")
abline(v = mean(samples$mu_samples[,1]), col = "red", lwd = 2, lty = 2)

cat("\n=== Posterior Summary ===\n")
cat("Mean of μ:\n")
print(colMeans(samples$mu_samples))
cat("\nMean of Σ₁₁:", mean(Sigma_11), "\n")
cat("Mean of Σ₂₂:", mean(Sigma_22), "\n")