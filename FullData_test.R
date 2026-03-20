# ============================================================
# Algorithm 3: UpdateCenters_complete
# (Independent prior: mu_k ~ N(mu0, tau0_sq * I))
# ============================================================

UpdateCenters_complete <- function(X, z, K, mu_mat, Sigma, mu0, tau0_sq) {
  # Inputs:
  # X       : n x d data matrix
  # z       : n-vector of cluster assignments
  # K       : current number of clusters
  # mu_mat  : K x d matrix of cluster centers
  # Sigma   : d x d shared covariance matrix
  # mu0     : d-vector prior mean
  # tau0_sq : scalar prior variance (independent of Sigma!)
  
  d <- ncol(X)
  
  # Pre-compute inverse for efficiency
  Sigma_inv <- solve(Sigma)
  
  # Update each cluster center
  for (k in 1:K) {
    idx_k <- which(z == k)
    n_k <- length(idx_k)
    
    if (n_k > 0) {
      # Compute sample mean for cluster k
      xbar_k <- colMeans(X[idx_k, , drop = FALSE])
      
      # ----------------------------------------
      # Conjugate Bayesian update
      # ----------------------------------------
      # Prior:      mu_k ~ N(mu0, tau0_sq * I)
      # Likelihood: x_i | mu_k, Sigma ~ N(mu_k, Sigma) for i in cluster k
      # Posterior:  mu_k | X, z, Sigma ~ N(mu_n, Sigma_n)
      
      # Prior precision
      Lambda_prior <- diag(d) / tau0_sq
      
      # Posterior precision
      Lambda_post <- Lambda_prior + n_k * Sigma_inv
      
      # Posterior covariance
      Sigma_post <- solve(Lambda_post)
      
      # Posterior mean
      # mu_n = Sigma_post * (Lambda_prior * mu0 + n_k * Sigma_inv * xbar_k)
      mu_post <- Sigma_post %*% (Lambda_prior %*% mu0 + n_k * Sigma_inv %*% xbar_k)
      
      # Sample new center
      mu_mat[k, ] <- drop(Rfast::rmvnorm(1, mu_post, Sigma_post))
    }
  }
  
  return(mu_mat)
}

# ============================================================
# Algorithm 4: UpdateSharedSigma_complete
# (Independent prior on centers: mu_k ~ N(mu0, tau0_sq * I))
# ============================================================

UpdateSharedSigma_complete <- function(X, z, K, mu_mat, Psi0, nu0) {
  # Inputs:
  # X       : n x d data matrix
  # z       : n-vector of cluster assignments
  # K       : current number of clusters
  # mu_mat  : K x d matrix of cluster centers
  # Psi0    : d x d prior scale matrix
  # nu0     : prior degrees of freedom
  
  n <- nrow(X)
  d <- ncol(X)
  
  # ----------------------------------------
  # Compute total scatter across all clusters
  # ----------------------------------------
  
  S_total <- matrix(0, d, d)
  
  for (k in 1:K) {
    idx_k <- which(z == k)
    n_k <- length(idx_k)
    
    if (n_k > 0) {
      # Scatter matrix for cluster k: S_k = sum (x_i - mu_k)(x_i - mu_k)^T
      X_k <- X[idx_k, , drop = FALSE]
      X_centered <- X_k - matrix(mu_mat[k, ], n_k, d, byrow = TRUE)
      S_k <- crossprod(X_centered)  # Equivalent to t(X_centered) %*% X_centered
      
      S_total <- S_total + S_k
    }
  }
  
  # ----------------------------------------
  # NOTE: No S_mu term!
  # ----------------------------------------
  # Because mu_k ~ N(mu0, tau0_sq * I) is INDEPENDENT of Sigma,
  # we do NOT add the prior-data disagreement term.
  # 
  # Compare with dependent case (mu_k | Sigma ~ N(mu0, Sigma/kappa0)):
  #   S_mu = sum_k (kappa0 * n_k / (kappa0 + n_k)) * (mu_k - mu0)(mu_k - mu0)^T
  # 
  # Here: NO S_mu because mu and Sigma are independent in the prior!
  
  # ----------------------------------------
  # Posterior parameters for Sigma
  # ----------------------------------------
  
  nu_post <- nu0 + n
  Psi_post <- Psi0 + S_total  # No S_mu!
  
  # ----------------------------------------
  # Sample new shared Sigma
  # ----------------------------------------
  
  Sigma <- MCMCpack::riwish(nu_post, Psi_post)
  
  return(Sigma)
}

# ============================================================
# Complete Algorithm 1: DP Gaussian Mixture with Shared Covariance
# ============================================================

dp_gmm_shared_Sigma_complete <- function(X,
                                         niter = 5000,
                                         nburn = 1000,
                                         alpha = 1.0,
                                         mu0 = NULL,
                                         tau0_sq = NULL,   # Prior variance for centers
                                         nu0 = NULL,
                                         Psi0 = NULL,
                                         thin = 1,
                                         verbose = TRUE) {
  
  n <- nrow(X)
  d <- ncol(X)
  
  # Set defaults
  if (is.null(mu0))    mu0 <- colMeans(X, na.rm = TRUE)
  if (is.null(tau0_sq)) tau0_sq <- 1.0   # Scalar: prior variance for mu_k
  if (is.null(nu0))    nu0 <- d + 2
  if (is.null(Psi0)) {
    X_centered <- scale(X, center = TRUE, scale = FALSE)
    Psi0 <- crossprod(X_centered) / n + diag(d) * 1e-3
  }
  
  # ----------------------------------------
  # Lines 2-4: Initialize
  # ----------------------------------------
  
  if (verbose) cat("Initializing with K-means...\n")
  
  # Line 2: z <- K-means clustering, K <- max(z)
  # Initialize cluster assignments randomly
  z <- sample(1:5, n, replace = TRUE)
  K <- max(z)  # number of active clusters
  
  # Line 3: Sample mu_k ~ N(mu0, tau0_sq * I) for k = 1, ..., K
  mu_mat <- matrix(0, K, d)
  for (k in 1:K) {
    mu_mat[k, ] <- drop(Rfast::rmvnorm(1, mu0, tau0_sq * diag(d)))
  }
  
  # Line 4: Sample Sigma ~ W^{-1}(Psi0, nu0)  -- single shared Sigma
  Sigma <- MCMCpack::riwish(nu0, Psi0)
  
  # ----------------------------------------
  # Storage
  # ----------------------------------------
  
  n_save <- floor((niter - nburn) / thin)
  z_samples <- matrix(0, nrow = n_save, ncol = n)
  K_samples <- numeric(n_save)
  Sigma_samples <- array(0, dim = c(n_save, d, d))
  mu_samples <- vector("list", n_save)
  weights_samples <- vector("list", n_save)
  
  if (verbose) {
    cat("Running MCMC for", niter, "iterations...\n")
    pb <- txtProgressBar(min = 0, max = niter, style = 3)
  }
  
  save_idx <- 1
  
  # ----------------------------------------
  # Line 5: Main MCMC loop
  # ----------------------------------------
  
  for (iter in 1:niter) {
    
    # Line 6: UpdateAssignmentsShared (Algorithm 2)
    result <- UpdateAssignmentsShared(X, z, K, mu_mat, Sigma, alpha,
                                      mu0, tau0_sq)
    z      <- result$z
    K      <- result$K
    mu_mat <- result$mu_mat
    
    # Line 7: Remove empty clusters; relabel; update K
    n_k <- tabulate(z, nbins = K)
    active <- n_k > 0
    
    if (sum(active) < K) {
      z      <- cumsum(active)[z]
      mu_mat <- mu_mat[active, , drop = FALSE]
      K      <- sum(active)
    }
    
    # Line 8: UpdateCenters_complete (Algorithm 3)
    mu_mat <- UpdateCenters_complete(X, z, K, mu_mat, Sigma, mu0, tau0_sq)
    
    # Line 9: UpdateSharedSigma_complete (Algorithm 4)
    Sigma <- UpdateSharedSigma_complete(X, z, K, mu_mat, Psi0, nu0)
    
    # ----------------------------------------
    # Lines 10-12: Store samples after burn-in
    # ----------------------------------------
    
    if (iter > nburn && (iter - nburn) %% thin == 0) {
      n_k_active <- tabulate(z, nbins = K)
      z_samples[save_idx, ]       <- z
      K_samples[save_idx]         <- K
      Sigma_samples[save_idx, , ] <- Sigma
      mu_samples[[save_idx]]      <- lapply(1:K, function(k) mu_mat[k, ])
      weights_samples[[save_idx]] <- n_k_active / n
      save_idx <- save_idx + 1
    }
    
    if (verbose) setTxtProgressBar(pb, iter)
  }
  
  if (verbose) {
    close(pb)
    cat("\nMCMC completed!\n")
    cat("Average number of clusters:", mean(K_samples), "\n")
  }
  
  # Build density_samples for compatibility
  density_samples <- lapply(1:n_save, function(i) {
    list(
      mu      = mu_samples[[i]],
      Sigma   = Sigma_samples[i, , ],
      weights = weights_samples[[i]]
    )
  })
  
  return(list(
    z_samples       = z_samples,
    K_samples       = K_samples,
    Sigma_samples   = Sigma_samples,
    density_samples = density_samples,
    X               = X,
    hyperparameters = list(
      alpha   = alpha,
      mu0     = mu0,
      tau0_sq = tau0_sq,
      nu0     = nu0,
      Psi0    = Psi0
    ),
    model_type = "shared_Sigma_independent_prior"
  ))
}

# ============================================================
# Example Usage and Comparison
# ============================================================

# set.seed(123)
# n <- 500
# d <- 2
# 
# # True parameters
# Sigma_true <- matrix(c(1, 0.5, 0.5, 1), 2, 2)
# 
# X <- rbind(
#   rmvnorm(150, mu = c(0, 0), sigma = Sigma_true),
#   rmvnorm(200, mu = c(4, 4), sigma = Sigma_true),
#   rmvnorm(150, mu = c(-2, 4), sigma = Sigma_true)
# )
# 
# # Run the complete algorithm
# cat("\n=== Running DP-GMM with Independent Priors ===\n")
# system.time({
#   fit <- dp_gmm_shared_Sigma_complete(
#     X,
#     niter   = 3000,
#     nburn   = 1000,
#     alpha   = 1.0,
#     tau0_sq = 2.0,
#     thin    = 2,
#     verbose = TRUE
#   )
# })
# 
# # ============================================================
# # Visualization
# # ============================================================
# 
# par(mfrow = c(2, 3))
# 
# # Plot 1: Trace of K
# plot(fit$K_samples, type = "l", col = "blue", lwd = 2,
#      main = "Trace: Number of Clusters",
#      xlab = "Iteration", ylab = "K")
# abline(h = mean(fit$K_samples), col = "red", lty = 2, lwd = 2)
# 
# # Plot 2: Histogram of K
# hist(fit$K_samples, breaks = 20,
#      main = "Posterior Distribution of K",
#      xlab = "K", col = "lightblue", border = "white")
# abline(v = mean(fit$K_samples), col = "red", lwd = 2, lty = 2)
# 
# # Plot 3: Posterior clustering
# z_post <- apply(fit$z_samples, 2, function(x) {
#   as.numeric(names(sort(table(x), decreasing = TRUE)[1]))
# })
# plot(X[, 1], X[, 2], col = rainbow(max(z_post))[z_post],
#      pch = 20, main = "Posterior Clustering",
#      xlab = "X1", ylab = "X2", cex = 0.8)
# 
# # Plot 4: Trace of Sigma_11
# plot(fit$Sigma_samples[, 1, 1], type = "l", col = "blue", lwd = 2,
#      main = "Trace: Σ₁₁",
#      xlab = "Iteration", ylab = "Σ₁₁")
# abline(h = Sigma_true[1, 1], col = "red", lty = 2, lwd = 2)
# 
# # Plot 5: Trace of Sigma_12
# plot(fit$Sigma_samples[, 1, 2], type = "l", col = "blue", lwd = 2,
#      main = "Trace: Σ₁₂ (correlation)",
#      xlab = "Iteration", ylab = "Σ₁₂")
# abline(h = Sigma_true[1, 2], col = "red", lty = 2, lwd = 2)
# 
# # Plot 6: Trace of Sigma_22
# plot(fit$Sigma_samples[, 2, 2], type = "l", col = "blue", lwd = 2,
#      main = "Trace: Σ₂₂",
#      xlab = "Iteration", ylab = "Σ₂₂")
# abline(h = Sigma_true[2, 2], col = "red", lty = 2, lwd = 2)
# 
# # ============================================================
# # Summary Statistics
# # ============================================================
# 
# cat("\n=== Summary Statistics ===\n")
# cat("Mean K:", mean(fit$K_samples), "\n")
# cat("Median K:", median(fit$K_samples), "\n")
# cat("Mode K:", as.numeric(names(sort(table(fit$K_samples), 
#                                      decreasing = TRUE)[1])), "\n")
# 
# cat("\nPosterior Mean of Shared Sigma:\n")
# Sigma_post_mean <- apply(fit$Sigma_samples, c(2, 3), mean)
# print(round(Sigma_post_mean, 3))
# 
# cat("\nTrue Sigma:\n")
# print(Sigma_true)
# 
# cat("\nPosterior SD of Sigma elements:\n")
# cat("  SD(Σ₁₁):", sd(fit$Sigma_samples[, 1, 1]), "\n")
# cat("  SD(Σ₁₂):", sd(fit$Sigma_samples[, 1, 2]), "\n")
# cat("  SD(Σ₂₂):", sd(fit$Sigma_samples[, 2, 2]), "\n")
# 
# # ============================================================
# # Comparison with visualization
# # ============================================================
# 
# par(mfrow = c(1, 2))
# 
# # Posterior mean covariance
# library(corrplot)
# corrplot(cov2cor(Sigma_post_mean), method = "ellipse",
#          title = "Posterior Mean Correlation",
#          mar = c(0, 0, 2, 0), tl.col = "black")
# 
# # True covariance
# corrplot(cov2cor(Sigma_true), method = "ellipse",
#          title = "True Correlation",
#          mar = c(0, 0, 2, 0), tl.col = "black")
