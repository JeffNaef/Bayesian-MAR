
library(mice)

source("Density_Estimation_Final.R")
source("MHAlgorithm.R")
source("helper.R")
source("FullData_test.R")

# if (!require("BiocManager", quietly = TRUE))
#   install.packages("BiocManager")
# 
# BiocManager::install("impute")

library(missForest)
library(mvtnorm)
library(doParallel)
library(foreach)
library(Rfast)

### Quantile Estimation


sim_bivariate_gamma_gaussian_copula <- function(n, 
                                                shape1, rate1, 
                                                shape2, rate2,
                                                shape3, rate3, 
                                                rho=0.7) {
  # Simulate from bivariate normal with correlation rho
  Sigma <- matrix(c(1, rho, rho, 1), nrow = 2)
  Z <- Rfast::rmvnorm(n, mu = c(0, 0), sigma = Sigma)
  
  # Apply probability integral transform, then inverse Gamma CDF
  U <- pnorm(Z)
  X1 <- qgamma(U[, 1], shape = shape1, rate = rate1)
  X2 <- qgamma(U[, 2], shape = shape2, rate = rate2)
  X3 <- rgamma(n, shape = shape3, rate = rate3)
  
  return(data.frame(X1 = X1, X2 = X2, X3=X3))
}

gammaexample<- function(n,d,
                        shape1, rate1, 
                        shape2, rate2,
                        shape3, rate3){
  
  X<-sim_bivariate_gamma_gaussian_copula(n=n, shape1=shape1, rate1=rate1, 
                                         shape2=shape2, rate2=rate2,
                                         shape3=shape3, rate3=rate3)
  
  if (d > 3){
    X<-cbind(X,matrix(rnorm( (d-3)*n ), nrow=n, ncol=d-2 ))
  }
  vectors <- matrix(c(
    rep(0, d),
    0, 1, rep(0,d-2),
    1, rep(0,d-1)
  ), nrow = 3, byrow = TRUE)
  
  
  # Generate random draws
  # sample() will generate indices, which we use to select rows from the matrix
  
  
  M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, 
                                             prob=c((pgamma(x[1], shape = shape1, rate = rate1)+pgamma(x[2], shape = shape2, rate = rate2))/3, (2-pgamma(x[1], shape = shape1, rate = rate1))/3, (1-pgamma(x[2], shape = shape2, rate = rate2))/3), replace = TRUE)), ]
  
  X.NA<-X
  X.NA[M==1]<-NA
  
  colnames(X)<-NULL
  colnames(X)<-paste0("X",1:d)
  colnames(X.NA)<-paste0("X",1:d)
  
  return(list(X=X, X.NA=X.NA))
  
}



#methods <- c( "knn", "mice_cart", "missForest", "mice_rf", "mice_drf")

methods <- c("mice_cart", "mice_rf", "mice_norm.nob")

set.seed(2) #1
seeds <- sample(c(0:2000),100,replace = FALSE)


n<-2000
d<-3
alpha<-0.1
nrep.total<-30

Resultsquantile<-list()
imputationlist<-list()
XNAlist <- list()


shape1 = 5; rate1 = 2
shape2 = 5; rate2 = 2
shape3 = 5; rate3 = 2


for (s in 1:nrep.total){
  set.seed(seeds[s])
  
  tmp<-gammaexample(n,d, shape1 = shape1, rate1 = rate1,
                    shape2 = shape2, rate2 = rate2,
                    shape3 = shape3, rate3 = rate3)
  
  X<-as.matrix(tmp$X)
  X.NA<-as.matrix(tmp$X.NA)
  
  
  
  colnames(X)<-NULL
  colnames(X)<-paste0("X",1:d)
  colnames(X.NA)<-paste0("X",1:d)
  
  
  n<-nrow(X)
  
  ################################## imputations #########################################
  ########################################################################################
  
  ## Add your favorite imputations here
  imputations<-list()
  
  
  if ("knn" %in% methods){  imputations[["knn"]]<-impute.knn(as.matrix(X.NA))$data}
  if ("missForest" %in% methods){imputations[["missForest"]]<-missForest(X.NA)$ximp}
  if ("mice_cart" %in% methods){  blub <- mice(X.NA, method = "cart", m = 1)
  imputations[["mice_cart"]]<-mice::complete(blub, action="all")[[1]]}
  if ("mice_rf" %in% methods){  blub <- mice(X.NA, method = "rf", m = 1)
  imputations[["mice_rf"]]<-mice::complete(blub, action="all")[[1]]}
  if ("mice_drf" %in% methods){  blub <- mice(X.NA, method = "DRF", m = 1)
  imputations[["mice_drf"]]<-mice::complete(blub, action="all")[[1]]}
  if ("mice_norm.nob" %in% methods){  blub <- mice(X.NA, method = "norm.nob", m = 1)
  imputations[["mice_norm.nob"]]<-mice::complete(blub, action="all")[[1]]}
  
  tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 800, nburn = 300)
  imputations[["new"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  tmp<-dp_gmm_shared_Sigma_complete(X=X, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 200, nburn = 50)
  imputations[["cheating"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  #tmp<-dp_gmm_shared_Sigma_complete(X=X, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 1000, nburn = 100)
  #imputations[["cheatinglarge"]] <- sample_posterior_predictive(tmp, n_pred = 2000)
  
  
  
  #Step 2: With access to the full data, check energy score:
  # So far only for m=1!!!
  
  # New X as a comparison!
  tmp<-gammaexample(n,d, shape1 = shape1, rate1 = rate1,
                    shape2 = shape2, rate2 = rate2,
                    shape3 = shape3, rate3 = rate3)
  
  
  X<-as.matrix(tmp$X)
  
  quantile<-rep(0, length(methods))
  ediff<-rep(0,length(methods))
  names(ediff)<-methods
  names(quantile)<-methods
  Ximp<-imputations[["new"]]
  quantile["new"]<-  quantile(Ximp[,1], probs=alpha)
  ediff["new"]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
  for (method in c(methods)){
    
    
    Ximp<-imputations[[method]]
    
    colnames(Ximp)<-paste0("X",1:ncol(X))
    quantile[method]<-quantile(Ximp[,1], probs=alpha)
    ediff[method]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
  }
  
  
  ediff["cheating"]<- -eqdist.e( rbind(X,imputations[["cheating"]]), c(nrow(X), nrow(imputations[["cheating"]]))  )*(2*n)/(n^2)
  quantile["cheating"]<-quantile(imputations[["cheating"]][,1], probs=alpha)
  
  #ediff["cheatinglarge"]<- -eqdist.e( rbind(X,imputations[["cheatinglarge"]]), c(nrow(X), nrow(imputations[["cheating"]]))  )*(2*n)/(n^2)
  #quantile["cheatinglarge"]<-quantile(imputations[["cheatinglarge"]], probs=alpha)
  
  print(paste0("nrep ",s, " out of ", nrep.total ))
  
  Resultsquantile[[s]] <- quantile
  imputationlist[[s]]<-imputations
  
  if (s%%10==0){
  par(mfrow=c(1,1))
  
  truth<-qgamma(alpha, shape = shape1, rate = rate1)
  
  ## Setup
  quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]]))
  quantiledatamtruth<-abs(quantiledata-truth)
  
  meanvalsquantiles<-colMeans(quantiledatamtruth)
  
  boxplot(quantiledata[,order(meanvalsquantiles, decreasing = T)],,cex.axis=1.5,cex.lab=1.5, ylim=c(-1.5,-1.1))
  abline(h=truth, col="blue", lty=2)
}
  
  
  
  saveRDS(
    list(
      Resultsquantile = Resultsquantile,
      imputationlist  = imputationlist,
      XNAlist = XNAlist,
      last_completed  = s
    ),
    file = "checkpoint.rds"
  )
  
  #return(list(new.score.imp = new.score.imp,new.score.drf=new.score.drf , energy.score=escore))
  
  
}

saveRDS(
  list(
    Resultsquantile = Resultsquantile,
    imputationlist  = imputationlist,
    XNAlist = XNAlist,
    last_completed  = s
  ),
  file = paste0("Gamma_",paste0( methods, collapse = "_"),"_", n, ".rds")
)




result <- readRDS("Results/Gamma_mice_cart_mice_rf_mice_norm.nob_2000.rds")
imputationlist<-result$imputationlist
Resultsquantile<-result$Resultsquantile

###Energy Distance
ediff<-matrix(NA, nrow=length(imputationlist), ncol=length(imputationlist[[1]]))
colnames(ediff)<-names(imputationlist[[1]])


for (s in 1:length(imputationlist)){
  
  cat(s)
  
  imputations<-imputationlist[[s]]
  
  tmp<-gammaexample(n,d, shape1 = shape1, rate1 = rate1,
                    shape2 = shape2, rate2 = rate2,
                    shape3 = shape3, rate3 = rate3)
  
  X<-as.matrix(tmp$X)
  X.NA<-as.matrix(tmp$X.NA)
  colnames(X)<-paste0("X",1:ncol(X))
  
  Ximp<-imputations[["new"]]
  ediff[s,"new"]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
  for (method in c(methods)){
    
    
    Ximp<-imputations[[method]]
    
    colnames(Ximp)<-paste0("X",1:ncol(X))
    ediff[s,method]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
  }
  
  
  ediff[s,"cheating"]<- -eqdist.e( rbind(X,imputations[["cheating"]]), c(nrow(X), nrow(imputations[["cheating"]]))  )*(2*n)/(n^2)
  
  
}



png(filename = "Gamma_Results.png", 
    width = 1700,    # Width in pixels
    height = 800,    # Height in pixels
    res = 120)       # Resolution in dpi


par(mfrow=c(2,1))

truth<-qgamma(alpha, shape = shape1, rate = rate1)

## Setup
quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]][c("new", "cheating", "mice_rf")]))

colnames(quantiledata)[colnames(quantiledata)=="new"]<-"Bayes_miss"
colnames(quantiledata)[colnames(quantiledata)=="cheating"]<-"Bayes_full"

quantiledatamtruth<-abs(quantiledata-truth)

meanvalsquantiles<-colMeans(quantiledatamtruth)

boxplot(quantiledata,,cex.axis=1.5,cex.lab=1.5) #quantiledata[,order(meanvalsquantiles, decreasing = T)]

abline(h=truth, col="blue", lty=2)




tmp<-gammaexample(10000,d, shape1 = shape1, rate1 = rate1,
                  shape2 = shape2, rate2 = rate2,
                  shape3 = shape3, rate3 = rate3)

X<-as.matrix(tmp$X)
X.NA<-as.matrix(tmp$X.NA)

vectors <- matrix(c(
  rep(0, d),
  0, 1, rep(0,d-2),
  1, rep(0,d-1)
), nrow = 3, byrow = TRUE)

M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, prob=c(( pnorm(x[1])+pnorm(x[2]))/3, (2-pnorm(x[1]))/3, (1-pnorm(x[2]))/3), replace = TRUE)), ]

X.NA<-X
X.NA[M==1]<-NA


abline(h=quantile(X.NA[!is.na(X.NA[,1]),1], probs=alpha), col="red", lty=2)




#quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]]))
#quantiledatamtruth<-abs(quantiledata-truth)

ediff0<-ediff[,c("new", "cheating", "mice_rf")]
colnames(ediff0)[colnames(ediff0)=="new"]<-"Bayes_miss"
colnames(ediff0)[colnames(ediff0)=="cheating"]<-"Bayes_full"

meanvalsquantiles<-colMeans(ediff0)

boxplot(ediff,,cex.axis=1.5,cex.lab=1.5, ylim=c(min(ediff0),0) )
abline(h=0, col="blue", lty=2)

dev.off()






