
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




# Function to sample U2 given U1 using inverse CDF method
sample_u2_given_u1 <- function(u1, alpha) {
  # The conditional CDF is: F(u2|u1) = u2 + alpha*(2*u1-1)*(u2^2 - u2)
  # We need to invert this to sample u2
  # This is a quadratic equation: alpha*(2*u1-1)*u2^2 + [1 - alpha*(2*u1-1)]*u2 - v = 0
  # where v ~ Uniform(0,1)
  
  v <- runif(1)  # Sample from uniform
  
  a <- alpha * (2*u1 - 1)
  b <- 1 - alpha * (2*u1 - 1)
  c <- -v
  
  # Use quadratic formula: u2 = (-b + sqrt(b^2 - 4ac)) / (2a)
  # We need the root in [0,1]
  
  if (abs(a) < 1e-10) {
    # Linear case (when u1 ≈ 0.5)
    u2 <- v / b
  } else {
    discriminant <- b^2 - 4*a*c
    u2 <- (-b + sqrt(discriminant)) / (2*a)
  }
  
  return(u2)
}


# Simulation function
simulate_fgm <- function(n, alpha) {
  # Step 1: Sample U1 from Uniform(0,1)
  u1 <- runif(n)
  
  # Step 2: Sample U2 | U1 for each u1
  u2 <- sapply(u1, function(x) sample_u2_given_u1(x, alpha))
  
  return(data.frame(U1 = u1, U2 = u2))
}

uniformexample<- function(n,d){
  
  X<-simulate_fgm(n=n, alpha=1)
  X<-cbind(X,matrix(runif( (d-2)*n ), nrow=n, ncol=d-2 ))
  
  vectors <- matrix(c(
    rep(0, d),
    0, 1, rep(0,d-2),
    1, rep(0,d-1)
  ), nrow = 3, byrow = TRUE)
  
  
  # Generate random draws
  # sample() will generate indices, which we use to select rows from the matrix
  M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, prob=c((x[1]+x[2])/3, (2-x[1])/3, (1-x[2])/3), replace = TRUE)), ]
  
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


n<-500
d<-3
alpha<-0.1
nrep.total<-30

Resultsquantile<-list()
imputationlist<-list()
XNAlist <- list()

for (s in 1:nrep.total){
  set.seed(seeds[s])
  
  tmp<-uniformexample(n,d)
  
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
  
  tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 200, nburn = 50)
  imputations[["new"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  tmp<-dp_gmm_shared_Sigma_complete(X=X, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 200, nburn = 50)
  imputations[["cheating"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  #tmp<-dp_gmm_shared_Sigma_complete(X=X, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 1000, nburn = 100)
  #imputations[["cheatinglarge"]] <- sample_posterior_predictive(tmp, n_pred = 2000)
  
  
  
  #Step 2: With access to the full data, check energy score:
  # So far only for m=1!!!
  
  # New X as a comparison!
  tmp<-uniformexample(n,d)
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
  file = paste0("Uniform_",paste0( methods, collapse = "_"),"_", n, ".rds")
)

for (n in c(500, 1000)){

result <- readRDS(paste0("Results/Uniform_mice_cart_mice_rf_mice_norm.nob_", n, ".rds"))

imputationlist<-result$imputationlist
Resultsquantile<-result$Resultsquantile

###Energy Distance
ediff<-matrix(NA, nrow=length(imputationlist), ncol=length(imputationlist[[1]]))
colnames(ediff)<-names(imputationlist[[1]])


for (s in 1:length(imputationlist)){
  
  cat(s)
  
  imputations<-imputationlist[[s]]
  
  tmp<-uniformexample(n,d)
  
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


png(filename = paste0("Figures/Uniform_Results_n", n, ".png"), 
    width = 1500,    # Width in pixels
    height = 900,    # Height in pixels
    res = 120)       # Resolution in dpi


par(mfrow=c(1,2))

truth<-0.1

## Setup
quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]][c("new", "cheating", "mice_rf")]))


## Remove weird outlier:
quantiledata<-quantiledata[-23,]

colnames(quantiledata)[colnames(quantiledata)=="new"]<-"Bayes_miss"
colnames(quantiledata)[colnames(quantiledata)=="cheating"]<-"Bayes_full"

quantiledatamtruth<-abs(quantiledata-truth)

meanvalsquantiles<-colMeans(quantiledatamtruth)

boxplot(quantiledata,,cex.axis=1.5,cex.lab=1.5) #quantiledata[,order(meanvalsquantiles, decreasing = T)]

abline(h=truth, col="blue", lty=2)




tmp<-uniformexample(n,d)

X<-as.matrix(tmp$X)
X.NA<-as.matrix(tmp$X.NA)



abline(h=quantile(X.NA[!is.na(X.NA[,1]),1], probs=alpha), col="red", lty=2)




#quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]]))
#quantiledatamtruth<-abs(quantiledata-truth)

## Remove weird outlier
ediff0<-ediff[-23,c("new", "cheating", "mice_rf")]
colnames(ediff0)[colnames(ediff0)=="new"]<-"Bayes_miss"
colnames(ediff0)[colnames(ediff0)=="cheating"]<-"Bayes_full"

meanvalsquantiles<-colMeans(ediff0)

boxplot(ediff0,,cex.axis=1.5,cex.lab=1.5, ylim=c(min(ediff0),0) )
abline(h=0, col="blue", lty=2)

dev.off()
}
