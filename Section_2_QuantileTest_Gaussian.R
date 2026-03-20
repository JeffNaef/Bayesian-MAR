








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


#methods <- c( "knn", "mice_cart", "missForest", "mice_rf", "mice_drf")

methods <- c("mice_cart", "mice_rf", "mice_norm.nob")

set.seed(2) #1
seeds <- sample(c(0:2000),100,replace = FALSE)


n<-500
d<-3
alpha<-0.1
nrep.total<-30
delta<-0.01

Resultsquantile<-list()
imputationlist<-list()
XNAlist <- list()


for (s in 1:nrep.total){
  set.seed(seeds[s])
  
  X<- Rfast::rmvnorm(n, mu = rep(0,d), sigma =  matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T))
  
  
  vectors <- matrix(c(
    rep(0, d),
    0, 1, rep(0,d-2),
    1, rep(0,d-1)
  ), nrow = 3, byrow = TRUE)
  
  M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, prob=c( ( max(pnorm(x[1]),2*delta)+max(pnorm(x[2]),2*delta))/3, (2-max(pnorm(x[1]),2*delta))/3, (1-max(pnorm(x[2]),2*delta))/3), replace = TRUE)), ]
  
  X.NA<-X
  X.NA[M==1]<-NA
  
  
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
  
  
  tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 600, nburn = 200)
  imputations[["new"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  tmp<-dp_gmm_shared_Sigma_complete(X=X, mu0=c(0,0,0), tau0_sq = 4, nu0=5, Psi0=diag(d), niter = 600, nburn = 200)
  imputations[["cheating"]] <- sample_posterior_predictive(tmp, n_pred = n)
  
  
  
  #Step 2: With access to the full data, check energy score:
  # So far only for m=1!!!
  
  # New X as a comparison!
  X<-Rfast::rmvnorm(n, mu = rep(0,d), sigma =  matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T))
  colnames(X)<-paste0("X",1:d)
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
  file = paste0("Gaussian_",paste0( methods, collapse = "_"),"_", n, ".rds")
)




for (n in c(500, 1000)){

result <- readRDS(paste0("Results/Gaussian_mice_cart_mice_rf_mice_norm.nob_", n, ".rds"))
imputationlist<-result$imputationlist
Resultsquantile<-result$Resultsquantile

###Energy Distance
ediff<-matrix(NA, nrow=length(imputationlist), ncol=length(imputationlist[[1]]))
colnames(ediff)<-names(imputationlist[[1]])


for (s in 1:length(imputationlist)){
  
  cat(s)
  set.seed(s)
  
  imputations<-imputationlist[[s]]
  
  X<- Rfast::rmvnorm(n, mu = rep(0,d), sigma =  matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T))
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



png(filename = paste0("Figures/Gaussian_Results_n", n, ".png"), 
    width = 900,    # Width in pixels
    height = 1500,    # Height in pixels
    res = 120)       # Resolution in dpi


par(mfrow=c(2,1))

truth<-qnorm(alpha)

## Setup
quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]][c("new", "cheating", "mice_rf")]))

colnames(quantiledata)[colnames(quantiledata)=="new"]<-"Bayes_miss"
colnames(quantiledata)[colnames(quantiledata)=="cheating"]<-"Bayes_full"

quantiledatamtruth<-abs(quantiledata-truth)

meanvalsquantiles<-colMeans(quantiledatamtruth)

boxplot(quantiledata,,cex.axis=2,cex.lab=2, ylim=c(-1.6,-1) ) #quantiledata[,order(meanvalsquantiles, decreasing = T)]

abline(h=truth, col="blue", lty=2)



set.seed(1)
X<- Rfast::rmvnorm(10000, mu = rep(0,d), sigma =  matrix(c(1, 0.7, 0,0.7,1,0, 0,0,1), 3, 3, byrow=T))


vectors <- matrix(c(
  rep(0, d),
  0, 1, rep(0,d-2),
  1, rep(0,d-1)
), nrow = 3, byrow = TRUE)

M <- vectors[apply(X,1, function(x) sample(1:3, size = 1, prob=c( ( max(pnorm(x[1]),2*delta)+max(pnorm(x[2]),2*delta))/3, (2-max(pnorm(x[1]),2*delta))/3, (1-max(pnorm(x[2]),2*delta))/3), replace = TRUE)), ]

X.NA<-X
X.NA[M==1]<-NA


abline(h=quantile(X.NA[!is.na(X.NA[,1]),1], probs=alpha), col="red", lty=2)




#quantiledata<-t(sapply(1:length(Resultsquantile), function(j) Resultsquantile[[j]]))
#quantiledatamtruth<-abs(quantiledata-truth)

ediff0<-ediff[,c("new", "cheating", "mice_rf")]
colnames(ediff0)[colnames(ediff0)=="new"]<-"Bayes_miss"
colnames(ediff0)[colnames(ediff0)=="cheating"]<-"Bayes_full"

meanvalsquantiles<-colMeans(ediff0)

boxplot(ediff0,,cex.axis=2,cex.lab=2, ylim=c(-0.04,0) )
abline(h=0, col="blue", lty=2)

dev.off()
}





