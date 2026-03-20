library(mice)

source("Density_Estimation_Final.R")
source("MHAlgorithm.R")
source("helper.R")

# if (!require("BiocManager", quietly = TRUE))
#   install.packages("BiocManager")
# 
# BiocManager::install("impute")

library(energy)
library(missForest)
library(mvtnorm)
library(doParallel)
library(foreach)
library(Rfast)
#source("Iscores_new.R")






methods <- c("mice_cart", "mice_rf", "mice_norm.nob")


pmiss <- 0.1

X <- as.matrix(readRDS("datasets/airfoil_self_noise.RDS"))


set.seed(2) #1
seeds <- sample(c(0:2000),100,replace = FALSE)

######################################################################################################
########################################### mask, imputation and evaluation ##########################
######################################################################################################

imputations<-list()

#length(ids.jack)
#Results <- lapply(1:10, function(s){

#for (s in 1:10){

set.seed(seeds[1])


rownames(X)<-NULL

d <- ncol(X)
colnames(X)<-paste0("X", 1:d)
n <- nrow(X)

X.NA<-X

X.NA <- mar(X, ratio=0.1)

#  write.csv(X, "airfoil_complete.csv", row.names = FALSE)
#  write.csv(X.NA, "airfoil_missing.csv", row.names = FALSE)

sum(is.na(X.NA))/(n*d)

# Throw away observations which are only NA
X <- X[rowSums(is.na(X.NA)) < d,]
X.NA <- X.NA[rowSums(is.na(X.NA)) < d,]


colnames(X)<-NULL
colnames(X)<-paste0("X",1:ncol(X))
n<-nrow(X)

################################## imputations #########################################
########################################################################################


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

tmp<-dp_gmm_shared_Sigma(X=X.NA, mu0=rep(0,d), tau0_sq = 4, nu0=d+2, Psi0=diag(d), niter = 500, nburn = 100)
imputations[["new"]] <- sample_posterior_predictive(tmp, n_pred = 2000)


ediff<-rep(0, length(methods))
names(ediff)<-methods
Ximp<-imputations[["new"]]
colnames(Ximp)<-paste0("X",1:ncol(X))
ediff["new"]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
for (method in c(methods)){
  
  
  Ximp<-imputations[[method]]
  
  colnames(Ximp)<-paste0("X",1:ncol(X))
  ediff[method]<- -eqdist.e( rbind(X,Ximp), c(nrow(X), nrow(Ximp))  )*(2*n)/(n^2)
  
}


print(paste0("nrep ",s, " out of ", nrep.total ))

Resultsquantile[[s]] <- quantile
imputationlist[[s]]<-imputations


#print("drf-score2:")
#print( sort( round( unlist(new.score.drf)/sum(unlist(new.score.drf)),3) , decreasing=T)   )
print("e-score")
print( sort( round(escore/sum(escore),3) , decreasing=T)   )

print(paste0("nrep ",s, " out of ", nrep.total ))

Results[[s]] <- list(W2res=W2res,energy.score=escore, ediff.score=ediff, RMSE=RMSE)





#return(list(new.score.imp = new.score.imp,new.score.drf=new.score.drf , energy.score=escore))

#}


Wassersteinmeasure<-lapply(Results, function(r) {
  # The higher the better
  diff<- - abs(r$W2res-r$W2res["truth"])
  
  diff<-diff[!(names(diff) %in% "truth")] 
  
} )


png(filename = "Application_2_EnergyDistance_RMSE_Wasserstein.png", 
    width = 1500,    # Width in pixels
    height = 800,    # Height in pixels
    res = 120)       # Resolution in dpi


## Analysis
energydata<-t(sapply(1:length(Results), function(j) Results[[j]]$ediff.score))
energydata<-energydata[,!(colnames(energydata) %in% "sample")]
energydata<-(energydata - max(energydata))/abs(min(energydata)- max(energydata))
meanvalsenergy<- colMeans(energydata)
## Setup
boxplot(energydata[,order(meanvalsenergy)], boxfill = NA, border = NA, ylim=c(-1,0),cex.axis=1.5,cex.lab=1.5) #invisible boxes - only axes and plot area
##

boxplot(energydata[,order(meanvalsenergy)],ylab="",yaxt="n", xaxt = "n", add = TRUE, boxfill="white",
        boxwex=0.25, at = 1:ncol(energydata) + 0.30) #shift these left by -0.15

scoredata<-t(sapply(1:length(Results), function(j)  unlist(Results[[j]]$RMSE)))
scoredata<-scoredata[,!(colnames(scoredata) %in% "sample")]
scoredata<-(scoredata - max(scoredata))/abs(min(scoredata)- max(scoredata))
meanvalsnewscore<- colMeans(scoredata)
boxplot(scoredata[,order(meanvalsenergy)],ylab="",yaxt="n", xaxt = "n", add = TRUE, boxfill="gray",
        boxwex=0.25, at = 1:ncol(scoredata) - 0) #shift to the right by +0.15


scoredata<-t(sapply(1:length(Results), function(j)  unlist(Wassersteinmeasure[[j]])))
scoredata<-scoredata[,!(colnames(scoredata) %in% "sample")]
scoredata<-(scoredata - max(scoredata))/abs(min(scoredata)- max(scoredata))
meanvalsnewscore<- colMeans(scoredata)
boxplot(scoredata[,order(meanvalsenergy)],ylab="",yaxt="n", xaxt = "n", add = TRUE, boxfill="gray",
        boxwex=0.25, at = 1:ncol(scoredata) - 0.30) #shift to the right by +0.15

abline(v=1:(ncol(scoredata)-1)+0.50,lty = 2)


dev.off()


filename =paste0("Application_1_", paste0(methods, collapse="_"))
assign(filename, Results)
save(Results, file=paste(filename, ".Rda",sep=""))









