from pathlib import Path
import argparse,json,time,sys
try:
    import resource
except ImportError:
    resource=None
import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,balanced_accuracy_score,average_precision_score,mean_squared_error,precision_recall_curve,auc
from .io import load_secom, split_indices
from .preprocess import SensorPreprocessor

def peak():
    return None if resource is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform=='darwin' else 1024)

def run(data, k=40, use_torch=False):
    X,y,_=load_secom(data/'secom.data',data/'secom_labels.data')
    split=split_indices(X,y,42).split
    train=split.eq('train'); test=split.eq('test')
    a=SensorPreprocessor().fit(X.loc[train])
    x=a.transform(X.loc[train]); z=a.transform(X.loc[test])
    yt=y.loc[train].to_numpy(); yz=y.loc[test].to_numpy()
    k=min(k,x.shape[1],len(x)-1)
    def fit_tree():
        return RandomForestClassifier(n_estimators=100,class_weight='balanced',n_jobs=1,random_state=42)
    output={}
    for name in ['full','pca','kernel_pca','mutual_information','tree_importance']+(['autoencoder'] if use_torch else []):
        t=time.perf_counter()
        var=err=None
        if name=='full':
            tx,vx=x,z
        elif name in ('pca','kernel_pca'):
            m=(PCA(n_components=k,svd_solver='full') if name=='pca' else KernelPCA(n_components=k,kernel='rbf',fit_inverse_transform=True,eigen_solver='arpack',random_state=42))
            tx=m.fit_transform(x); vx=m.transform(z)
            err=mean_squared_error(z,m.inverse_transform(vx))
            if name=='pca':
                var=float(m.explained_variance_ratio_.sum())
        elif name=='autoencoder':
            import torch
            torch.set_num_threads(1); torch.manual_seed(42)
            from torch import nn
            enc=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,k))
            dec=nn.Sequential(nn.Linear(k,128),nn.ReLU(),nn.Linear(128,x.shape[1]))
            model=nn.Sequential(enc,dec)
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            xt=torch.from_numpy(x.astype('float32')); zt=torch.from_numpy(z.astype('float32'))
            for _ in range(40):
                for ids in torch.randperm(len(xt)).split(64):
                    b=xt[ids]; opt.zero_grad(); ((model(b)-b)**2).mean().backward(); opt.step()
            with torch.inference_mode():
                tx=enc(xt).numpy(); vx=enc(zt).numpy(); err=mean_squared_error(z,model(zt).numpy())
        else:
            scores=mutual_info_classif(x,yt,random_state=42) if name=='mutual_information' else fit_tree().fit(x,yt).feature_importances_
            ids=np.argsort(-scores,kind='stable')[:k]; tx,vx=x[:,ids],z[:,ids]
        row=dict(columns=int(tx.shape[1]),reduction=1-tx.shape[1]/x.shape[1],variance_fraction=var,reconstruction_mse=err,representation_fit_transform_s=time.perf_counter()-t,models={})
        for method,clf in [('logistic',LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42)),('random_forest',fit_tree())]:
            t=time.perf_counter(); clf.fit(tx,yt); trained=time.perf_counter()-t
            t=time.perf_counter(); prob=clf.predict_proba(vx)[:,list(clf.classes_).index(1)]; pred=clf.predict(vx); latency=time.perf_counter()-t
            pr, re, _=precision_recall_curve(yz==1,prob)
            row['models'][method]=dict(train_s=trained,test_batch_inference_s=latency,precision=precision_score(yz,pred,pos_label=1,zero_division=0),recall=recall_score(yz,pred,pos_label=1,zero_division=0),f1=f1_score(yz,pred,pos_label=1,zero_division=0),balanced_accuracy=balanced_accuracy_score(yz,pred),average_precision=average_precision_score(yz==1,prob),pr_auc_trapezoidal=auc(re,pr))
        output[name]=row
    return dict(rows=len(X),train_rows=int(train.sum()),heldout_rows=int(test.sum()),raw_features=X.shape[1],clean_features=x.shape[1],seed=42,peak_process_rss_mib=peak(),representations=output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--torch',action='store_true'); a=p.parse_args()
    a.out.write_text(json.dumps(run(a.data,use_torch=a.torch),indent=2,allow_nan=False)+'\n')
if __name__=='__main__': main()

