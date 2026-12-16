from __future__ import annotations
import pandas as pd
from pathlib import Path
def save_pca_tables(out:Path,pca,columns:list[str],k:int)->None:
    ratios=pca.explained_variance_ratio_
    pd.DataFrame({'component':range(1,len(ratios)+1),'individual_ratio':ratios,'cumulative_ratio':ratios.cumsum()}).to_csv(out/'explained_variance.csv',index=False)
    rows=[]
    for i,comp in enumerate(pca.components_[:min(5,len(pca.components_))],1):
        for j in abs(comp).argsort()[::-1][:10]: rows.append({'component':i,'sensor':columns[j],'loading':float(comp[j]),'abs_loading':float(abs(comp[j]))})
    pd.DataFrame(rows).to_csv(out/'loadings.csv',index=False)
