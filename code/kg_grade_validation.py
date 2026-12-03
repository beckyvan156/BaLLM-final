# -*- coding: utf-8 -*-
"""
Do the LLM-assigned evidence grades agree with independent references?

1. CARD: of the curated CARD gene-family x antibiotic edges that BaLLM-KG recovers, which grade
   did the pipeline assign? (CARD edges are well-established, so they should be graded strong.)
2. Data: for every gene used as a model covariate, the univariate log odds ratio between gene
   presence and resistance in the Antibiogram training fold (Haldane-corrected, Fisher exact p),
   summarised by evidence grade; strong vs moderate compared with a gene-cluster bootstrap. The priors are not used in this calculation.

Run from the repository root. Part 2 needs the Antibiogram training folds in data/ and the model
gene lists in results/KG model parameters/. Part 1 needs the CARD mapping files, which are not
part of the repository (see card_ballm_concordance.py); point the CARD_DIR environment variable
at the folder that holds VAMP.ARO_Accession.merged.txt and card-ontology/aro_id_to_name.csv.
Usage: [CARD_DIR=/path/to/CARD] python code/kg_grade_validation.py [output_dir]
"""
import pandas as pd, numpy as np, os, re, warnings, sys
CARD_DIR = os.environ.get("CARD_DIR")
from scipy import stats
warnings.filterwarnings('ignore')
M="results/KG model parameters"
rows=[]
for f in sorted(os.listdir(M)):
    if not f.endswith('_gene_strength.csv'): continue
    abx=f[:-len('_gene_strength.csv')]
    gs=pd.read_csv(f"{M}/{f}")
    X=pd.read_csv(f"data/{abx}_X_train_valid_labeled.csv"); y=pd.read_csv(f"data/{abx}_y_train_labeled.csv").phenotype.values
    for g,mu in zip(gs.gene,gs.mu):
        x=X[g].values
        a=((x==1)&(y==1)).sum(); b=((x==1)&(y==0)).sum(); c=((x==0)&(y==1)).sum(); d=((x==0)&(y==0)).sum()
        p=stats.fisher_exact([[a,b],[c,d]])[1]
        rows.append(dict(abx=abx,gene=g,mu=mu,lor=np.log((a+.5)*(d+.5)/((b+.5)*(c+.5))),p=p,carriers=int(a+b)))
D=pd.DataFrame(rows); D.to_csv((sys.argv[1] if len(sys.argv)>1 else 'results/reproduce')+'/kg_grade_vs_univariate_association.csv',index=False)
D['sigpos']=(D.p<0.05)&(D.lor>0); D['signeg']=(D.p<0.05)&(D.lor<0)
print('model covariates total',len(D))
print(D.groupby('mu').agg(n=('lor','size'),median_lor=('lor','median'),mean_lor=('lor','mean'),frac_pos=('lor',lambda s:(s>0).mean()),sigpos=('sigpos','mean'),signeg=('signeg','mean')).round(3))
print('Spearman mu vs lor', stats.spearmanr(D.mu,D.lor))
D['grp']=np.where(D.mu>=3,'strong',np.where(D.mu==2,'moderate','weak/none/against'))
print(D.groupby('grp').agg(n=('lor','size'),median=('lor','median'),frac_pos=('lor',lambda s:(s>0).mean()),sigpos=('sigpos','mean'),signeg=('signeg','mean')).round(3))
# Strong vs moderate: the same gene recurs across antibiotics, so pairs are not independent.
# Confidence intervals come from a bootstrap that resamples whole genes (all pairs of a gene kept together).
sm=D[D.mu.isin([2,3])]; grp=[g for _,g in sm.groupby('gene')]; rng=np.random.default_rng(42)
def _diff(d): s=d[d.mu==3]; m=d[d.mu==2]; return s.lor.median()-m.lor.median(), s.sigpos.mean()-m.sigpos.mean()
bt=np.array([_diff(pd.concat([grp[i] for i in rng.integers(0,len(grp),len(grp))])) for _ in range(5000)])
for j,name in enumerate(['median log OR','fraction significantly positive']):
    print('strong - moderate, %s: %.3f (gene-cluster bootstrap 95%% CI %.3f to %.3f)'%(name,_diff(sm)[j],*np.percentile(bt[:,j],[2.5,97.5])))
ps=D.groupby('abx').apply(lambda d: stats.spearmanr(d.mu,d.lor)[0] if d.mu.nunique()>1 else np.nan); print('per-abx spearman: n pos',(ps>0).sum(),'n neg',(ps<0).sum(),'nan',ps.isna().sum(),'median',round(ps.median(),3))
if not CARD_DIR or not os.path.isdir(CARD_DIR):
    sys.exit('CARD_DIR not set: skipping the CARD comparison (part 1)')
C=CARD_DIR
va=pd.read_csv(C+"/VAMP.ARO_Accession.merged.txt",sep="\t",header=None,names=["gt","ARO"]); a2k={}
for gt,aro in zip(va["gt"],va["ARO"]):
    for x in str(aro).split(","):
        x=x.strip()
        if x.startswith("ARO"): a2k.setdefault(x,set()).add(str(gt).split(".")[0].strip())
an=pd.read_csv(C+"/card-ontology/aro_id_to_name.csv",encoding="latin-1"); n2a={str(n).strip().lower():str(i).strip() for i,n in zip(an.ARO_ID,an.Name)}
kg=pd.read_csv('results/final_kg.csv' if os.path.exists('results/final_kg.csv') else 'final_kg.csv'); be={(g,a.lower()):s for g,a,s in zip(kg.gene,kg.antibiotic,kg.Score)}
cp=pd.read_csv('results/CARD_prediction_results.csv'); pat=re.compile(r"->contains->(.+?)->confers resistance to antibiotic->(.+)"); ce=set()
for p in cp["path"].dropna().unique():
    for seg in str(p).split(","):
        m=pat.search(seg.strip())
        if m:
            aro=n2a.get(m.group(1).strip().lower())
            for kb in (a2k.get(aro) or []): ce.add((kb,m.group(2).strip().lower()))
both={a for _,a in ce}&{a for _,a in be}; CE={e for e in ce if e[1] in both}
mt=[be[e] for e in CE if e in be]; print('CARD edges',len(CE),'matched',len(mt), pd.Series(mt).value_counts().to_dict())
rest=[s for e,s in be.items() if e not in CE]; print('non-CARD BaLLM edges', len(rest), pd.Series(rest).value_counts(normalize=True).round(3).to_dict())
print('missed', sorted(e for e in CE if e not in be))
