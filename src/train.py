"""Reproducible, leakage-safe Ridge and Lasso cost prediction experiment."""
from pathlib import Path
import argparse, hashlib, json, platform
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay)
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['age','sex','bmi','children','smoker','region']
NUM=['age','bmi','children']; CAT=['sex','smoker','region']

def clean_data(raw):
    expected=FEATURES+['charges']
    if set(raw.columns)!=set(expected):
        raise ValueError('Expected columns: '+str(expected))
    df=raw.copy()
    for c in CAT:
        df[c]=df[c].astype('string').str.strip().str.lower().replace('',pd.NA)
        allowed={'sex':['female','male'],'smoker':['yes','no'],
                 'region':['northeast','northwest','southeast','southwest']}[c]
        if (~df[c].isin(allowed) & df[c].notna()).any():
            raise ValueError('Unknown category in '+c)
    for c in NUM+['charges']:
        df[c]=pd.to_numeric(df[c],errors='raise')
        if np.isinf(df[c].dropna()).any(): raise ValueError('Infinite numeric value')
    if ((df.age.dropna()<18)|(df.age.dropna()>120)).any(): raise ValueError('Invalid age')
    if (df.bmi.dropna()<=0).any(): raise ValueError('Invalid BMI')
    if ((df.children.dropna()<0)|(df.children.dropna()%1!=0)).any(): raise ValueError('Invalid children')
    if (df.charges.dropna()<0).any(): raise ValueError('Negative target')
    df=df.dropna(subset=['charges']).drop_duplicates()
    return df.reset_index(drop=True)

def make_pipeline(kind):
    prep=ColumnTransformer([
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
        ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
         ('encode',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False))]),CAT)])
    estimator=Ridge() if kind=='ridge' else Lasso(max_iter=100000,tol=1e-5)
    return Pipeline([('preprocess',prep),('model',estimator)])

def run():
    for d in ['results/figures','models','data/processed']:(ROOT/d).mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(ROOT/'data/raw/insurance.csv'); df=clean_data(raw)
    df.to_csv(ROOT/'data/processed/insurance_clean.csv',index=False)
    audit={'raw_rows':len(raw),'clean_rows':len(df),'duplicates_removed':int(raw.duplicated().sum()),
           'missing_before':raw.isna().sum().to_dict(),'missing_after':df.isna().sum().to_dict(),
           'raw_sha256':hashlib.sha256((ROOT/'data/raw/insurance.csv').read_bytes()).hexdigest()}
    (ROOT/'results/data_quality.json').write_text(json.dumps(audit,indent=2))
    train,test=train_test_split(df.index,test_size=.2,random_state=42)
    Xtr=df.loc[train,FEATURES]; Xte=df.loc[test,FEATURES]
    ytr=df.loc[train,'charges']; yte=df.loc[test,'charges']
    pd.DataFrame({'row_id':df.index,'split':np.where(df.index.isin(train),'train','test')}).to_csv(ROOT/'data/processed/split_manifest.csv',index=False)
    threshold=float(ytr.quantile(.75))
    cv=KFold(n_splits=5,shuffle=True,random_state=42)
    rows=[]; predictions=pd.DataFrame({'row_id':test,'actual_charges':yte.to_numpy()})
    predictions['actual_high_cost']=(yte.to_numpy()>=threshold).astype(int)
    selected={}; cv_scores={}
    baseline=DummyRegressor(strategy='mean').fit(Xtr,ytr)
    estimators={'baseline':baseline}
    for kind in ['ridge','lasso']:
        search=GridSearchCV(make_pipeline(kind),{'model__alpha':np.logspace(-3,4,40)},
            scoring='neg_root_mean_squared_error',cv=cv,n_jobs=1,return_train_score=True)
        search.fit(Xtr,ytr)
        estimators[kind]=search.best_estimator_
        selected[kind]=float(search.best_params_['model__alpha'])
        cv_scores[kind]=float(-search.best_score_)
        pd.DataFrame(search.cv_results_).to_csv(ROOT/f'results/{kind}_cross_validation.csv',index=False)
        joblib.dump(search.best_estimator_,ROOT/f'models/{kind}_pipeline.joblib')
        names=search.best_estimator_.named_steps['preprocess'].get_feature_names_out()
        pd.DataFrame({'feature':names,'coefficient':search.best_estimator_.named_steps['model'].coef_}).to_csv(ROOT/f'results/{kind}_coefficients.csv',index=False)
    for kind,model in estimators.items():
        pred=model.predict(Xte); high=pred>=threshold; actual=yte>=threshold
        row={'model':kind,'MAE':mean_absolute_error(yte,pred),'RMSE':np.sqrt(mean_squared_error(yte,pred)),
             'R2':r2_score(yte,pred),'accuracy':accuracy_score(actual,high),
             'precision':precision_score(actual,high,zero_division=0),'recall':recall_score(actual,high,zero_division=0),
             'F1':f1_score(actual,high,zero_division=0),'ROC_AUC':roc_auc_score(actual,pred)}
        rows.append(row); predictions[kind+'_predicted_charges']=pred
        if kind=='baseline': continue
        predictions[kind+'_predicted_high_cost']=high.astype(int)
        cm=confusion_matrix(actual,high,labels=[False,True])
        pd.DataFrame(cm,index=['actual_low','actual_high'],columns=['predicted_low','predicted_high']).to_csv(ROOT/f'results/{kind}_confusion_matrix.csv')
        ConfusionMatrixDisplay(cm,display_labels=['Low cost','High cost']).plot(cmap='Blues')
        plt.title(kind.title()+' - high-cost diagnostic'); plt.tight_layout(); plt.savefig(ROOT/f'results/figures/{kind}_confusion_matrix.png'); plt.close()
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        axes[0].scatter(yte,pred,alpha=.5); axes[0].plot([0,yte.max()],[0,yte.max()],'r--')
        axes[0].set(xlabel='Actual charges',ylabel='Predicted charges',title=kind.title())
        axes[1].scatter(pred,yte-pred,alpha=.5); axes[1].axhline(0,color='red'); axes[1].set(xlabel='Predicted charges',ylabel='Residual')
        fig.tight_layout(); fig.savefig(ROOT/f'results/figures/{kind}_diagnostics.png'); plt.close(fig)
    fig,ax=plt.subplots()
    for kind in ['ridge','lasso']:
        RocCurveDisplay.from_predictions(yte>=threshold,predictions[kind+'_predicted_charges'],name=kind,ax=ax)
    fig.tight_layout(); fig.savefig(ROOT/'results/figures/roc_curves.png'); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(ROOT/'results/model_comparison.csv',index=False)
    predictions.to_csv(ROOT/'results/test_predictions.csv',index=False)
    fig,ax=plt.subplots(); metrics.set_index('model')[['MAE','RMSE']].plot.bar(ax=ax,rot=0)
    ax.set_ylabel('Charge units'); fig.tight_layout(); fig.savefig(ROOT/'results/figures/model_comparison.png'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4)); df.charges.hist(bins=35,ax=axes[0]); axes[0].set_title('Charge distribution')
    df.boxplot(column='charges',by='smoker',ax=axes[1]); fig.suptitle('Dataset exploration (descriptive only)'); fig.tight_layout(); fig.savefig(ROOT/'results/figures/data_exploration.png'); plt.close(fig)
    winner=min(cv_scores,key=cv_scores.get)
    metadata={'seed':42,'train_rows':len(train),'test_rows':len(test),'high_cost_threshold':threshold,
      'best_alphas':selected,'cv_RMSE':cv_scores,'recommended_model_by_cv':winner,
      'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (ROOT/'results/run_metadata.json').write_text(json.dumps(metadata,indent=2))
    report=['# Experiment results','',f'Train: {len(train)}; test: {len(test)}. Recommended model by training CV RMSE: **{winner}**.',
      '',f'High-cost threshold = training-set 75th percentile = **{threshold:.2f}** charge units.',
      '', '| Model | MAE | RMSE | R? | Accuracy* | Precision* | Recall* | F1* | ROC AUC* |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows: report.append('| '+r['model']+' | '+' | '.join(f'{r[k]:.4f}' for k in ['MAE','RMSE','R2','accuracy','precision','recall','F1','ROC_AUC'])+' |')
    report+=['','*Classification metrics describe a secondary threshold-based high-cost task, not regression accuracy. AUC uses continuous predicted costs, not probabilities.',
      '',f'Best alpha: {selected}. Mean five-fold CV RMSE: {cv_scores}.',
      '', 'Ridge uses an L2 penalty; Lasso uses L1 and can set coefficients to zero. Both use identical raw features, splits, preprocessing and tuning grids.',
      '', 'Inspect residual plots for nonlinearity and heteroscedasticity. A single random holdout does not establish deployment performance. Training CV selects the recommendation; the test set is reserved for final reporting.']
    (ROOT/'results/RESULTS.md').write_text('\n'.join(report),encoding='utf-8')
    print(metrics.to_string(index=False)); print(json.dumps(metadata,indent=2))
if __name__=='__main__': run()
