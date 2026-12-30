"""Predict with a complete fitted preprocessing/model pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from train import clean_data, FEATURES, ROOT
p=argparse.ArgumentParser()
p.add_argument('--model',choices=['ridge','lasso'],default='ridge')
p.add_argument('--input',type=Path,required=True,help='CSV containing the six predictor columns')
p.add_argument('--output',type=Path,default=ROOT/'results/new_predictions.csv')
a=p.parse_args()
df=pd.read_csv(a.input)
# Reuse schema validation; placeholder target is excluded before prediction.
validated=clean_data(df.assign(charges=0))
if len(validated)!=len(df): raise ValueError('Input contains duplicate records; remove duplicates first.')
model=joblib.load(ROOT/f'models/{a.model}_pipeline.joblib')
df['predicted_charges']=model.predict(validated[FEATURES])
a.output.parent.mkdir(parents=True,exist_ok=True)
df.to_csv(a.output,index=False)
print(df.to_string(index=False))
