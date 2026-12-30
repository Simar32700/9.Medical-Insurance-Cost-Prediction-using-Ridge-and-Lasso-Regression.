import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from train import clean_data, make_pipeline, FEATURES, ROOT
class PipelineTests(unittest.TestCase):
    def test_cleaning(self):
        raw=pd.read_csv(ROOT/'data/raw/insurance.csv')
        cleaned=clean_data(pd.concat([raw,raw.iloc[:1]],ignore_index=True))
        self.assertEqual(len(cleaned),len(raw.drop_duplicates()))
        bad=raw.copy(); bad.loc[0,'bmi']=-1
        with self.assertRaises(ValueError): clean_data(bad)
    def test_missing_and_unseen_predictors(self):
        df=clean_data(pd.read_csv(ROOT/'data/raw/insurance.csv'))
        sample=df.iloc[:2][FEATURES].copy(); sample.loc[0,'bmi']=np.nan
        sample.loc[1,'region']='unseen_region'
        for kind in ['ridge','lasso']:
            model=make_pipeline(kind).fit(df[FEATURES],df.charges)
            self.assertTrue(np.isfinite(model.predict(sample)).all())
if __name__=='__main__': unittest.main()
