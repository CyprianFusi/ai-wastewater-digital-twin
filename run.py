from pathlib import Path
import argparse
import pandas as pd
from twin import generate, Models, evaluate, simulate, FEATURES
from sklearn.inspection import permutation_importance

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--steps',type=int,default=96); args=parser.parse_args()
    if not 1<=args.steps<=600: parser.error('steps must be 1–600')
    out=Path('results'); out.mkdir(exist_ok=True)
    df=generate(); df.to_csv(out/'synthetic_data.csv',index=False)
    train,test=df.iloc[:2400],df.iloc[2400:]; models=Models().fit(train)
    metrics=evaluate(models,test); metrics.to_csv(out/'model_metrics.csv',index=False)
    pred=test[['timestamp','removal']].copy()
    for k in ['mechanistic','ml','hybrid']: pred[k]=models.predict(test[FEATURES].to_numpy(),k)
    pred.to_csv(out/'predictions.csv',index=False)
    importance=permutation_importance(models.ml,test[FEATURES].to_numpy(),test.removal,n_repeats=3,random_state=42)
    pd.DataFrame({'feature':FEATURES,'importance':importance.importances_mean}).to_csv(out/'feature_importance.csv',index=False)
    sim=pd.concat([simulate(models,test.iloc[:args.steps],p) for p in ['fixed','predictive']]); sim.to_csv(out/'control.csv',index=False)
    summary=sim.groupby('policy').agg(mean_removal=('removal','mean'),target_fraction=('target_met','mean'),ozone_kg=('ozone_kg','sum'),pac_kg=('pac_kg','sum'),energy_kwh=('energy_kwh','sum')); summary.to_csv(out/'control_summary.csv')
    print(metrics.to_string(index=False)); print(summary.to_string())
if __name__=='__main__': main()
