"""Synthetic research simulator. Never connect to physical equipment."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ['flow','doc','uv254','nitrite','temperature','ozone','pac','previous']

def mechanistic(x):
    """Illustrative first-order exposure model; coefficients are not calibrated."""
    x = np.asarray(x, dtype=float)
    flow, doc, uv, nitrite, temp, ozone, pac, previous = np.moveaxis(x,-1,0)
    exposure = np.maximum(ozone-1.5*nitrite,0)/np.maximum(doc,1)
    steady = 1-np.exp(- (2.6*exposure + .045*pac)*np.clip(500/flow,.5,1.5))
    return np.clip(.35*previous+.65*steady,0,1)

def plant(x):
    x=np.asarray(x,dtype=float)
    base=mechanistic(x)
    return np.clip(base + .06*np.tanh((x[...,2]-20)/8)*np.minimum(x[...,5]/5,1) + .025*np.sin(x[...,4]/4)*np.minimum(x[...,6]/10,1),0,1)

def generate(n=3000, seed=42):
    rng=np.random.default_rng(seed); t=np.arange(n)
    flow=np.clip(500+130*np.sin(t*2*np.pi/24)+rng.normal(0,35,n),200,850)
    doc=np.clip(8+2*np.sin(t*2*np.pi/72)+rng.normal(0,.6,n),3,15)
    uv=2.5*doc+rng.normal(0,1,n)
    nitrite=np.clip(.25+.2*np.sin(t/30)+rng.normal(0,.08,n),0,1)
    temp=17+3*np.sin(t/200)
    ozone=rng.uniform(0,12,n); pac=rng.uniform(0,20,n)
    rows=[]; previous=0.
    for i in range(n):
        x=[flow[i],doc[i],uv[i],nitrite[i],temp[i],ozone[i],pac[i],previous]
        y=float(plant(x)); rows.append(x+[np.clip(y+rng.normal(0,.012),0,1)]); previous=y
    df=pd.DataFrame(rows,columns=FEATURES+['removal']); df.insert(0,'timestamp',pd.date_range('2025-01-01',periods=n,freq='h'))
    return df

class Models:
    def fit(self, df):
        x=df[FEATURES].to_numpy(); y=df.removal.to_numpy()
        self.imputer=SimpleImputer(strategy='median').fit(x)
        x=self.imputer.transform(x)
        self.ml=RandomForestRegressor(n_estimators=80,min_samples_leaf=4,random_state=42,n_jobs=-1).fit(x,y)
        self.residual=RandomForestRegressor(n_estimators=60,min_samples_leaf=8,random_state=42,n_jobs=-1).fit(x,y-mechanistic(x))
        return self
    def predict(self,x,kind='hybrid'):
        x=self.imputer.transform(np.atleast_2d(x))
        if kind=='mechanistic': y=mechanistic(x)
        elif kind=='ml': y=self.ml.predict(x)
        elif kind=='hybrid': y=mechanistic(x)+self.residual.predict(x)
        else: raise ValueError(kind)
        return np.clip(y,0,1)

def evaluate(models,df):
    return pd.DataFrame([dict(model=k,MAE=mean_absolute_error(df.removal,p),RMSE=mean_squared_error(df.removal,p)**.5,R2=r2_score(df.removal,p)) for k in ['mechanistic','ml','hybrid'] for p in [models.predict(df[FEATURES].to_numpy(),k)]])

def choose(models, forecast, previous, last, target=.8):
    """Receding horizon grid search over constant action sequences, soft target."""
    actions=np.array([(o,p) for o in np.linspace(0,12,13) for p in np.linspace(0,20,11)])
    state=np.full(len(actions),previous); cost=np.zeros(len(actions))
    for row in forecast:
        x=np.column_stack([np.tile(row[:5],(len(actions),1)),actions,state])
        state=models.predict(x)
        cost+= 120*np.maximum(target-state,0)**2 + row[0]/500*(.12*actions[:,0]+.035*actions[:,1])
    cost+=.015*np.sum((actions-last)**2,axis=1)
    return actions[np.argmin(cost)]

def simulate(models,df,policy='predictive',target=.8,horizon=4):
    data=df[FEATURES].to_numpy(); previous=0.; last=np.array([6.,10.]); out=[]
    for i,row in enumerate(data):
        if policy=='predictive':
            # Persistence forecast: no access to future measurements.
            action=choose(models,np.tile(row,(horizon,1)),previous,last,target)
        elif policy=='fixed': action=np.array([6.,10.])
        else: raise ValueError(policy)
        x=np.r_[row[:5],action,previous]; previous=float(plant(x)); last=action
        ozone_kg=action[0]*row[0]/1000; pac_kg=action[1]*row[0]/1000
        out.append([df.timestamp.iloc[i],policy,previous,*action,ozone_kg,pac_kg,10*ozone_kg,previous>=target])
    return pd.DataFrame(out,columns=['timestamp','policy','removal','ozone','pac','ozone_kg','pac_kg','energy_kwh','target_met'])
