import numpy as np
from twin import generate, mechanistic, Models, simulate, FEATURES

def test_data():
    a=generate(100); assert a.equals(generate(100)); assert a.removal.between(0,1).all()

def test_monotonic():
    x=[500,8,20,.2,17,0,0,.5]; y=mechanistic(x); x[5]=8; assert mechanistic(x)>y

def test_control():
    d=generate(200); m=Models().fit(d.iloc[:150]); s=simulate(m,d.iloc[150:153]); assert s.removal.between(0,1).all(); assert s.ozone.between(0,12).all(); assert s.pac.between(0,20).all(); assert np.allclose(s.energy_kwh,10*s.ozone_kg)

def test_missing():
    d=generate(100); m=Models().fit(d); x=d[FEATURES].iloc[0].to_numpy(copy=True); x[1]=np.nan; assert np.isfinite(m.predict(x)).all()
