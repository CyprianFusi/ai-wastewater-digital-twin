import streamlit as st
import pandas as pd
from pathlib import Path
from twin import Models, generate, FEATURES
st.set_page_config(page_title='Wastewater Digital Twin',layout='wide')
st.title('AI-Powered Wastewater Treatment Digital Twin')
st.warning('Synthetic research demonstration only. Not validated for plant operation or compliance.')
@st.cache_resource
def model(): return Models().fit(generate().iloc[:2400])
m=model()
st.sidebar.header('Simulated operating conditions')
vals=[st.sidebar.slider(name,float(lo),float(hi),float(default)) for name,lo,hi,default in [('Flow (m³/h)',200,850,500),('DOC (mg/L)',3,15,8),('UV254 (1/m)',5,40,20),('Nitrite (mg N/L)',0,1,.25),('Temperature (°C)',10,25,17),('Ozone (mg/L)',0,12,6),('PAC (mg/L)',0,20,10),('Previous removal fraction',0,1,.8)]]
a,b,c=st.columns(3)
for col,k in zip([a,b,c],['mechanistic','ml','hybrid']): col.metric(k.title()+' predicted removal',f'{100*m.predict(vals,k)[0]:.1f}%')
st.subheader('Dose sensitivity (synthetic)')
rows=[]
for dose in range(13):
    x=vals.copy(); x[5]=dose; rows.append({'ozone':dose,**{k:float(m.predict(x,k)[0]) for k in ['mechanistic','ml','hybrid']}})
st.line_chart(pd.DataFrame(rows).set_index('ozone'))
for file in ['model_metrics','control_summary','feature_importance']:
    path=Path('results')/(file+'.csv')
    if path.exists(): st.subheader(file.replace('_',' ').title()); st.dataframe(pd.read_csv(path))
if Path('results/control.csv').exists():
    st.subheader('Closed-loop comparison'); d=pd.read_csv('results/control.csv'); st.line_chart(d.pivot(index='timestamp',columns='policy',values='removal'))
else: st.info('Run python run.py to generate experiment results.')
