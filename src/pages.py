import pandas as pd
import streamlit as st
import plotly.express as px
from .advanced import ROOT, metrics_at, financial, history, review, log, explain
from .predict import score

def render(page,name,bundle,hero,chart):
    cutoff=float(bundle['threshold']); path=ROOT/'reports'/('validation_'+name.replace(' ','_')+'.csv')
    if page in ('Threshold lab','Financial impact'):
        hero(page,'Validation-only scenario analysis • does not change the deployed threshold.')
        if not path.exists(): st.info('Run python -m src.prepare_advanced first.'); return
        df=pd.read_csv(path); t=st.slider('Scenario threshold (%)',0.,100.,cutoff*100,step=.01)/100
        m=metrics_at(df.Class,df.score,t)
        if page=='Threshold lab':
            for c,k in zip(st.columns(4),['Precision','Recall','F1','FPR']): c.metric(k,f'{m[k]:.2%}')
            chart(px.imshow([[m['TN'],m['FP']],[m['FN'],m['TP']]],text_auto=True,x=['Legitimate','Fraud'],y=['Legitimate','Fraud'],labels={'x':'Predicted','y':'Actual'},color_continuous_scale='Blues'))
            st.write(f"False alarms: {m['FP']:,} · Missed fraud: {m['FN']:,}")
            grid=pd.DataFrame([dict(Threshold=i/100,**metrics_at(df.Class,df.score,i/100)) for i in range(101)])
            chart(px.line(grid,x='Threshold',y=['Precision','Recall','F1']))
            st.download_button('Download threshold sweep',grid.to_csv(index=False),'thresholds.csv')
        else:
            cost=st.number_input('Review cost (dataset monetary units)',min_value=0.,value=5.); recovery=st.slider('Assumed prevented fraction (%)',0,100,80)/100
            f=financial(df,t,cost,recovery)
            for c,(k,v) in zip(st.columns(4),f.items()): c.metric(k.title(),f'{v:,.2f}')
            st.caption('Hypothetical benefit = detected fraud amount × prevented fraction − review costs for all flags. Not actual savings.')
    elif page=='Class imbalance':
        hero(page,'Controlled Logistic Regression experiment; resampling only on training data.')
        p=ROOT/'reports/imbalance.csv'
        if not p.exists(): st.info('Run python -m src.imbalance first.'); return
        df=pd.read_csv(p); st.dataframe(df,use_container_width=True,hide_index=True); chart(px.bar(df,x='Technique',y=['Test_AP','Precision','Recall','F1'],barmode='group')); st.download_button('Download comparison',df.to_csv(index=False),'imbalance.csv')
    elif page=='Explainable AI':
        hero(page,'SHAP contributions for a held-out transaction.')
        p=ROOT/'data/demo_transactions.csv'
        if not p.exists(): st.info('Train models first.'); return
        df=pd.read_csv(p); i=st.selectbox('Example row',range(len(df)),format_func=lambda i:f"Row {i+1} · actual class {df.iloc[i].Class}")
        if st.button('Explain prediction'):
            try:
                with st.spinner('Calculating SHAP values'): result=explain(bundle,df.iloc[[i]])
                result=result.head(15).sort_values('Contribution'); result['Direction']=result.Contribution.map(lambda x:'Increases output' if x>0 else 'Decreases output'); chart(px.bar(result,x='Contribution',y='Feature',color='Direction',orientation='h',color_discrete_map={'Increases output':'#be123c','Decreases output':'#0f766e'})); st.dataframe(result,hide_index=True)
                st.metric('Risk score',f"{score(bundle,df.iloc[[i]]).risk_score.iloc[0]:.4f}")
            except Exception as e: st.error(f'SHAP unavailable: {e}')
        st.caption('Contributions are in model output units (often log odds), not percentage points. PCA features have no known original meaning.')
    elif page=='Transaction history':
        hero(page,'Local audit log of submitted predictions and simulated transactions.')
        df=history(); q=st.text_input('Search history'); view=st.selectbox('Status',['All','Flagged','Not flagged']); shown=df
        if view!='All': shown=shown[shown.flagged==int(view=='Flagged')]
        if q: shown=shown[shown.astype(str).apply(lambda c:c.str.contains(q,case=False,regex=False)).any(axis=1)]
        st.dataframe(shown,hide_index=True,use_container_width=True); st.download_button('Export history',shown.to_csv(index=False),'history.csv')
        if not shown.empty:
            id=st.selectbox('Review record',shown.id); status=st.selectbox('Review status',['Pending','Investigated','Dismissed']);
            if st.button('Save review'): review(id,status); st.rerun()
    elif page=='Live simulation':
        hero(page,'Replay held-out transactions; not a live bank connection.')
        p=ROOT/'data/simulation_transactions.csv'
        if not p.exists(): st.info('Run python -m src.prepare_advanced first.'); return
        df=pd.read_csv(p); key='sim_'+name; state=st.session_state.setdefault(key,{'pos':0,'running':False,'rows':[]}); speed=st.slider('Transactions per tick',1,20,3); a,b,c=st.columns(3)
        if a.button('Start / resume'): state['running']=True
        if b.button('Pause'): state['running']=False
        if c.button('Reset'): state.update(pos=0,running=False,rows=[])
        @st.fragment(run_every=1 if state['running'] else None)
        def tick():
            if state['running'] and state['pos']<len(df):
                batch=score(bundle,df.iloc[state['pos']:state['pos']+speed]); log(batch,name,cutoff,'simulation'); state['rows'].extend(batch[['Amount','risk_score','flagged','Class']].to_dict('records')); state['pos']+=len(batch)
            if state['pos']>=len(df): state['running']=False
            rows=pd.DataFrame(state['rows']); st.metric('Processed',state['pos']);
            if not rows.empty:
                st.metric('Flagged',int(rows.flagged.sum())); st.dataframe(rows.tail(30).iloc[::-1],hide_index=True,use_container_width=True)
                if rows.tail(speed).flagged.any(): st.warning('Recent transaction flagged for review.')
            if not state['running']: st.caption('Paused or completed.')
        tick()
    elif page=='Reports':
        hero(page,'Download generated evaluation artifacts.')
        for p in sorted((ROOT/'reports').glob('*')):
            if p.suffix in ('.csv','.png','.json') and not p.name.startswith('validation_'): st.download_button(p.name,p.read_bytes(),p.name,key=p.name)
