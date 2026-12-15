from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.predict import score
from src.advanced import log
from src.pages import render

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='FraudShield | Risk Intelligence', page_icon='🛡️', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1440px; padding-top: 2.5rem; padding-bottom: 3rem;}
.stApp, [data-testid="stAppViewContainer"] {background:#f1f5f9;color:#172b4d;}
[data-testid="stHeader"] {background:#f1f5f9;}
[data-testid="stSidebar"] {background:#e5edf5;border-right:1px solid #cbd5e1;}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #cbd5e1;border-radius:14px;padding:18px;box-shadow:0 2px 5px #172b4d0a;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {color:#475569 !important;font-weight:600;}
[data-testid="stMetricValue"] {color:#172b4d !important;font-size:clamp(1.25rem,2vw,1.85rem);font-weight:700;}
[data-testid="stCaptionContainer"] p {color:#475569;}
.hero {background:#ffffff;border:1px solid #cbd5e1;border-left:5px solid #0369a1;border-radius:14px;padding:24px;margin-bottom:20px;}
.hero h2 {margin:0;padding:0;color:#172b4d;font-size:1.8rem;}.hero p {margin:8px 0 0;color:#475569;font-size:1rem;}
.stButton button,.stDownloadButton button {border-radius:9px;font-weight:600;}
[data-testid="stPlotlyChart"] {background:#ffffff;border:1px solid #cbd5e1;border-radius:14px;padding:8px;}
[data-testid="stForm"] {background:#ffffff;border:1px solid #cbd5e1;border-radius:14px;padding:20px;}
</style>''', unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h2>{title}</h2><p>{subtitle}</p></div>',unsafe_allow_html=True)

def chart(fig):
    fig.update_layout(template='plotly_white',paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(color='#172b4d',size=13),colorway=['#0369a1','#0f766e','#b45309','#be123c'],margin=dict(l=40,r=30,t=65,b=65),legend=dict(orientation='h',y=-.22))
    st.plotly_chart(fig,use_container_width=True,theme=None)

def search_rows(frame, query):
    query=query.strip().casefold()
    if not query: return frame
    if query in ('flagged','not flagged'):
        return frame[frame['Status'].str.casefold()==query]
    mask=pd.Series(False,index=frame.index)
    for c in frame.columns:
        values=frame[c]
        mask |= values.astype(str).str.contains(query,case=False,regex=False,na=False)
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            for digits in ([2,4] if c=='risk_score' else [4,2]):
                mask |= values.map(lambda v: f'{v:.{digits}f}').str.contains(query,regex=False,na=False)
    return frame[mask]

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

@st.cache_data
def load_demo(path, modified):
    return pd.read_csv(path)

st.sidebar.title('🛡️ FraudShield')
st.sidebar.caption('RISK INTELLIGENCE / V4.0')
page=st.sidebar.radio('Workspace',['Overview','Model performance','Single transaction','Batch scanning','Threshold lab','Explainable AI','Class imbalance','Financial impact','Live simulation','Transaction history','Reports','Help & setup'])
st.sidebar.divider()
report_path=ROOT/'reports/metrics.json'
if not report_path.exists():
    hero('Welcome to FraudShield','Your fraud analytics workspace is ready for training.')
    st.warning('No training report found. Run the following command from the project folder.')
    st.code('python -m src.train',language='bash'); st.stop()
try:
    report=json.loads(report_path.read_text())
    metrics=pd.DataFrame(report['metrics'])
    names=metrics['model'].tolist()
    name=st.sidebar.selectbox('Active model',names,index=names.index(report['best']))
except (ValueError,KeyError,OSError) as e:
    st.error(f'Unable to read training report: {e}'); st.stop()
row=metrics.set_index('model').loc[name]
threshold=float(row['threshold'])
st.sidebar.metric('Decision threshold',f'{threshold*100:.2f} / 100')
st.sidebar.caption('Recommended model: '+report['best'])
st.sidebar.caption('Scores at or above the threshold are flagged for review.')
st.sidebar.divider()
st.sidebar.caption('ML-03 • FinTech research prototype')

def get_bundle():
    path=ROOT/'models'/(name.replace(' ','_')+'.joblib')
    try:
        return load_model(str(path),path.stat().st_mtime_ns)
    except Exception as e:
        st.error(f'Model could not be loaded: {e}'); st.info('Check your saved models and Python environment.'); st.stop()

def demo_data():
    path=ROOT/'data/demo_transactions.csv'
    try: return load_demo(str(path),path.stat().st_mtime_ns)
    except (OSError,ValueError): return pd.DataFrame()

if page=='Overview':
    hero('Fraud monitoring overview','Explore transaction distribution and the performance of your trained models.')
    c=report['counts']; normal=c['0']; fraud=c['1']; total=normal+fraud
    for col,label,value in zip(st.columns(4),['Total transactions','Legitimate','Fraudulent','Fraud rate'],[f'{total:,}',f'{normal:,}',f'{fraud:,}',f'{100*fraud/total:.3f}%']): col.metric(label,value)
    a,b=st.columns(2)
    with a:
        chart(px.pie(names=['Legitimate','Fraud'],values=[normal,fraud],hole=.72,title='Transaction composition',color_discrete_sequence=['#0f766e','#be123c']))
    with b:
        chart(px.bar(x=['Legitimate','Fraud'],y=[normal,fraud],log_y=True,title='Class imbalance · log scale',labels={'x':'Class','y':'Transactions'},color=['Legitimate','Fraud'],color_discrete_sequence=['#0f766e','#be123c']))
    st.caption('Counts are calculated after duplicate removal during training.')
    st.subheader('Active model snapshot — '+name)
    for col,key,label in zip(st.columns(4),['precision','recall','f1','average_precision'],['Precision','Recall','F1 score','Average precision']): col.metric(label,f'{row[key]:.2%}')
    st.info('Fraud is rare. Accuracy alone can hide missed fraud; use precision, recall and average precision.')
    st.markdown('**How to interpret these metrics**')
    st.write('Precision: share of flagged transactions that were fraud. Recall: share of actual fraud detected. F1: balance of precision and recall. Average precision: summarizes the precision–recall curve.')
elif page=='Model performance':
    hero('Model evaluation','Compare held-out test results and understand the false-alarm trade-off.')
    for col,key,label in zip(st.columns(4),['precision','recall','f1','roc_auc'],['Precision','Recall','F1 score','ROC-AUC']): col.metric(label,f'{row[key]:.2%}')
    fields=['model','precision','recall','f1','average_precision','roc_auc']
    chart(px.bar(metrics.melt(id_vars='model',value_vars=fields[1:],var_name='Metric',value_name='Score'),x='Metric',y='Score',color='model',barmode='group',title='Model comparison'))
    st.dataframe(metrics[fields].round(4),hide_index=True,use_container_width=True)
    st.download_button('Download model comparison',metrics.to_csv(index=False),'model_comparison.csv','text/csv')
    a,b=st.columns(2)
    with a:
        fig=go.Figure()
        for label,c in report['curves'].items(): fig.add_scatter(x=c['recall'],y=c['precision'],name=label,mode='lines')
        fig.add_hline(y=report['test_fraud_rate'],line_dash='dash',annotation_text='Random baseline')
        fig.update_layout(title='Precision–recall curves',xaxis_title='Recall',yaxis_title='Precision'); chart(fig)
    with b:
        matrix=report['matrices'][name]
        chart(px.imshow(matrix,text_auto=True,x=['Legitimate','Fraud'],y=['Legitimate','Fraud'],labels={'x':'Predicted','y':'Actual'},title='Confusion matrix',color_continuous_scale='Teal'))
    tn,fp=matrix[0]; fn,tp=matrix[1]
    for col,label,value in zip(st.columns(4),['Correct legitimate','False alarms','Missed fraud','Detected fraud'],[tn,fp,fn,tp]): col.metric(label,f'{value:,}')
    st.write('False alarms are legitimate transactions flagged by the model; missed fraud is fraud not flagged. Rows of the matrix are actual labels; columns are predictions.')
    st.caption('Model selection: validation average precision. Threshold selection: validation F1. Metrics shown here use held-out test data.')
elif page=='Single transaction':
    hero('Transaction investigation','Analyze a held-out example or enter your own anonymized transaction features.')
    bundle=get_bundle(); demo=demo_data(); features=bundle['features']
    choices=['Manual entry']+[f'Example {i+1} · '+('Fraud' if demo.iloc[i].get('Class')==1 else 'Legitimate' if demo.iloc[i].get('Class')==0 else 'Unlabeled') for i in range(len(demo))]
    choice=st.selectbox('Transaction source',choices,index=1 if len(choices)>1 else 0)
    idx=choices.index(choice)-1
    defaults=demo.iloc[idx].to_dict() if idx>=0 else {}
    if demo.empty: st.info('No demo CSV found. Manual entry remains available.')
    context=(name,choice)
    with st.form('single_form'):
        values={}; cols=st.columns(2)
        for i,f in enumerate(['Time','Amount']):
            if f in features: values[f]=cols[i].number_input(f,value=float(defaults.get(f,0)),format='%.10f',key=f'{choice}:{f}')
        with st.expander('Anonymized features V1–V28',expanded=idx<0):
            cols=st.columns(4)
            for i,f in enumerate(f for f in features if f not in values): values[f]=cols[i%4].number_input(f,value=float(defaults.get(f,0)),format='%.10f',key=f'{choice}:{f}')
        submit=st.form_submit_button('Analyze transaction',type='primary',use_container_width=True)
    if submit:
        st.session_state.pop('single_result',None)
        try:
            if any(values.get(f,0)<0 for f in ['Time','Amount']): raise ValueError('Time and Amount must be nonnegative.')
            scored=score(bundle,pd.DataFrame([values]))
            log(scored,name,bundle['threshold'],'single')
            result=scored.iloc[0]
            st.session_state['single_result']=(context,float(result.risk_score),bool(result.flagged),float(bundle['threshold'])*100,defaults.get('Class') if idx>=0 else None)
        except Exception as e: st.error(f'Prediction failed: {e}')
    saved=st.session_state.get('single_result')
    if saved and saved[0]==context:
        _,risk,flagged,cutoff,actual=saved
        a,b=st.columns([1,1])
        with a:
            st.metric('Model risk score (0–100)', f'{risk:.4f}')
            fig=go.Figure(go.Indicator(mode='gauge',value=risk,gauge={
                'axis':{'range':[0,100],'tickvals':[0,20,40,60,80,100],'tickfont':{'size':12,'color':'#475569'}},
                'bgcolor':'#ffffff','bordercolor':'#94a3b8',
                'bar':{'color':'#be123c' if flagged else '#0f766e','thickness':.45},
                'steps':[{'range':[0,cutoff],'color':'#d1fae5'},{'range':[cutoff,100],'color':'#fecdd3'}],
                'threshold':{'line':{'color':'#b45309','width':5},'value':cutoff}},
                domain={'x':[.12,.88],'y':[.08,.88]}))
            fig.update_layout(template='plotly_white',paper_bgcolor='#ffffff',font={'color':'#172b4d'},height=280,margin={'l':40,'r':40,'t':20,'b':35})
            st.plotly_chart(fig,use_container_width=True,theme=None,config={'displayModeBar':False})
            st.caption('Amber marker = decision threshold. Scale: 0–100.')
        with b:
            st.subheader('Assessment')
            if flagged: st.error('Flagged for manual investigation')
            else: st.success('Not flagged at the model threshold')
            st.metric('Decision threshold',f'{cutoff:.2f} / 100')
            st.metric('Risk score',f'{risk:.4f} / 100')
            st.write('**Active model:** '+name)
            st.write('**Recommended action:** '+('Send for manual investigation.' if flagged else 'Routine processing subject to normal controls.'))
            st.caption('Green region: below threshold. Red region: at or above threshold. Amber marker: decision threshold. Scores are not calibrated probabilities.')
            if actual in (0,1): st.write('Example label: '+('Fraud' if actual==1 else 'Legitimate')+' (before any manual edits)')
            st.caption('Result reflects the last submitted inputs, not unsaved edits.')
elif page=='Batch scanning':
    hero('Batch transaction screening','Upload a CSV, prioritize flagged transactions and export your results.')
    bundle=get_bundle(); demo=demo_data()
    if not demo.empty: st.download_button('Download held-out example CSV',demo.to_csv(index=False),'demo_transactions.csv','text/csv')
    upload=st.file_uploader('Upload transaction CSV',type=['csv'])
    use_demo=st.checkbox('Use built-in example instead',disabled=demo.empty)
    if upload is not None or use_demo:
        import hashlib
        raw=demo.to_csv(index=False).encode() if use_demo else upload.getvalue()
        context=(name,hashlib.sha256(raw).hexdigest())
        if st.button('Scan transactions',type='primary'):
            st.session_state.pop('batch_result',None)
            try:
                import io
                frame=pd.read_csv(io.BytesIO(raw))
                with st.spinner('Scoring transactions...'): result=score(bundle,frame)
                log(result,name,bundle['threshold'],'batch')
                st.session_state['batch_result']=(context,result)
            except Exception as e: st.error(f'Unable to scan CSV: {e}')
        saved=st.session_state.get('batch_result')
        if saved and saved[0]==context:
            result=saved[1]; flagged=int(result.flagged.sum())
            for col,label,value in zip(st.columns(4),['Scanned','Flagged','Not flagged','Flag rate'],[len(result),flagged,len(result)-flagged,f'{flagged/len(result):.2%}']): col.metric(label,value)
            chart(px.histogram(result,x='risk_score',nbins=30,color='flagged',title='Risk score distribution',color_discrete_map={True:'#be123c',False:'#0f766e'}))
            view=st.radio('Filter results',['All','Flagged only','Not flagged'],horizontal=True,key='batch_filter')
            shown=result.copy().reset_index(drop=True)
            shown.insert(0,'Row number',range(1,len(shown)+1))
            shown['Status']=shown.flagged.map({True:'Flagged',False:'Not flagged'})
            if view!='All': shown=shown[shown.flagged==(view=='Flagged only')]
            query=st.text_input('Search rows',placeholder='e.g. 99.96, 65385, Flagged',key='batch_search').strip()
            if query:
                shown=search_rows(shown,query)
            shown=shown.sort_values('risk_score',ascending=False)
            st.caption(f'Showing {len(shown):,} of {len(result):,} transactions. Press Enter to apply search.')
            if shown.empty: st.info('No matching transactions. Clear the search or change the filter.')
            advanced=st.checkbox('Show all anonymized features',key='batch_advanced')
            ordered=['Row number','Status','risk_score']+[c for c in ['Amount','Time','Class'] if c in shown]
            if advanced: ordered += [c for c in shown.columns if c not in ordered+['flagged']]
            display=shown[ordered].copy()
            def status_style(v):
                return 'color: #be123c; font-weight: 700' if v=='Flagged' else 'color: #0f766e; font-weight: 700'
            def risk_style(col):
                return ['color: #be123c; font-weight: 700' if flag else 'color: #0f766e; font-weight: 700' for flag in shown.flagged]
            st.dataframe(display.style.map(status_style,subset=['Status']).apply(risk_style,subset=['risk_score']).format({'risk_score':'{:.2f}'}),hide_index=True,use_container_width=True,column_config={'risk_score':st.column_config.NumberColumn('Risk score',format='%.2f'),'Class':'Actual class'})
            st.download_button('Export all scored transactions',result.to_csv(index=False),'scored_transactions.csv','text/csv')
            st.download_button('Export filtered results',shown.drop(columns=['Row number','Status']).to_csv(index=False),'filtered_transactions.csv','text/csv')
    with st.expander('Required CSV format'): st.code(','.join(bundle['features'])); st.write('Class is optional and is not used as a prediction input.')
elif page!='Help & setup':
    render(page,name,get_bundle(),hero,chart)
else:
    hero('Help & setup','Understand the workflow and troubleshoot local setup.')
    st.markdown('**Start the application**'); st.code('source .venv/bin/activate\npython -m streamlit run app.py',language='bash')
    st.markdown('**Train only when models are missing or training changes**'); st.code('python -m src.train',language='bash')
    st.write('Time is elapsed seconds, Amount is the transaction amount, and V1–V28 are anonymized PCA features. Scores are not calibrated probabilities.')
st.divider(); st.caption('FraudShield 4.0 • Research prototype • Human review required; not an autonomous payment decision system.')
