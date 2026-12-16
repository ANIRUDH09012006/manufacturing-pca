from pathlib import Path
import json
import pandas as pd
import streamlit as st
st.set_page_config(page_title='Manufacturing PCA',layout='wide')
st.title('Manufacturing PCA')
runs=sorted(Path('outputs/runs').glob('*/manifest.json'),reverse=True)
if not runs:
    st.info('Run the CLI first: python -m src.cli run --mode fixture --data tests/fixtures/generated')
    st.stop()
choice=st.sidebar.selectbox('Run',[p.parent for p in runs]); manifest=json.loads((choice/'manifest.json').read_text()); metrics=json.loads((choice/'metrics.json').read_text())
st.caption(f"Mode: {manifest.get('mode')} · Status: {manifest.get('status')}")
a,b,c=st.columns(3); a.metric('Raw features',metrics['raw_features']); b.metric('Clean features',metrics['clean_features']); c.metric('PCA components',metrics['k'])
st.subheader('Variance'); variance=pd.read_csv(choice/'explained_variance.csv'); st.line_chart(variance.set_index('component')['cumulative_ratio']); st.dataframe(variance.head(20),use_container_width=True)
st.subheader('Top PCA loadings'); st.dataframe(pd.read_csv(choice/'loadings.csv'),use_container_width=True)
st.subheader('Classifier comparison'); st.json(metrics.get('classifier_comparison',{}))
