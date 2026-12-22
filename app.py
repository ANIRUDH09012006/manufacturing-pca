"""Explore saved PCA benchmark artifacts."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def table(path, fields):
    try:
        frame = pd.read_csv(path, usecols=fields)
    except (OSError, ValueError):
        st.info(f'{path.name} is unavailable for this run.')
        return None
    if frame.empty:
        st.info(f'{path.name} has no records.')
        return None
    return frame


st.set_page_config(page_title='Manufacturing PCA', layout='wide')
st.title('Manufacturing PCA')
root = Path(os.environ.get('SECOM_RUNS', 'outputs/runs'))
runs = sorted(root.glob('*/manifest.json'), reverse=True)
if not runs:
    st.info('Generate a run with the SECOM benchmark CLI.')
    st.stop()

choices = {path.parent.name: path.parent for path in runs}
choice = choices[st.sidebar.selectbox('Run', tuple(choices))]
try:
    manifest = json.loads((choice / 'manifest.json').read_text())
    metrics = json.loads((choice / 'metrics.json').read_text())
    if manifest.get('schema_version', 0) >= 3 and manifest.get('config') != metrics:
        raise ValueError('Benchmark manifest and metrics disagree')
    summary = (metrics['raw_features'], metrics['clean_features'], metrics['k'])
except (OSError, ValueError, TypeError, KeyError):
    st.error('This run has incomplete or unreadable metrics.')
    st.stop()
st.caption(f"{manifest.get('mode', 'unknown')} · {manifest.get('run_id', choice.name)}")
for col, label, value in zip(st.columns(3), ['Raw features', 'Clean features', 'PCA components'], summary):
    col.metric(label, value)

st.subheader('Explained variance')
variance = table(choice / 'explained_variance.csv', ['component', 'individual_ratio', 'cumulative_ratio'])
if variance is not None:
    fig = px.line(variance, x='component', y='cumulative_ratio', labels={'cumulative_ratio': 'Training variance retained'})
    fig.add_hline(y=.95, line_dash='dot')
    st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(px.line(variance, x='component', y='individual_ratio'), use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader('First-component loadings')
    loadings = table(choice / 'loadings.csv', ['sensor', 'PC1'])
    if loadings is not None:
        strongest = loadings.loc[loadings.PC1.abs().nlargest(20).index]
        st.dataframe(strongest, hide_index=True, use_container_width=True)
with right:
    st.subheader('Reconstruction by split')
    error = table(choice / 'reconstruction_by_split.csv', ['split', 'mean_mse', 'rows'])
    if error is not None:
        st.plotly_chart(px.bar(error, x='split', y='mean_mse',
                               labels={'mean_mse': 'Standardized mean squared error'}), use_container_width=True)

if metrics['k'] >= 2:
    st.subheader('Held-out sensor scores')
    scores = table(choice / 'split_scores.csv', ['split', 'label', 'PC1', 'PC2'])
    if scores is not None:
        heldout = scores.loc[scores.split.eq('test')].copy()
        heldout['label'] = heldout.label.map({-1: 'Pass', 1: 'Fail'})
        st.plotly_chart(px.scatter(heldout, x='PC1', y='PC2', color='label'), use_container_width=True)

st.subheader('Classifier comparison')
results = pd.DataFrame(metrics.get('classifier_comparison', {})).T
measures = {'balanced_accuracy': 'Balanced accuracy', 'pr_auc': 'Average precision'}
if set(measures) <= set(results):
    results.index = [row.get('model_id', name) for name, row in
                     metrics['classifier_comparison'].items()]
    st.bar_chart(results[list(measures)].rename(columns=measures))
else:
    st.info('Classifier metrics are unavailable for this run.')
