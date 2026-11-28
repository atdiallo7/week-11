import pandas as pd
import plotly.express as px
import streamlit as st

from apputil import *

st.write(
'''
# Week 11: k-Means on Diamonds

Cluster the first `n` diamonds into `k` groups using the seven numerical
columns of seaborn's diamonds dataset, and see how long it takes.
''')

col1, col2 = st.columns(2)
n = col1.slider("Number of rows (n)", min_value=100,
                max_value=len(diamonds_numeric), value=5000, step=100)
k = col2.slider("Number of clusters (k)", min_value=2, max_value=20,
                value=5)

runtime = kmeans_timer(n, k, n_iter=1)
centroids, labels = kmeans_diamonds(n, k)

st.metric("Time for one k-means run", f"{runtime:.3f} s")

data = diamonds_numeric.iloc[:n].assign(cluster=labels.astype(str))
fig = px.scatter(data, x="carat", y="price", color="cluster",
                 opacity=0.6, title=f"{k} clusters of {n:,} diamonds")
st.plotly_chart(fig)

st.write("**Cluster centroids**")
st.dataframe(
    pd.DataFrame(centroids, columns=diamonds_numeric.columns).round(2))
