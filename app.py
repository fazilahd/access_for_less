# app.py
import streamlit as st
import pandas as pd
import geopandas as gpd
import plotly.express as px
import numpy as np

df = pd.read_csv("Access_to_Everyday_Life_Dataset.csv")

df = df.rename(columns={
    'geometry/coordinates/0': 'longitude',
    'geometry/coordinates/1': 'latitude',
    'properties/attribute_id': 'attribute_id',
    'properties/label_type': 'label_type',
    'properties/neighborhood': 'neighborhood',
    'properties/severity': 'severity',
    'properties/is_temporary': 'is_temporary'
})

df['severity'] = pd.to_numeric(df['severity'], errors='coerce')
df['is_temporary'] = df['is_temporary'].astype(bool)
df = df.dropna(subset=['latitude','longitude'])

label_weights = {'SurfaceProblem':1.0,'Obstacle':1.2,'NoCurbRamp':1.5,'CurbRamp':1.3}
df['label_weight'] = df['label_type'].map(label_weights).fillna(1.0)
df['permanence_weight'] = df['is_temporary'].apply(lambda x: 0.5 if x else 1.0)
df['impact_score'] = df['severity'] * df['label_weight'] * df['permanence_weight']

gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df.longitude, df.latitude),
    crs='EPSG:4326'
)

neighborhood_stats = (
    gdf.groupby('neighborhood')
    .agg(
        total_barriers=('impact_score', 'count'),
        avg_severity=('severity','mean'),
        avg_impact=('impact_score','mean'),
        permanent_ratio=('is_temporary', lambda x: 1 - x.mean())
    ).reset_index()
)
neighborhood_stats['mobility_friction_score'] = neighborhood_stats['avg_impact'] * neighborhood_stats['total_barriers'].apply(lambda x: np.log1p(x))
st

st.sidebar.title("Filters")
selected_neighborhoods = st.sidebar.multiselect(
    "Select Neighborhood(s)",
    options=df['neighborhood'].unique(),
    default=df['neighborhood'].unique()
)

filtered_gdf = gdf[gdf['neighborhood'].isin(selected_neighborhoods)]
filtered_stats = neighborhood_stats[neighborhood_stats['neighborhood'].isin(selected_neighborhoods)]

st.title("Seattle Sidewalk Accessibility Dashboard")
st.markdown("""
This dashboard visualizes **accessibility barriers and mobility friction** across Seattle neighborhoods.
Use the filters on the sidebar to explore specific neighborhoods.
""")

fig1 = px.bar(
    filtered_stats.sort_values('total_barriers', ascending=False),
    x='neighborhood',
    y='total_barriers',
    text='total_barriers',
    title='Neighborhoods with the Highest Accessibility Barriers',
    labels={'total_barriers':'Number of Barriers','neighborhood':'Neighborhood'},
    color='total_barriers',
    color_continuous_scale='Blues'
)
st.plotly_chart(fig1, use_container_width=True)

top_severe = filtered_gdf.sort_values('impact_score', ascending=False).head(100)  # top 100 severe points
fig2 = px.scatter_mapbox(
    top_severe,
    lat='latitude',
    lon='longitude',
    color='impact_score',
    size='impact_score',
    hover_data=['neighborhood','label_type','severity'],
    title='Locations of the Most Severe Sidewalk Accessibility Problems',
    color_continuous_scale='Reds',
    zoom=10,
    height=500
)
fig2.update_layout(mapbox_style='open-street-map')
st.plotly_chart(fig2, use_container_width=True)

barrier_counts = filtered_gdf['label_type'].value_counts().reset_index()
barrier_counts.columns = ['label_type','count']

fig3 = px.bar(
    barrier_counts,
    x='count',
    y='label_type',
    orientation='h',
    text='count',
    title='Most Common Types of Accessibility Barriers in Seattle',
    labels={'count':'Number of Barriers','label_type':'Barrier Type'},
    color='count',
    color_continuous_scale='Viridis'
)
st.plotly_chart(fig3, use_container_width=True)

temp_perm = filtered_gdf.groupby(['neighborhood','is_temporary'])['impact_score'].sum().reset_index()
temp_perm['Barrier Type'] = temp_perm['is_temporary'].map({True:'Temporary', False:'Permanent'})

fig4 = px.bar(
    temp_perm,
    x='neighborhood',
    y='impact_score',
    color='Barrier Type',
    text='impact_score',
    title='Temporary vs Permanent Barrier Impact by Neighborhood',
    color_discrete_map={'Temporary':'orange','Permanent':'blue'}
)
fig4.update_layout(barmode='stack', xaxis_tickangle=-45)
st.plotly_chart(fig4, use_container_width=True)

fig5 = px.bar(
    filtered_stats.sort_values('mobility_friction_score', ascending=True),
    x='mobility_friction_score',
    y='neighborhood',
    orientation='h',
    text=filtered_stats['mobility_friction_score'].round(2),
    color='mobility_friction_score',
    color_continuous_scale='Reds',
    title='Neighborhoods Ranked by Accessibility / Mobility Friction Score'
)
fig5.update_layout(yaxis={'categoryorder':'total ascending'})
st.plotly_chart(fig5, use_container_width=True)

st.subheader("Key Insights & Recommendations")
st.markdown("""
- **Neighborhoods with high permanent barrier impact** need long-term infrastructure improvements.
- **Temporary barriers** can be addressed with short-term maintenance or obstruction removal.
- **Top mobility friction neighborhoods** should be prioritized for pedestrian safety interventions.
- Interactive charts allow exploration of barriers by neighborhood, severity, type, and permanence.
""")
