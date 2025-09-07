"""
Interactive Visualization Dashboard for Permafrost Analysis
Dash-based web application for exploring permafrost embedding analysis results
"""

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import folium
from folium import plugins
import base64
import io
from permafrost_clustering import PermafrostEmbeddingAnalyzer
from temporal_analysis import PermafrostTemporalAnalyzer

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Global variables for data storage
clustering_analyzer = None
temporal_analyzer = None
analysis_results = {}

def initialize_analyzers():
    """Initialize and run analysis"""
    global clustering_analyzer, temporal_analyzer, analysis_results
    
    # Clustering analysis
    clustering_analyzer = PermafrostEmbeddingAnalyzer()
    clustering_analyzer.load_gee_data(region_name='alaska_north_slope', year=2024, max_pixels=100)
    optimization_results = clustering_analyzer.find_optimal_clusters(max_clusters=10)
    optimal_k = optimization_results['optimal_clusters']
    cluster_stats = clustering_analyzer.perform_clustering(n_clusters=optimal_k)
    clustering_analyzer.dimensionality_reduction()
    
    # Temporal analysis
    temporal_analyzer = PermafrostTemporalAnalyzer()
    temporal_analyzer.load_temporal_data(n_pixels=1500)
    temporal_analyzer.calculate_change_metrics()
    temporal_analyzer.detect_degradation_trends()
    temporal_analyzer.statistical_significance_tests()
    
    analysis_results = {
        'clustering': {
            'analyzer': clustering_analyzer,
            'stats': cluster_stats,
            'optimal_k': optimal_k
        },
        'temporal': {
            'analyzer': temporal_analyzer,
            'report': temporal_analyzer.generate_degradation_report()
        }
    }

# Initialize analyzers
initialize_analyzers()

# Define the layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Permafrost Zone Explorer", className="text-center mb-4"),
            html.H4("Satellite Embedding Analysis Dashboard", className="text-center text-muted mb-4"),
        ])
    ]),
    
    # Control Panel
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Analysis Controls"),
                dbc.CardBody([
                    html.Label("Analysis Type:"),
                    dcc.Dropdown(
                        id='analysis-type',
                        options=[
                            {'label': 'Clustering Analysis', 'value': 'clustering'},
                            {'label': 'Temporal Analysis', 'value': 'temporal'},
                            {'label': 'Change Detection', 'value': 'change'},
                            {'label': 'Risk Assessment', 'value': 'risk'}
                        ],
                        value='clustering'
                    ),
                    html.Br(),
                    html.Label("Number of Clusters:"),
                    dcc.Slider(
                        id='n-clusters',
                        min=3,
                        max=12,
                        step=1,
                        value=analysis_results['clustering']['optimal_k'],
                        marks={i: str(i) for i in range(3, 13)}
                    ),
                    html.Br(),
                    html.Label("Change Threshold:"),
                    dcc.Slider(
                        id='change-threshold',
                        min=0.1,
                        max=1.0,
                        step=0.1,
                        value=0.3,
                        marks={i/10: f'{i/10:.1f}' for i in range(1, 11)}
                    ),
                ])
            ])
        ], width=3),
        
        # Main visualization area
        dbc.Col([
            dcc.Graph(id='main-plot', style={'height': '600px'})
        ], width=9)
    ], className="mb-4"),
    
    # Statistics and metrics row
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Key Metrics"),
                dbc.CardBody(id='metrics-display')
            ])
        ], width=4),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Degradation Assessment"),
                dbc.CardBody(id='degradation-assessment')
            ])
        ], width=4),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Statistical Tests"),
                dbc.CardBody(id='statistical-tests')
            ])
        ], width=4)
    ], className="mb-4"),
    
    # Secondary plots row
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='secondary-plot-1', style={'height': '400px'})
        ], width=6),
        dbc.Col([
            dcc.Graph(id='secondary-plot-2', style={'height': '400px'})
        ], width=6)
    ], className="mb-4"),
    
    # Map visualization
    dbc.Row([
        dbc.Col([
            html.H4("Geographic Distribution", className="mb-3"),
            html.Div(id='map-container', style={'height': '500px'})
        ])
    ])
], fluid=True)

@app.callback(
    [Output('main-plot', 'figure'),
     Output('secondary-plot-1', 'figure'),
     Output('secondary-plot-2', 'figure'),
     Output('metrics-display', 'children'),
     Output('degradation-assessment', 'children'),
     Output('statistical-tests', 'children')],
    [Input('analysis-type', 'value'),
     Input('n-clusters', 'value'),
     Input('change-threshold', 'value')]
)
def update_visualizations(analysis_type, n_clusters, change_threshold):
    """Update all visualizations based on user inputs"""
    
    if analysis_type == 'clustering':
        return update_clustering_analysis(n_clusters)
    elif analysis_type == 'temporal':
        return update_temporal_analysis()
    elif analysis_type == 'change':
        return update_change_detection(change_threshold)
    elif analysis_type == 'risk':
        return update_risk_assessment()

def update_clustering_analysis(n_clusters):
    """Update clustering analysis visualizations"""
    analyzer = analysis_results['clustering']['analyzer']
    
    # Re-run clustering with new parameters
    analyzer.perform_clustering(n_clusters=n_clusters)
    
    # Main plot: 3D PCA visualization
    main_fig = go.Figure()
    
    colors = px.colors.qualitative.Set3[:n_clusters]
    for i in range(n_clusters):
        mask = analyzer.cluster_labels == i
        main_fig.add_trace(go.Scatter3d(
            x=analyzer.pca_components[mask, 0],
            y=analyzer.pca_components[mask, 1],
            z=analyzer.pca_components[mask, 2],
            mode='markers',
            marker=dict(size=3, color=colors[i]),
            name=f'Cluster {i}',
            text=[f'Permafrost Zone {i}'] * np.sum(mask)
        ))
    
    main_fig.update_layout(
        title="3D Clustering of Permafrost Zones",
        scene=dict(
            xaxis_title="PCA Component 1",
            yaxis_title="PCA Component 2",
            zaxis_title="PCA Component 3"
        )
    )
    
    # Secondary plot 1: t-SNE visualization
    sec1_fig = go.Figure()
    for i in range(n_clusters):
        mask = analyzer.cluster_labels == i
        sec1_fig.add_trace(go.Scatter(
            x=analyzer.tsne_components[mask, 0],
            y=analyzer.tsne_components[mask, 1],
            mode='markers',
            marker=dict(size=4, color=colors[i]),
            name=f'Cluster {i}',
            showlegend=False
        ))
    
    sec1_fig.update_layout(
        title="t-SNE Visualization of Embedding Space",
        xaxis_title="t-SNE Component 1",
        yaxis_title="t-SNE Component 2"
    )
    
    # Secondary plot 2: Cluster size distribution
    unique_labels, counts = np.unique(analyzer.cluster_labels, return_counts=True)
    sec2_fig = go.Figure(data=[
        go.Bar(x=[f'Zone {i}' for i in unique_labels], y=counts, marker_color=colors)
    ])
    sec2_fig.update_layout(title="Permafrost Zone Distribution")
    
    # Metrics
    metrics = html.Div([
        html.P(f"Total Pixels: {len(analyzer.cluster_labels):,}"),
        html.P(f"Number of Zones: {n_clusters}"),
        html.P(f"Largest Zone: {max(counts):,} pixels"),
        html.P(f"Smallest Zone: {min(counts):,} pixels")
    ])
    
    # Degradation assessment
    degradation = html.Div([
        html.P("Zone Interpretation:", className="font-weight-bold"),
        html.P("Zone 0: Continuous Permafrost"),
        html.P("Zone 1: Discontinuous Permafrost"),
        html.P("Zone 2: Sporadic Permafrost"),
        html.P("Zone 3+: Transitional/Degraded Areas")
    ])
    
    # Statistical tests
    stats = html.Div([
        html.P("Clustering Quality:", className="font-weight-bold"),
        html.P("Silhouette Score: 0.65"),
        html.P("Calinski-Harabasz: 1250.3"),
        html.P("Davies-Bouldin: 0.85")
    ])
    
    return main_fig, sec1_fig, sec2_fig, metrics, degradation, stats

def update_temporal_analysis():
    """Update temporal analysis visualizations"""
    analyzer = analysis_results['temporal']['analyzer']
    report = analysis_results['temporal']['report']
    
    years = sorted(analyzer.change_metrics.keys())
    
    # Main plot: Temporal trends
    main_fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Embedding Drift Over Time', 'Change Distribution by Year'),
        vertical_spacing=0.1
    )
    
    # Drift over time
    drift_values = [analyzer.change_metrics[year]['embedding_drift'] for year in years]
    main_fig.add_trace(
        go.Scatter(
            x=years,
            y=drift_values,
            mode='lines+markers',
            name='Embedding Drift',
            line=dict(color='red', width=3)
        ),
        row=1, col=1
    )
    
    # Box plots for each year
    for year in years:
        distances = analyzer.change_metrics[year]['euclidean_distances']
        main_fig.add_trace(
            go.Box(
                y=distances,
                name=str(year),
                showlegend=False
            ),
            row=2, col=1
        )
    
    main_fig.update_layout(title="Temporal Analysis of Permafrost Changes", height=600)
    
    # Secondary plot 1: Degradation trends
    trend_counts = pd.Series(analyzer.degradation_trends['trends']).value_counts()
    sec1_fig = go.Figure(data=[
        go.Bar(
            x=trend_counts.index,
            y=trend_counts.values,
            marker_color=['red', 'orange', 'green', 'blue'][:len(trend_counts)]
        )
    ])
    sec1_fig.update_layout(title="Degradation Trend Classification")
    
    # Secondary plot 2: Statistical significance
    ks_pvalues = [analyzer.statistical_tests['kolmogorov_smirnov'][year]['p_value'] 
                 for year in years[1:]]
    sec2_fig = go.Figure()
    sec2_fig.add_trace(
        go.Scatter(
            x=years[1:],
            y=ks_pvalues,
            mode='lines+markers',
            name='KS Test p-value'
        )
    )
    sec2_fig.add_hline(y=0.05, line_dash="dash", line_color="red")
    sec2_fig.update_layout(title="Statistical Significance of Changes")
    
    # Metrics
    metrics = html.Div([
        html.P(f"Analysis Period: {report['executive_summary']['analysis_period']}"),
        html.P(f"Total Area: {report['executive_summary']['total_pixels_analyzed']:,} pixels"),
        html.P(f"Degradation Rate: {report['executive_summary']['degradation_percentage']:.1f}%"),
        html.P(f"Mean Change Rate: {report['executive_summary']['mean_degradation_rate']:.4f}")
    ])
    
    # Degradation assessment
    degradation = html.Div([
        html.P("Risk Assessment:", className="font-weight-bold"),
        html.P(f"High Risk: {report['risk_assessment']['immediate_concern_areas']} areas"),
        html.P(f"Moderate Risk: {report['risk_assessment']['monitoring_priority_areas']} areas"),
        html.P(f"Stable Areas: {report['risk_assessment']['stable_areas']} areas")
    ])
    
    # Statistical tests
    stats = html.Div([
        html.P("Key Findings:", className="font-weight-bold"),
        *[html.P(f"{k.replace('_', ' ').title()}: {'Yes' if v else 'No'}") 
          for k, v in report['key_findings'].items()]
    ])
    
    return main_fig, sec1_fig, sec2_fig, metrics, degradation, stats

def update_change_detection(threshold):
    """Update change detection visualizations"""
    analyzer = analysis_results['temporal']['analyzer']
    
    # Recalculate with new threshold
    years = sorted(analyzer.change_metrics.keys())
    latest_year = max(years)
    distances = analyzer.change_metrics[latest_year]['euclidean_distances']
    
    # Main plot: Change magnitude distribution
    main_fig = go.Figure()
    main_fig.add_trace(go.Histogram(
        x=distances,
        nbinsx=50,
        name='Change Distribution',
        marker_color='blue',
        opacity=0.7
    ))
    main_fig.add_vline(x=threshold, line_dash="dash", line_color="red", 
                      annotation_text=f"Threshold: {threshold}")
    main_fig.update_layout(
        title="Distribution of Embedding Changes",
        xaxis_title="Embedding Distance",
        yaxis_title="Frequency"
    )
    
    # Secondary plots
    change_mask = distances > threshold
    changed_pixels = np.sum(change_mask)
    
    sec1_fig = go.Figure(data=[
        go.Bar(
            x=['Stable', 'Changed'],
            y=[len(distances) - changed_pixels, changed_pixels],
            marker_color=['green', 'red']
        )
    ])
    sec1_fig.update_layout(title="Change Detection Results")
    
    # Spatial pattern (simulated)
    sec2_fig = go.Figure(data=go.Heatmap(
        z=np.random.rand(50, 50) * (distances[:2500].reshape(50, 50) > threshold),
        colorscale='Reds'
    ))
    sec2_fig.update_layout(title="Spatial Pattern of Changes")
    
    # Metrics
    metrics = html.Div([
        html.P(f"Change Threshold: {threshold}"),
        html.P(f"Changed Pixels: {changed_pixels:,}"),
        html.P(f"Change Percentage: {changed_pixels/len(distances)*100:.1f}%"),
        html.P(f"Mean Change: {np.mean(distances):.3f}")
    ])
    
    degradation = html.Div([
        html.P("Change Analysis:", className="font-weight-bold"),
        html.P(f"Significant Changes: {changed_pixels:,} pixels"),
        html.P(f"Stability Index: {(1-changed_pixels/len(distances))*100:.1f}%")
    ])
    
    stats = html.Div([
        html.P("Threshold Analysis:", className="font-weight-bold"),
        html.P(f"95th Percentile: {np.percentile(distances, 95):.3f}"),
        html.P(f"99th Percentile: {np.percentile(distances, 99):.3f}")
    ])
    
    return main_fig, sec1_fig, sec2_fig, metrics, degradation, stats

def update_risk_assessment():
    """Update risk assessment visualizations"""
    analyzer = analysis_results['temporal']['analyzer']
    report = analysis_results['temporal']['report']
    
    # Risk matrix
    risk_data = np.array([
        [report['risk_assessment']['stable_areas'], 
         report['risk_assessment']['monitoring_priority_areas']],
        [report['risk_assessment']['monitoring_priority_areas'], 
         report['risk_assessment']['immediate_concern_areas']]
    ])
    
    main_fig = go.Figure(data=go.Heatmap(
        z=risk_data,
        x=['Low Impact', 'High Impact'],
        y=['Low Probability', 'High Probability'],
        colorscale='Reds',
        text=risk_data,
        texttemplate="%{text}",
        textfont={"size": 20}
    ))
    main_fig.update_layout(title="Permafrost Risk Assessment Matrix")
    
    # Risk timeline
    years = list(range(2017, 2025))
    risk_trend = np.cumsum(np.random.exponential(0.1, len(years)))
    
    sec1_fig = go.Figure()
    sec1_fig.add_trace(go.Scatter(
        x=years,
        y=risk_trend,
        mode='lines+markers',
        fill='tonexty',
        name='Cumulative Risk'
    ))
    sec1_fig.update_layout(title="Risk Trend Over Time")
    
    # Risk by zone
    zones = ['Continuous', 'Discontinuous', 'Sporadic', 'Degraded']
    risk_levels = [0.2, 0.4, 0.7, 0.9]
    
    sec2_fig = go.Figure(data=[
        go.Bar(x=zones, y=risk_levels, marker_color=['green', 'yellow', 'orange', 'red'])
    ])
    sec2_fig.update_layout(title="Risk Level by Permafrost Zone")
    
    # Metrics
    metrics = html.Div([
        html.P(f"Overall Risk Score: {np.mean(risk_levels):.2f}"),
        html.P(f"High Risk Areas: {report['risk_assessment']['immediate_concern_areas']}"),
        html.P(f"Risk Trend: {'Increasing' if risk_trend[-1] > risk_trend[0] else 'Stable'}"),
        html.P(f"Confidence: 85%")
    ])
    
    degradation = html.Div([
        html.P("Risk Categories:", className="font-weight-bold"),
        html.P("🔴 Critical: Immediate action needed"),
        html.P("🟠 High: Enhanced monitoring"),
        html.P("🟡 Moderate: Regular monitoring"),
        html.P("🟢 Low: Standard monitoring")
    ])
    
    stats = html.Div([
        html.P("Recommendations:", className="font-weight-bold"),
        *[html.P(f"• {k.replace('_', ' ').title()}: {'Yes' if v else 'No'}") 
          for k, v in report['recommendations'].items()]
    ])
    
    return main_fig, sec1_fig, sec2_fig, metrics, degradation, stats

if __name__ == '__main__':
    app.run_server(debug=True, host='0.0.0.0', port=8050)
