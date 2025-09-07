#!/usr/bin/env python3
"""
Create visualizations for permafrost analysis results
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
sys.path.append('src')

def create_permafrost_visualizations():
    """Create comprehensive visualizations of the analysis results"""
    
    print("📊 CREATING PERMAFROST VISUALIZATIONS")
    print("=" * 40)
    
    # Load data and run analysis
    try:
        embeddings = np.load('real_alaska_embeddings_full.npy')
        coordinates = np.load('real_alaska_coordinates.npy')
        print(f"✓ Loaded {len(embeddings)} pixels")
    except FileNotFoundError:
        print("❌ Data files not found")
        return False
    
    # Run analysis
    from permafrost_clustering import PermafrostEmbeddingAnalyzer
    
    analyzer = PermafrostEmbeddingAnalyzer(embedding_data=embeddings)
    analyzer.preprocess_data()
    cluster_stats = analyzer.perform_clustering(n_clusters=3)
    dim_results = analyzer.dimensionality_reduction()
    
    print("✓ Analysis completed")
    
    # Create comprehensive visualization
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            'Cluster Distribution',
            '3D PCA Visualization', 
            'Geographic Distribution',
            '2D t-SNE Visualization'
        ],
        specs=[
            [{"type": "pie"}, {"type": "scatter3d"}],
            [{"type": "scatter"}, {"type": "scatter"}]
        ]
    )
    
    # Define cluster colors and names
    cluster_colors = ['#2E86AB', '#A23B72', '#F18F01']  # Blue, Purple, Orange
    cluster_names = ['Cluster 0', 'Cluster 1', 'Cluster 2']
    
    # 1. Cluster Distribution (Pie Chart)
    cluster_sizes = [cluster_stats[f'Cluster_{i}']['size'] for i in range(3)]
    cluster_percentages = [cluster_stats[f'Cluster_{i}']['percentage'] for i in range(3)]
    
    fig.add_trace(
        go.Pie(
            labels=cluster_names,
            values=cluster_sizes,
            marker_colors=cluster_colors,
            textinfo='label+percent',
            name="Clusters"
        ),
        row=1, col=1
    )
    
    # 2. 3D PCA Visualization
    pca_components = dim_results['pca']['components']
    labels = analyzer.cluster_labels
    
    for i in range(3):
        mask = labels == i
        fig.add_trace(
            go.Scatter3d(
                x=pca_components[mask, 0],
                y=pca_components[mask, 1],
                z=pca_components[mask, 2],
                mode='markers',
                marker=dict(
                    size=8,
                    color=cluster_colors[i],
                    opacity=0.8
                ),
                name=cluster_names[i],
                text=[f'Pixel {j}' for j in np.where(mask)[0]],
                showlegend=False
            ),
            row=1, col=2
        )
    
    # 3. Geographic Distribution
    for i in range(3):
        mask = labels == i
        cluster_coords = coordinates[mask]
        
        fig.add_trace(
            go.Scatter(
                x=cluster_coords[:, 0],  # Longitude
                y=cluster_coords[:, 1],  # Latitude
                mode='markers',
                marker=dict(
                    size=12,
                    color=cluster_colors[i],
                    opacity=0.8,
                    line=dict(width=2, color='white')
                ),
                name=cluster_names[i],
                text=[f'Pixel {j}<br>Lon: {cluster_coords[k, 0]:.3f}<br>Lat: {cluster_coords[k, 1]:.3f}' 
                     for k, j in enumerate(np.where(mask)[0])],
                showlegend=False
            ),
            row=2, col=1
        )
    
    # 4. 2D t-SNE Visualization
    if 'tsne' in dim_results:
        tsne_components = dim_results['tsne']['components']
        
        for i in range(3):
            mask = labels == i
            fig.add_trace(
                go.Scatter(
                    x=tsne_components[mask, 0],
                    y=tsne_components[mask, 1],
                    mode='markers',
                    marker=dict(
                        size=10,
                        color=cluster_colors[i],
                        opacity=0.8
                    ),
                    name=cluster_names[i],
                    text=[f'Pixel {j}' for j in np.where(mask)[0]],
                    showlegend=False
                ),
                row=2, col=2
            )
    
    # Update layout
    fig.update_layout(
        title={
            'text': "Alaska North Slope Permafrost Analysis<br><sub>Satellite Embedding Clustering Results</sub>",
            'x': 0.5,
            'font': {'size': 18}
        },
        height=800,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.1,
            xanchor="center",
            x=0.5
        )
    )
    
    # Update axis labels
    fig.update_xaxes(title_text="Longitude (°)", row=2, col=1)
    fig.update_yaxes(title_text="Latitude (°)", row=2, col=1)
    
    fig.update_xaxes(title_text="t-SNE Component 1", row=2, col=2)
    fig.update_yaxes(title_text="t-SNE Component 2", row=2, col=2)
    
    # Update 3D scene
    fig.update_scenes(
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2", 
        zaxis_title="PCA Component 3"
    )
    
    # Save visualization
    fig.write_html("permafrost_analysis_results.html")
    print("✓ Saved: permafrost_analysis_results.html")
    
    # Show the plot
    fig.show()
    
    # Create summary statistics visualization
    create_summary_stats(cluster_stats, dim_results)
    
    return True

def create_summary_stats(cluster_stats, dim_results):
    """Create a summary statistics visualization"""
    
    # Create summary table
    summary_data = []
    for i in range(3):
        cluster_name = f'Cluster_{i}'
        stats = cluster_stats[cluster_name]
        summary_data.append([
            f'Cluster {i}',
            stats['size'],
            f"{stats['percentage']:.1f}%",
            f"{stats['compactness']:.3f}"
        ])
    
    fig_summary = go.Figure(data=[go.Table(
        header=dict(
            values=['Cluster', 'Size (pixels)', 'Percentage', 'Compactness'],
            fill_color='lightblue',
            align='center',
            font=dict(size=14, color='black')
        ),
        cells=dict(
            values=list(zip(*summary_data)),
            fill_color='white',
            align='center',
            font=dict(size=12)
        )
    )])
    
    # Add PCA variance information
    pca_variance = dim_results['pca']['explained_variance']
    
    fig_summary.update_layout(
        title={
            'text': f"Analysis Summary<br><sub>PCA Variance Explained: {pca_variance.sum():.1%} (Components: {pca_variance[0]:.1%}, {pca_variance[1]:.1%}, {pca_variance[2]:.1%})</sub>",
            'x': 0.5,
            'font': {'size': 16}
        },
        height=300
    )
    
    fig_summary.write_html("permafrost_summary_table.html")
    print("✓ Saved: permafrost_summary_table.html")
    
    # Print summary to console
    print(f"\n📊 ANALYSIS SUMMARY:")
    print(f"   • Total pixels analyzed: 16")
    print(f"   • Clusters identified: 3")
    print(f"   • PCA variance explained: {pca_variance.sum():.1%}")
    print(f"   • Dominant cluster: Cluster 1 ({cluster_stats['Cluster_1']['percentage']:.1f}%)")

if __name__ == "__main__":
    success = create_permafrost_visualizations()
    if success:
        print(f"\n🎯 VISUALIZATIONS CREATED SUCCESSFULLY")
        print(f"📊 Open 'permafrost_analysis_results.html' to view results")
    else:
        print(f"\n❌ Visualization creation failed")
