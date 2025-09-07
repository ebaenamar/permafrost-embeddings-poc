#!/usr/bin/env python3
"""
Multi-year clustering analysis to compare spatial patterns across years
"""

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import sys
sys.path.append('src')

def extract_multi_year_data():
    """Extract data for multiple years from GEE"""
    
    print("🔍 EXTRACTING MULTI-YEAR DATA")
    print("=" * 40)
    
    from gee_data_access import GEEEmbeddingExtractor
    
    try:
        extractor = GEEEmbeddingExtractor()
        print("✓ GEE extractor initialized")
    except Exception as e:
        print(f"❌ GEE initialization failed: {e}")
        return None
    
    # Try to extract data for multiple years
    years_to_try = [2020, 2021, 2022, 2023, 2024]
    multi_year_data = {}
    
    for year in years_to_try:
        try:
            print(f"  Attempting to extract {year} data...")
            embeddings, metadata = extractor.get_embeddings_as_array(
                'alaska_north_slope', year, max_pixels=50
            )
            
            if len(embeddings) > 0:
                multi_year_data[year] = {
                    'embeddings': embeddings,
                    'coordinates': metadata.get('coordinates', []),
                    'num_pixels': len(embeddings)
                }
                print(f"    ✓ {year}: {len(embeddings)} pixels extracted")
            else:
                print(f"    ❌ {year}: No data available")
                
        except Exception as e:
            print(f"    ❌ {year}: Error - {str(e)[:100]}...")
    
    print(f"\n📊 EXTRACTION SUMMARY:")
    print(f"   Years with data: {list(multi_year_data.keys())}")
    print(f"   Total years: {len(multi_year_data)}")
    
    return multi_year_data

def perform_multi_year_clustering(multi_year_data):
    """Perform clustering for each year and compare results"""
    
    if not multi_year_data:
        print("❌ No multi-year data available")
        return None
    
    print(f"\n🔬 MULTI-YEAR CLUSTERING ANALYSIS")
    print("=" * 40)
    
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    
    yearly_results = {}
    
    # Perform clustering for each year
    for year, data in multi_year_data.items():
        embeddings = data['embeddings']
        coordinates = data['coordinates']
        
        print(f"\n  Analyzing {year}:")
        
        # Standardize embeddings
        scaler = StandardScaler()
        scaled_embeddings = scaler.fit_transform(embeddings)
        
        # Perform clustering with 3 clusters
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_embeddings)
        
        # Store results
        yearly_results[year] = {
            'embeddings': embeddings,
            'coordinates': np.array(coordinates) if coordinates else np.array([]),
            'labels': labels,
            'centers': kmeans.cluster_centers_,
            'scaled_embeddings': scaled_embeddings
        }
        
        # Print cluster distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        for i, (label, count) in enumerate(zip(unique_labels, counts)):
            percentage = (count / len(labels)) * 100
            print(f"    Cluster {label}: {count} pixels ({percentage:.1f}%)")
    
    return yearly_results

def analyze_cluster_overlap(yearly_results):
    """Analyze spatial overlap between clusters across years"""
    
    print(f"\n🌍 SPATIAL OVERLAP ANALYSIS")
    print("=" * 40)
    
    years = list(yearly_results.keys())
    if len(years) < 2:
        print("❌ Need at least 2 years for overlap analysis")
        return None
    
    overlap_results = {}
    
    # Compare each pair of consecutive years
    for i in range(len(years) - 1):
        year1, year2 = years[i], years[i + 1]
        
        coords1 = yearly_results[year1]['coordinates']
        coords2 = yearly_results[year2]['coordinates']
        labels1 = yearly_results[year1]['labels']
        labels2 = yearly_results[year2]['labels']
        
        if len(coords1) == 0 or len(coords2) == 0:
            print(f"  ❌ {year1}-{year2}: Missing coordinate data")
            continue
        
        print(f"\n  📊 {year1} vs {year2}:")
        
        # Find spatially close pixels (within 0.01 degrees)
        spatial_matches = []
        threshold = 0.01  # degrees
        
        for i1, coord1 in enumerate(coords1):
            for i2, coord2 in enumerate(coords2):
                distance = np.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)
                if distance < threshold:
                    spatial_matches.append({
                        'year1_idx': i1,
                        'year2_idx': i2,
                        'year1_cluster': labels1[i1],
                        'year2_cluster': labels2[i2],
                        'distance': distance,
                        'coordinates': coord1
                    })
        
        if spatial_matches:
            print(f"    Spatially matched pixels: {len(spatial_matches)}")
            
            # Analyze cluster consistency
            consistent_clusters = 0
            for match in spatial_matches:
                if match['year1_cluster'] == match['year2_cluster']:
                    consistent_clusters += 1
            
            consistency_rate = (consistent_clusters / len(spatial_matches)) * 100
            print(f"    Cluster consistency: {consistent_clusters}/{len(spatial_matches)} ({consistency_rate:.1f}%)")
            
            overlap_results[f'{year1}-{year2}'] = {
                'matches': spatial_matches,
                'consistency_rate': consistency_rate,
                'total_matches': len(spatial_matches)
            }
        else:
            print(f"    No spatially overlapping pixels found")
    
    return overlap_results

def visualize_multi_year_results(yearly_results, overlap_results):
    """Create visualizations for multi-year clustering results"""
    
    print(f"\n📊 CREATING MULTI-YEAR VISUALIZATIONS")
    print("=" * 40)
    
    years = list(yearly_results.keys())
    n_years = len(years)
    
    if n_years == 0:
        print("❌ No data to visualize")
        return
    
    # Create subplot layout
    cols = min(3, n_years)
    rows = (n_years + cols - 1) // cols
    
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[f'Clusters {year}' for year in years],
        specs=[[{"type": "scatter"}] * cols for _ in range(rows)]
    )
    
    # Color scheme for clusters
    cluster_colors = ['#2E86AB', '#A23B72', '#F18F01']  # Blue, Purple, Orange
    
    # Plot each year
    for idx, year in enumerate(years):
        row = idx // cols + 1
        col = idx % cols + 1
        
        coordinates = yearly_results[year]['coordinates']
        labels = yearly_results[year]['labels']
        
        if len(coordinates) == 0:
            continue
        
        # Plot each cluster
        for cluster_id in range(3):
            mask = labels == cluster_id
            if np.any(mask):
                cluster_coords = coordinates[mask]
                
                fig.add_trace(
                    go.Scatter(
                        x=cluster_coords[:, 0],  # Longitude
                        y=cluster_coords[:, 1],  # Latitude
                        mode='markers',
                        marker=dict(
                            size=10,
                            color=cluster_colors[cluster_id],
                            opacity=0.8,
                            line=dict(width=1, color='white')
                        ),
                        name=f'Cluster {cluster_id}' if idx == 0 else None,
                        showlegend=(idx == 0),
                        text=[f'Pixel {i}<br>Cluster {cluster_id}' for i in np.where(mask)[0]]
                    ),
                    row=row, col=col
                )
    
    # Update layout
    fig.update_layout(
        title={
            'text': "Multi-Year Permafrost Clustering Comparison<br><sub>Alaska North Slope Spatial Patterns</sub>",
            'x': 0.5,
            'font': {'size': 18}
        },
        height=300 * rows,
        showlegend=True
    )
    
    # Update axes
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            fig.update_xaxes(title_text="Longitude (°)", row=i, col=j)
            fig.update_yaxes(title_text="Latitude (°)", row=i, col=j)
    
    # Save visualization
    fig.write_html("multi_year_clustering_results.html")
    print("✓ Saved: multi_year_clustering_results.html")
    
    # Create overlap analysis visualization if available
    if overlap_results:
        create_overlap_visualization(overlap_results)

def create_overlap_visualization(overlap_results):
    """Create visualization for cluster overlap analysis"""
    
    # Create consistency rate chart
    year_pairs = list(overlap_results.keys())
    consistency_rates = [overlap_results[pair]['consistency_rate'] for pair in year_pairs]
    total_matches = [overlap_results[pair]['total_matches'] for pair in year_pairs]
    
    fig_overlap = go.Figure()
    
    fig_overlap.add_trace(
        go.Bar(
            x=year_pairs,
            y=consistency_rates,
            text=[f'{rate:.1f}%<br>({matches} matches)' for rate, matches in zip(consistency_rates, total_matches)],
            textposition='auto',
            marker_color='lightblue'
        )
    )
    
    fig_overlap.update_layout(
        title="Cluster Consistency Across Years<br><sub>Percentage of spatially matched pixels with same cluster assignment</sub>",
        xaxis_title="Year Comparison",
        yaxis_title="Consistency Rate (%)",
        yaxis=dict(range=[0, 100])
    )
    
    fig_overlap.write_html("cluster_overlap_analysis.html")
    print("✓ Saved: cluster_overlap_analysis.html")

def main():
    """Main function to run multi-year clustering analysis"""
    
    print("🚀 MULTI-YEAR PERMAFROST CLUSTERING ANALYSIS")
    print("=" * 50)
    
    # Step 1: Extract multi-year data
    multi_year_data = extract_multi_year_data()
    
    if not multi_year_data:
        print("\n❌ No multi-year data available. Analysis cannot proceed.")
        print("   This could be due to:")
        print("   • Data availability limitations in GEE")
        print("   • Authentication issues")
        print("   • Network connectivity problems")
        return
    
    # Step 2: Perform clustering for each year
    yearly_results = perform_multi_year_clustering(multi_year_data)
    
    if not yearly_results:
        print("\n❌ Clustering analysis failed")
        return
    
    # Step 3: Analyze spatial overlap
    overlap_results = analyze_cluster_overlap(yearly_results)
    
    # Step 4: Create visualizations
    visualize_multi_year_results(yearly_results, overlap_results)
    
    # Summary
    print(f"\n🎯 MULTI-YEAR ANALYSIS SUMMARY:")
    print(f"   • Years analyzed: {list(yearly_results.keys())}")
    print(f"   • Total datasets: {len(yearly_results)}")
    if overlap_results:
        avg_consistency = np.mean([r['consistency_rate'] for r in overlap_results.values()])
        print(f"   • Average cluster consistency: {avg_consistency:.1f}%")
    print(f"   • Visualizations created: multi_year_clustering_results.html")

if __name__ == "__main__":
    main()
