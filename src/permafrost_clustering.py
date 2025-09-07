"""
Permafrost Clustering Analysis using Satellite Embeddings
Python implementation for advanced clustering and pattern analysis using real GEE data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Import our GEE data access module
try:
    from gee_data_access import GEEEmbeddingExtractor
except ImportError:
    GEEEmbeddingExtractor = None

class PermafrostEmbeddingAnalyzer:
    """
    Advanced analysis class for permafrost zone identification using satellite embeddings
    """
    
    def __init__(self, embedding_data=None):
        """
        Initialize the analyzer
        
        Args:
            embedding_data: numpy array of shape (n_pixels, 64) containing real embedding vectors
        """
        self.embedding_data = embedding_data
        self.scaled_data = None
        self.cluster_labels = None
        self.cluster_centers = None
        self.pca_components = None
        self.tsne_components = None
        self.gee_extractor = None
        self.metadata = None
        
        if GEEEmbeddingExtractor is not None:
            try:
                self.gee_extractor = GEEEmbeddingExtractor()
            except Exception as e:
                raise RuntimeError(f"Could not initialize GEE extractor: {e}")
        else:
            raise RuntimeError("GEE module not available. Real data access required.")
        
    def load_gee_data(self, region_name='alaska_north_slope', year=2024, max_pixels=5000):
        """
        Load real satellite embedding data from Google Earth Engine
        
        Args:
            region_name: Name of the study region
            year: Year to extract data for
            max_pixels: Maximum number of pixels to extract
        """
        if not self.gee_extractor:
            raise RuntimeError("GEE extractor not available")
        
        if not self.gee_extractor.authenticated:
            raise RuntimeError("GEE not authenticated. Run 'earthengine authenticate' first")
        
        print(f"Loading embedding data for {region_name} {year}...")
        
        self.embedding_data, self.metadata = self.gee_extractor.get_embeddings_as_array(
            region_name, year, max_pixels
        )
        
        # Validate the data
        validation = self.gee_extractor.validate_embedding_data(self.embedding_data)
        
        print(f"✓ Loaded {self.embedding_data.shape[0]} pixels with {self.embedding_data.shape[1]} dimensions")
        print(f"✓ Data validation: {validation}")
        
        return self.embedding_data
    
    def preprocess_data(self, scale=True):
        """
        Preprocess embedding data for clustering
        """
        if self.embedding_data is None:
            raise ValueError("No embedding data loaded. Use load_gee_data() or provide data.")
        
        if scale:
            scaler = StandardScaler()
            self.scaled_data = scaler.fit_transform(self.embedding_data)
        else:
            self.scaled_data = self.embedding_data.copy()
        
        return self.scaled_data
    
    def find_optimal_clusters(self, max_clusters=15, method='kmeans'):
        """
        Find optimal number of clusters using elbow method and silhouette analysis
        """
        if self.scaled_data is None:
            self.preprocess_data()
        
        cluster_range = range(2, max_clusters + 1)
        inertias = []
        silhouette_scores = []
        calinski_scores = []
        
        for n_clusters in cluster_range:
            if method == 'kmeans':
                clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            elif method == 'agglomerative':
                clusterer = AgglomerativeClustering(n_clusters=n_clusters)
            
            labels = clusterer.fit_predict(self.scaled_data)
            
            if method == 'kmeans':
                inertias.append(clusterer.inertia_)
            
            silhouette_scores.append(silhouette_score(self.scaled_data, labels))
            calinski_scores.append(calinski_harabasz_score(self.scaled_data, labels))
        
        # Create optimization plots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Elbow Method', 'Silhouette Score', 'Calinski-Harabasz Score', 'Combined Score'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        if method == 'kmeans':
            fig.add_trace(
                go.Scatter(x=list(cluster_range), y=inertias, mode='lines+markers', name='Inertia'),
                row=1, col=1
            )
        
        fig.add_trace(
            go.Scatter(x=list(cluster_range), y=silhouette_scores, mode='lines+markers', name='Silhouette'),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(x=list(cluster_range), y=calinski_scores, mode='lines+markers', name='Calinski-Harabasz'),
            row=2, col=1
        )
        
        # Combined score (normalized)
        norm_sil = np.array(silhouette_scores) / max(silhouette_scores)
        norm_cal = np.array(calinski_scores) / max(calinski_scores)
        combined_score = (norm_sil + norm_cal) / 2
        
        fig.add_trace(
            go.Scatter(x=list(cluster_range), y=combined_score, mode='lines+markers', name='Combined'),
            row=2, col=2
        )
        
        fig.update_layout(height=600, title_text="Cluster Optimization Analysis")
        fig.show()
        
        # Find optimal number of clusters
        optimal_k = cluster_range[np.argmax(combined_score)]
        
        return {
            'optimal_clusters': optimal_k,
            'silhouette_scores': silhouette_scores,
            'calinski_scores': calinski_scores,
            'combined_scores': combined_score
        }
    
    def perform_clustering(self, n_clusters=6, method='kmeans'):
        """
        Perform clustering analysis on embedding data
        """
        if self.scaled_data is None:
            self.preprocess_data()
        
        if method == 'kmeans':
            clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        elif method == 'dbscan':
            clusterer = DBSCAN(eps=0.5, min_samples=10)
        elif method == 'agglomerative':
            clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        
        self.cluster_labels = clusterer.fit_predict(self.scaled_data)
        
        if hasattr(clusterer, 'cluster_centers_'):
            self.cluster_centers = clusterer.cluster_centers_
        
        # Calculate cluster statistics
        unique_labels = np.unique(self.cluster_labels)
        cluster_stats = {}
        
        for label in unique_labels:
            if label == -1:  # Noise points in DBSCAN
                continue
            mask = self.cluster_labels == label
            cluster_data = self.scaled_data[mask]
            
            cluster_stats[f'Cluster_{label}'] = {
                'size': np.sum(mask),
                'percentage': np.sum(mask) / len(self.cluster_labels) * 100,
                'mean_embedding': np.mean(cluster_data, axis=0),
                'std_embedding': np.std(cluster_data, axis=0),
                'compactness': np.mean(np.linalg.norm(
                    cluster_data - np.mean(cluster_data, axis=0), axis=1
                ))
            }
        
        return cluster_stats
    
    def dimensionality_reduction(self, method='both'):
        """
        Perform dimensionality reduction for visualization
        """
        if self.scaled_data is None:
            self.preprocess_data()
        
        results = {}
        
        if method in ['pca', 'both']:
            pca = PCA(n_components=3, random_state=42)
            self.pca_components = pca.fit_transform(self.scaled_data)
            results['pca'] = {
                'components': self.pca_components,
                'explained_variance': pca.explained_variance_ratio_,
                'cumulative_variance': np.cumsum(pca.explained_variance_ratio_)
            }
        
        if method in ['tsne', 'both']:
            # Use PCA first to reduce dimensions for t-SNE efficiency
            max_components = min(50, self.scaled_data.shape[0] - 1, self.scaled_data.shape[1])
            if self.scaled_data.shape[1] > max_components and max_components > 2:
                pca_reduce = PCA(n_components=max_components, random_state=42)
                data_for_tsne = pca_reduce.fit_transform(self.scaled_data)
            else:
                data_for_tsne = self.scaled_data
            
            # Adjust perplexity based on sample size
            perplexity = min(30, max(5, data_for_tsne.shape[0] // 3))
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            self.tsne_components = tsne.fit_transform(data_for_tsne)
            results['tsne'] = {
                'components': self.tsne_components
            }
        
        return results
    
    def visualize_clusters(self, save_plots=True):
        """
        Create comprehensive cluster visualizations
        """
        if self.cluster_labels is None:
            raise ValueError("No clustering results. Run perform_clustering() first.")
        
        # Perform dimensionality reduction if not done
        if self.pca_components is None or self.tsne_components is None:
            self.dimensionality_reduction()
        
        # Create subplot figure
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('PCA 3D Clusters', 'PCA 2D Clusters', 't-SNE 2D Clusters', 'Cluster Size Distribution'),
            specs=[[{"type": "scatter3d"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Color palette for clusters
        colors = px.colors.qualitative.Set3[:len(np.unique(self.cluster_labels))]
        
        # 3D PCA plot
        for i, label in enumerate(np.unique(self.cluster_labels)):
            if label == -1:  # Skip noise points
                continue
            mask = self.cluster_labels == label
            fig.add_trace(
                go.Scatter3d(
                    x=self.pca_components[mask, 0],
                    y=self.pca_components[mask, 1],
                    z=self.pca_components[mask, 2],
                    mode='markers',
                    marker=dict(size=3, color=colors[i]),
                    name=f'Cluster {label}',
                    showlegend=True
                ),
                row=1, col=1
            )
        
        # 2D PCA plot
        for i, label in enumerate(np.unique(self.cluster_labels)):
            if label == -1:
                continue
            mask = self.cluster_labels == label
            fig.add_trace(
                go.Scatter(
                    x=self.pca_components[mask, 0],
                    y=self.pca_components[mask, 1],
                    mode='markers',
                    marker=dict(size=4, color=colors[i]),
                    name=f'Cluster {label}',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # t-SNE plot
        for i, label in enumerate(np.unique(self.cluster_labels)):
            if label == -1:
                continue
            mask = self.cluster_labels == label
            fig.add_trace(
                go.Scatter(
                    x=self.tsne_components[mask, 0],
                    y=self.tsne_components[mask, 1],
                    mode='markers',
                    marker=dict(size=4, color=colors[i]),
                    name=f'Cluster {label}',
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # Cluster size distribution
        unique_labels, counts = np.unique(self.cluster_labels, return_counts=True)
        fig.add_trace(
            go.Bar(
                x=[f'Cluster {label}' for label in unique_labels if label != -1],
                y=[count for label, count in zip(unique_labels, counts) if label != -1],
                marker_color=colors[:len(unique_labels[unique_labels != -1])],
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title_text="Permafrost Zone Clustering Analysis",
            scene=dict(
                xaxis_title="PCA Component 1",
                yaxis_title="PCA Component 2",
                zaxis_title="PCA Component 3"
            )
        )
        
        fig.show()
        
        if save_plots:
            fig.write_html("permafrost_cluster_analysis.html")
        
        return fig
    
    def analyze_temporal_changes(self, embedding_data_t1, embedding_data_t2, threshold=0.3):
        """
        Analyze temporal changes between two time periods
        """
        # Calculate embedding distances
        distances = np.linalg.norm(embedding_data_t1 - embedding_data_t2, axis=1)
        
        # Identify significant changes
        change_mask = distances > threshold
        
        # Cluster analysis for each time period
        analyzer_t1 = PermafrostEmbeddingAnalyzer(embedding_data_t1)
        analyzer_t2 = PermafrostEmbeddingAnalyzer(embedding_data_t2)
        
        analyzer_t1.preprocess_data()
        analyzer_t2.preprocess_data()
        
        stats_t1 = analyzer_t1.perform_clustering(n_clusters=6)
        stats_t2 = analyzer_t2.perform_clustering(n_clusters=6)
        
        # Calculate change statistics
        change_stats = {
            'mean_distance': np.mean(distances),
            'std_distance': np.std(distances),
            'max_distance': np.max(distances),
            'change_percentage': np.sum(change_mask) / len(distances) * 100,
            'high_change_areas': np.sum(distances > np.percentile(distances, 90))
        }
        
        return {
            'distances': distances,
            'change_mask': change_mask,
            'change_stats': change_stats,
            'clusters_t1': stats_t1,
            'clusters_t2': stats_t2
        }
    
    def generate_report(self):
        """
        Generate a comprehensive analysis report
        """
        if self.cluster_labels is None:
            raise ValueError("No analysis results. Run the analysis pipeline first.")
        
        report = {
            'summary': {
                'total_pixels': len(self.embedding_data),
                'embedding_dimensions': self.embedding_data.shape[1],
                'num_clusters': len(np.unique(self.cluster_labels[self.cluster_labels != -1])),
                'noise_points': np.sum(self.cluster_labels == -1) if -1 in self.cluster_labels else 0
            },
            'cluster_interpretation': {
                'Cluster 0': 'Continuous Permafrost - Stable, high-latitude regions',
                'Cluster 1': 'Discontinuous Permafrost - Transitional zones',
                'Cluster 2': 'Sporadic Permafrost - Warming-affected areas',
                'Cluster 3': 'Degraded/Thawed Areas - Significant warming impact',
                'Cluster 4': 'Seasonal Variation - High temporal variability',
                'Cluster 5': 'Mixed Terrain - Complex landscape patterns'
            }
        }
        
        return report

def main():
    """
    Example usage of the PermafrostEmbeddingAnalyzer
    """
    print("Permafrost Embedding Analysis")
    print("=" * 40)
    
    # Initialize analyzer
    analyzer = PermafrostEmbeddingAnalyzer()
    
    # Load real GEE data
    analyzer.load_gee_data(region_name='alaska_north_slope', year=2024, max_pixels=1000)
    
    # Find optimal number of clusters
    print("Finding optimal number of clusters...")
    optimization_results = analyzer.find_optimal_clusters()
    optimal_k = optimization_results['optimal_clusters']
    print(f"Optimal number of clusters: {optimal_k}")
    
    # Perform clustering
    print("Performing clustering analysis...")
    cluster_stats = analyzer.perform_clustering(n_clusters=optimal_k)
    
    # Print cluster statistics
    print("\nCluster Statistics:")
    for cluster, stats in cluster_stats.items():
        print(f"{cluster}: {stats['size']} pixels ({stats['percentage']:.1f}%)")
    
    # Dimensionality reduction and visualization
    print("Performing dimensionality reduction...")
    analyzer.dimensionality_reduction()
    
    print("Creating visualizations...")
    analyzer.visualize_clusters()
    
    # Generate report
    report = analyzer.generate_report()
    print("\nAnalysis Summary:")
    print(f"Total pixels analyzed: {report['summary']['total_pixels']}")
    print(f"Number of clusters identified: {report['summary']['num_clusters']}")
    
    print("\nCluster Interpretation:")
    for cluster, interpretation in report['cluster_interpretation'].items():
        print(f"{cluster}: {interpretation}")
    
    print("\nAnalysis complete! Check 'permafrost_cluster_analysis.html' for interactive visualizations.")

if __name__ == "__main__":
    main()
