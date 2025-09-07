"""
Temporal Analysis for Permafrost Degradation Detection
Advanced time-series analysis of satellite embeddings to detect permafrost changes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.signal import find_peaks
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class PermafrostTemporalAnalyzer:
    """
    Advanced temporal analysis for permafrost degradation detection using satellite embeddings
    """
    
    def __init__(self):
        self.embedding_timeseries = {}
        self.change_metrics = {}
        self.degradation_trends = {}
        self.statistical_tests = {}
        
    def load_temporal_data(self, years=None, n_pixels=1000, random_state=42):
        """
        Load or simulate temporal embedding data for multiple years
        
        Args:
            years: List of years to analyze (default: 2017-2024)
            n_pixels: Number of pixels to simulate
            random_state: Random seed for reproducibility
        """
        if years is None:
            years = list(range(2017, 2025))
        
        np.random.seed(random_state)
        
        # Simulate realistic permafrost degradation patterns
        base_embeddings = self._generate_base_permafrost_patterns(n_pixels)
        
        # Add temporal evolution patterns
        for year in years:
            # Progressive degradation signal (stronger in recent years)
            degradation_factor = (year - 2017) * 0.02
            
            # Climate variability (random year-to-year variations)
            climate_noise = np.random.normal(0, 0.05, (n_pixels, 64))
            
            # Warming trend (affects certain embedding dimensions more)
            warming_trend = np.zeros((n_pixels, 64))
            warming_dimensions = [5, 12, 23, 34, 45, 56]  # Hypothetical temperature-sensitive dimensions
            for dim in warming_dimensions:
                warming_trend[:, dim] = degradation_factor * np.random.exponential(0.1, n_pixels)
            
            # Combine effects
            year_embeddings = base_embeddings + climate_noise + warming_trend
            
            # Normalize to unit vectors
            norms = np.linalg.norm(year_embeddings, axis=1, keepdims=True)
            year_embeddings = year_embeddings / (norms + 1e-8)
            
            self.embedding_timeseries[year] = year_embeddings
        
        return self.embedding_timeseries
    
    def _generate_base_permafrost_patterns(self, n_pixels):
        """
        Generate base permafrost embedding patterns
        """
        # Different permafrost zones with distinct characteristics
        patterns = []
        
        # Continuous permafrost (stable)
        continuous = np.random.multivariate_normal(
            mean=np.concatenate([np.random.randn(32) * 0.1, np.zeros(32)]),
            cov=np.eye(64) * 0.03,
            size=n_pixels // 4
        )
        
        # Discontinuous permafrost (moderate variability)
        discontinuous = np.random.multivariate_normal(
            mean=np.concatenate([np.random.randn(32) * 0.15, np.random.randn(32) * 0.05]),
            cov=np.eye(64) * 0.06,
            size=n_pixels // 4
        )
        
        # Sporadic permafrost (high variability)
        sporadic = np.random.multivariate_normal(
            mean=np.random.randn(64) * 0.2,
            cov=np.eye(64) * 0.1,
            size=n_pixels // 4
        )
        
        # Vulnerable areas (prone to degradation)
        vulnerable = np.random.multivariate_normal(
            mean=np.random.randn(64) * 0.25,
            cov=np.eye(64) * 0.12,
            size=n_pixels // 4
        )
        
        base_patterns = np.vstack([continuous, discontinuous, sporadic, vulnerable])
        
        # Add spatial correlation (neighboring pixels are similar)
        spatial_correlation = np.random.multivariate_normal(
            mean=np.zeros(64),
            cov=np.eye(64) * 0.02,
            size=n_pixels
        )
        
        return base_patterns + spatial_correlation
    
    def calculate_change_metrics(self, reference_year=2017):
        """
        Calculate various change metrics relative to a reference year
        """
        if not self.embedding_timeseries:
            raise ValueError("No temporal data loaded. Use load_temporal_data() first.")
        
        reference_embeddings = self.embedding_timeseries[reference_year]
        years = sorted(self.embedding_timeseries.keys())
        
        for year in years:
            if year == reference_year:
                continue
                
            current_embeddings = self.embedding_timeseries[year]
            
            # Euclidean distance
            euclidean_distances = np.linalg.norm(
                current_embeddings - reference_embeddings, axis=1
            )
            
            # Cosine similarity
            cosine_similarities = np.sum(
                current_embeddings * reference_embeddings, axis=1
            )
            
            # Manhattan distance
            manhattan_distances = np.sum(
                np.abs(current_embeddings - reference_embeddings), axis=1
            )
            
            # Embedding drift (cumulative change)
            embedding_drift = np.mean(euclidean_distances)
            
            # Change acceleration (second derivative)
            if len(self.change_metrics) > 0:
                prev_year = max([y for y in self.change_metrics.keys() if y < year])
                prev_drift = self.change_metrics[prev_year]['embedding_drift']
                acceleration = embedding_drift - prev_drift
            else:
                acceleration = 0
            
            self.change_metrics[year] = {
                'euclidean_distances': euclidean_distances,
                'cosine_similarities': cosine_similarities,
                'manhattan_distances': manhattan_distances,
                'embedding_drift': embedding_drift,
                'change_acceleration': acceleration,
                'mean_euclidean': np.mean(euclidean_distances),
                'std_euclidean': np.std(euclidean_distances),
                'max_change_pixels': np.sum(euclidean_distances > np.percentile(euclidean_distances, 90))
            }
        
        return self.change_metrics
    
    def detect_degradation_trends(self, threshold_percentile=75):
        """
        Detect pixels showing consistent degradation trends
        """
        if not self.change_metrics:
            self.calculate_change_metrics()
        
        years = sorted(self.change_metrics.keys())
        n_pixels = len(self.change_metrics[years[0]]['euclidean_distances'])
        
        # Create time series for each pixel
        pixel_timeseries = np.zeros((n_pixels, len(years)))
        
        for i, year in enumerate(years):
            pixel_timeseries[:, i] = self.change_metrics[year]['euclidean_distances']
        
        # Trend analysis for each pixel
        degradation_trends = []
        trend_slopes = []
        trend_pvalues = []
        
        for pixel_idx in range(n_pixels):
            # Linear regression to detect trends
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                years, pixel_timeseries[pixel_idx, :]
            )
            
            trend_slopes.append(slope)
            trend_pvalues.append(p_value)
            
            # Classify trend
            if p_value < 0.05 and slope > 0:
                if slope > np.percentile(trend_slopes, threshold_percentile):
                    degradation_trends.append('High Degradation')
                else:
                    degradation_trends.append('Moderate Degradation')
            elif p_value < 0.05 and slope < 0:
                degradation_trends.append('Improvement/Stabilization')
            else:
                degradation_trends.append('No Significant Trend')
        
        self.degradation_trends = {
            'trends': degradation_trends,
            'slopes': trend_slopes,
            'p_values': trend_pvalues,
            'pixel_timeseries': pixel_timeseries,
            'years': years
        }
        
        return self.degradation_trends
    
    def statistical_significance_tests(self):
        """
        Perform statistical tests to validate detected changes
        """
        if not self.change_metrics:
            self.calculate_change_metrics()
        
        years = sorted(self.change_metrics.keys())
        
        # Kolmogorov-Smirnov test for distribution changes
        ks_tests = {}
        reference_year = min(years)
        reference_distances = self.change_metrics[reference_year]['euclidean_distances']
        
        for year in years[1:]:
            current_distances = self.change_metrics[year]['euclidean_distances']
            ks_stat, ks_pvalue = stats.ks_2samp(reference_distances, current_distances)
            
            ks_tests[year] = {
                'ks_statistic': ks_stat,
                'p_value': ks_pvalue,
                'significant': ks_pvalue < 0.05
            }
        
        # Mann-Whitney U test for median differences
        mw_tests = {}
        for year in years[1:]:
            current_distances = self.change_metrics[year]['euclidean_distances']
            mw_stat, mw_pvalue = stats.mannwhitneyu(
                reference_distances, current_distances, alternative='two-sided'
            )
            
            mw_tests[year] = {
                'mw_statistic': mw_stat,
                'p_value': mw_pvalue,
                'significant': mw_pvalue < 0.05
            }
        
        # Kruskal-Wallis test for overall differences
        all_distances = [self.change_metrics[year]['euclidean_distances'] for year in years]
        kw_stat, kw_pvalue = stats.kruskal(*all_distances)
        
        self.statistical_tests = {
            'kolmogorov_smirnov': ks_tests,
            'mann_whitney': mw_tests,
            'kruskal_wallis': {
                'statistic': kw_stat,
                'p_value': kw_pvalue,
                'significant': kw_pvalue < 0.05
            }
        }
        
        return self.statistical_tests
    
    def visualize_temporal_analysis(self, save_plots=True):
        """
        Create comprehensive temporal analysis visualizations
        """
        if not self.change_metrics or not self.degradation_trends:
            raise ValueError("Run analysis methods first.")
        
        years = sorted(self.change_metrics.keys())
        
        # Create subplot figure
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Embedding Drift Over Time',
                'Change Distribution by Year',
                'Degradation Trend Classification',
                'Pixel-wise Trend Analysis',
                'Statistical Significance',
                'Change Acceleration'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"type": "bar"}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Embedding drift over time
        drift_values = [self.change_metrics[year]['embedding_drift'] for year in years]
        fig.add_trace(
            go.Scatter(
                x=years,
                y=drift_values,
                mode='lines+markers',
                name='Embedding Drift',
                line=dict(color='red', width=3)
            ),
            row=1, col=1
        )
        
        # 2. Change distribution by year (violin plot data preparation)
        for i, year in enumerate(years):
            distances = self.change_metrics[year]['euclidean_distances']
            fig.add_trace(
                go.Violin(
                    y=distances,
                    x=[year] * len(distances),
                    name=f'{year}',
                    showlegend=False,
                    box_visible=True
                ),
                row=1, col=2
            )
        
        # 3. Degradation trend classification
        trend_counts = pd.Series(self.degradation_trends['trends']).value_counts()
        fig.add_trace(
            go.Bar(
                x=trend_counts.index,
                y=trend_counts.values,
                marker_color=['red', 'orange', 'green', 'blue'][:len(trend_counts)],
                showlegend=False
            ),
            row=2, col=1
        )
        
        # 4. Pixel-wise trend analysis (sample of pixels)
        sample_pixels = np.random.choice(
            len(self.degradation_trends['slopes']), 
            size=min(50, len(self.degradation_trends['slopes'])), 
            replace=False
        )
        
        for pixel_idx in sample_pixels:
            pixel_data = self.degradation_trends['pixel_timeseries'][pixel_idx, :]
            trend_type = self.degradation_trends['trends'][pixel_idx]
            
            color = {'High Degradation': 'red', 
                    'Moderate Degradation': 'orange',
                    'Improvement/Stabilization': 'green',
                    'No Significant Trend': 'gray'}.get(trend_type, 'gray')
            
            fig.add_trace(
                go.Scatter(
                    x=self.degradation_trends['years'],
                    y=pixel_data,
                    mode='lines',
                    line=dict(color=color, width=1),
                    opacity=0.3,
                    showlegend=False
                ),
                row=2, col=2
            )
        
        # 5. Statistical significance
        if self.statistical_tests:
            ks_pvalues = [self.statistical_tests['kolmogorov_smirnov'][year]['p_value'] 
                         for year in years[1:]]
            fig.add_trace(
                go.Scatter(
                    x=years[1:],
                    y=ks_pvalues,
                    mode='lines+markers',
                    name='KS Test p-value',
                    line=dict(color='blue')
                ),
                row=3, col=1
            )
            
            # Add significance threshold line
            fig.add_hline(y=0.05, line_dash="dash", line_color="red", row=3, col=1)
        
        # 6. Change acceleration
        acceleration_values = [self.change_metrics[year]['change_acceleration'] for year in years]
        fig.add_trace(
            go.Scatter(
                x=years,
                y=acceleration_values,
                mode='lines+markers',
                name='Change Acceleration',
                line=dict(color='purple')
            ),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=1000,
            title_text="Permafrost Temporal Analysis Dashboard",
            showlegend=True
        )
        
        # Update axis labels
        fig.update_xaxes(title_text="Year", row=3, col=1)
        fig.update_xaxes(title_text="Year", row=3, col=2)
        fig.update_yaxes(title_text="Embedding Distance", row=1, col=1)
        fig.update_yaxes(title_text="p-value", row=3, col=1)
        fig.update_yaxes(title_text="Acceleration", row=3, col=2)
        
        fig.show()
        
        if save_plots:
            fig.write_html("permafrost_temporal_analysis.html")
        
        return fig
    
    def generate_degradation_report(self):
        """
        Generate comprehensive degradation assessment report
        """
        if not all([self.change_metrics, self.degradation_trends, self.statistical_tests]):
            raise ValueError("Complete analysis pipeline must be run first.")
        
        years = sorted(self.change_metrics.keys())
        
        # Summary statistics
        total_pixels = len(self.degradation_trends['trends'])
        high_degradation = sum(1 for t in self.degradation_trends['trends'] if t == 'High Degradation')
        moderate_degradation = sum(1 for t in self.degradation_trends['trends'] if t == 'Moderate Degradation')
        
        # Trend analysis
        mean_slope = np.mean(self.degradation_trends['slopes'])
        significant_trends = sum(1 for p in self.degradation_trends['p_values'] if p < 0.05)
        
        # Change magnitude
        latest_year = max(years)
        mean_change = self.change_metrics[latest_year]['mean_euclidean']
        max_change = np.max(self.change_metrics[latest_year]['euclidean_distances'])
        
        report = {
            'executive_summary': {
                'analysis_period': f"{min(years)}-{max(years)}",
                'total_pixels_analyzed': total_pixels,
                'high_risk_areas': high_degradation,
                'moderate_risk_areas': moderate_degradation,
                'degradation_percentage': (high_degradation + moderate_degradation) / total_pixels * 100,
                'mean_degradation_rate': mean_slope,
                'statistically_significant_changes': significant_trends / total_pixels * 100
            },
            'key_findings': {
                'accelerating_degradation': mean_slope > 0.01,
                'widespread_changes': significant_trends / total_pixels > 0.3,
                'critical_threshold_exceeded': mean_change > 0.5,
                'statistical_significance': self.statistical_tests['kruskal_wallis']['significant']
            },
            'risk_assessment': {
                'immediate_concern_areas': high_degradation,
                'monitoring_priority_areas': moderate_degradation,
                'stable_areas': sum(1 for t in self.degradation_trends['trends'] 
                                  if t in ['No Significant Trend', 'Improvement/Stabilization'])
            },
            'recommendations': {
                'enhanced_monitoring': high_degradation > total_pixels * 0.1,
                'intervention_needed': mean_slope > 0.02,
                'research_priority': significant_trends > total_pixels * 0.5
            }
        }
        
        return report

def main():
    """
    Main execution function for temporal analysis demonstration
    """
    print("Permafrost Temporal Analysis - Advanced Change Detection")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = PermafrostTemporalAnalyzer()
    
    # Load temporal data
    print("Loading temporal embedding data (2017-2024)...")
    analyzer.load_temporal_data(n_pixels=2000)
    
    # Calculate change metrics
    print("Calculating change metrics...")
    analyzer.calculate_change_metrics()
    
    # Detect degradation trends
    print("Detecting degradation trends...")
    analyzer.detect_degradation_trends()
    
    # Statistical significance tests
    print("Performing statistical significance tests...")
    analyzer.statistical_significance_tests()
    
    # Generate visualizations
    print("Creating temporal analysis visualizations...")
    analyzer.visualize_temporal_analysis()
    
    # Generate report
    print("Generating degradation assessment report...")
    report = analyzer.generate_degradation_report()
    
    # Print key findings
    print("\n" + "="*60)
    print("PERMAFROST DEGRADATION ASSESSMENT REPORT")
    print("="*60)
    
    print(f"\nAnalysis Period: {report['executive_summary']['analysis_period']}")
    print(f"Total Area Analyzed: {report['executive_summary']['total_pixels_analyzed']} pixels")
    print(f"Degradation Rate: {report['executive_summary']['degradation_percentage']:.1f}% of area showing degradation")
    print(f"High-Risk Areas: {report['executive_summary']['high_risk_areas']} pixels")
    print(f"Moderate-Risk Areas: {report['executive_summary']['moderate_risk_areas']} pixels")
    
    print(f"\nKey Findings:")
    for finding, status in report['key_findings'].items():
        status_text = "✓ YES" if status else "✗ NO"
        print(f"  {finding.replace('_', ' ').title()}: {status_text}")
    
    print(f"\nRecommendations:")
    for rec, needed in report['recommendations'].items():
        status_text = "RECOMMENDED" if needed else "Not Required"
        print(f"  {rec.replace('_', ' ').title()}: {status_text}")
    
    print(f"\nAnalysis complete! Check 'permafrost_temporal_analysis.html' for detailed visualizations.")

if __name__ == "__main__":
    main()
