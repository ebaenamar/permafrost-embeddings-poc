# Setting Up Real Google Earth Engine Data

## Overview

This project uses real Google Earth Engine satellite embeddings for permafrost analysis.

## Why Real Data Matters

The Google Earth Engine satellite embeddings (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) contain:

- **Real temporal patterns** from Sentinel-1, Sentinel-2, Landsat data
- **Spatial context** from actual Arctic permafrost regions
- **Unit-normalized vectors** (L2 norm ≈ 1.0)

## Data Source
- **Source**: `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` collection
- **Training**: AlphaEarth Foundations model on Sentinel-1/2, Landsat
- **Dimensions**: 64D compressed representation of multi-sensor time-series
- **Coverage**: Global, with focus on Arctic regions for this project
- **Resolution**: ~1km pixels with annual temporal resolution
- **Validation**: Unit vectors, realistic value ranges, spatial coherence
- **Advantages**: Scientifically valid, real geographic patterns, publishable results
- **Requirements**: GEE authentication, internet connection

## Authentication Setup

### Option 1: Interactive Authentication (Recommended for Development)

```bash
# Install Earth Engine API
pip install earthengine-api

# Authenticate (opens browser)
earthengine authenticate

# Initialize in Python
import ee
ee.Initialize()
```

### Option 2: Service Account (Recommended for Production)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing
3. Enable Earth Engine API
4. Create a service account
5. Download JSON key file
6. Set environment variable:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-key.json"
```

## Using Real Data

### Basic Usage

```python
from src.permafrost_clustering import PermafrostEmbeddingAnalyzer

# Initialize with real data mode
analyzer = PermafrostEmbeddingAnalyzer(use_real_data=True)

# Load real embeddings from Alaska North Slope 2024
embeddings = analyzer.load_real_gee_data(
    region_name='alaska_north_slope',
    year=2024,
    max_pixels=5000
)

# Proceed with analysis
analyzer.perform_clustering(n_clusters=6)
```

### Available Regions

- `alaska_north_slope`: Continuous permafrost zone
- `siberian_permafrost`: Large-scale Siberian analysis  
- `canadian_arctic`: Discontinuous permafrost patterns
- `tibetan_plateau`: High-altitude permafrost

### Multi-year Analysis

```python
from src.gee_data_access import GEEEmbeddingExtractor

extractor = GEEEmbeddingExtractor()
multi_year_data = extractor.extract_multi_year_data(
    'alaska_north_slope',
    years=[2020, 2021, 2022, 2023, 2024],
    max_pixels=2000
)
```

## Data Export for Large-scale Analysis

For processing large regions, export data to Google Drive first:

```python
extractor = GEEEmbeddingExtractor()

# Export to Google Drive
tasks = extractor.export_embeddings_to_drive(
    region_name='alaska_north_slope',
    year=2024,
    folder_name='permafrost_embeddings'
)

# Check export status in GEE Code Editor or Earth Engine Apps
```

## Validation

The system automatically validates real embedding data:

```python
validation = extractor.validate_embedding_data(embeddings)
print(validation)
# Expected output:
# {
#   'shape_valid': True,           # 64 dimensions
#   'no_nan_values': True,         # No missing values
#   'no_inf_values': True,         # No infinite values  
#   'unit_vectors': True,          # Normalized vectors
#   'value_range': {...}           # Typical range: -0.5 to 0.5
# }
```

## Troubleshooting

### Authentication Issues

```bash
# Reset authentication
earthengine authenticate --force

# Check authentication status
python -c "import ee; ee.Initialize(); print('✓ Authenticated')"
```

### Data Access Issues

1. **Region not available**: Check if embeddings exist for your region/year
2. **Quota exceeded**: Reduce `max_pixels` parameter
3. **Network timeout**: Retry with smaller regions

### Fallback Behavior

If real data access fails, the system automatically falls back to simulated data:

```python
# This will try real data first, then fallback to simulated
analyzer = PermafrostEmbeddingAnalyzer(use_real_data=True)
embeddings = analyzer.load_real_gee_data()  # May fallback to simulated
```

## Performance Considerations

### Memory Usage
- **Small regions** (< 5,000 pixels): Direct array extraction
- **Large regions** (> 10,000 pixels): Use export to Drive workflow

### Processing Time
- **Direct extraction**: ~30 seconds for 5,000 pixels
- **Export workflow**: ~5-10 minutes for large regions

### Rate Limits
- **Concurrent requests**: Max 3 simultaneous extractions
- **Daily quota**: Varies by account type (free vs paid)

## Real vs Simulated Data Comparison

| Aspect | Real GEE Data | Simulated Data |
|--------|---------------|----------------|
| **Authenticity** | ✅ Actual satellite patterns | ❌ Synthetic patterns |
| **Temporal accuracy** | ✅ Real seasonal cycles | ❌ Simplified trends |
| **Spatial coherence** | ✅ True geographic patterns | ❌ Random spatial distribution |
| **Scientific validity** | ✅ Publishable results | ❌ Demonstration only |
| **Setup complexity** | ⚠️ Requires GEE auth | ✅ Works immediately |
| **Processing speed** | ⚠️ Network dependent | ✅ Instant |

## Example: Complete Real Data Workflow

```python
#!/usr/bin/env python3
"""
Complete workflow using real GEE satellite embeddings
"""

from src.gee_data_access import GEEEmbeddingExtractor
from src.permafrost_clustering import PermafrostEmbeddingAnalyzer
from src.temporal_analysis import PermafrostTemporalAnalyzer

def main():
    # 1. Initialize with real data
    print("Initializing GEE connection...")
    extractor = GEEEmbeddingExtractor()
    
    if not extractor.authenticated:
        print("❌ GEE authentication required")
        print("Run: earthengine authenticate")
        return
    
    # 2. Extract multi-year data
    print("Extracting real embedding data...")
    multi_year_data = extractor.extract_multi_year_data(
        'alaska_north_slope',
        years=[2020, 2021, 2022, 2023, 2024],
        max_pixels=3000
    )
    
    # 3. Clustering analysis on latest year
    print("Performing clustering analysis...")
    analyzer = PermafrostEmbeddingAnalyzer(use_real_data=True)
    analyzer.embedding_data = multi_year_data[2024][0]  # Use 2024 data
    
    optimization = analyzer.find_optimal_clusters()
    cluster_stats = analyzer.perform_clustering(
        n_clusters=optimization['optimal_clusters']
    )
    
    # 4. Temporal change analysis
    print("Analyzing temporal changes...")
    temporal_analyzer = PermafrostTemporalAnalyzer()
    
    # Convert multi-year data to temporal analyzer format
    for year, (embeddings, metadata) in multi_year_data.items():
        temporal_analyzer.embedding_timeseries[year] = embeddings
    
    temporal_analyzer.calculate_change_metrics()
    temporal_analyzer.detect_degradation_trends()
    
    # 5. Generate report
    report = temporal_analyzer.generate_degradation_report()
    
    print("✅ Analysis complete with real satellite data!")
    print(f"Analyzed {len(multi_year_data)} years of data")
    print(f"Degradation rate: {report['executive_summary']['degradation_percentage']:.1f}%")

if __name__ == "__main__":
    main()
```

## Next Steps for Hackathon

1. **Authenticate with GEE**: Run `earthengine authenticate`
2. **Test real data access**: Run the example workflow above
3. **Scale analysis**: Export larger regions to Google Drive
4. **Validate results**: Compare with known permafrost maps
5. **Present findings**: Use real data for credible climate impact assessment
