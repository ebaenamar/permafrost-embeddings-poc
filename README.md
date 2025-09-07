# Permafrost Zone Exploration using Satellite Embeddings

## Proof of Concept for Climate Change Hackathon

This project uses Google's AlphaEarth Foundations satellite embeddings to explore and analyze permafrost zones in Arctic regions. The approach leverages 64-dimensional embedding vectors that capture multi-sensor temporal patterns to identify permafrost characteristics and potential degradation.

## Overview

Permafrost degradation is a critical climate change indicator. This POC uses satellite embeddings to:

1. **Identify Permafrost Patterns**: Use unsupervised clustering on 64D embeddings to detect permafrost zones
2. **Temporal Analysis**: Compare embeddings across years (2017-2024) to detect changes
3. **Degradation Detection**: Identify areas showing signs of permafrost thaw through embedding similarity analysis
4. **Visualization**: Create interactive maps showing permafrost zones and change patterns

## Data Sources

This project uses **real Google Earth Engine satellite embeddings** from the AlphaEarth Foundations model:

- Accesses Google's `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` collection via Earth Engine
- Requires Google Earth Engine authentication (see [SETUP_REAL_DATA.md](SETUP_REAL_DATA.md))
- 64-dimensional embeddings capturing multi-sensor temporal patterns
- Covers Arctic regions with annual temporal resolution
- Provides scientifically valid results for climate research

**Authentication Required**: Ensure you have completed the GEE authentication process described in the setup guide.


## Key Features

- **Multi-sensor Integration**: Embeddings trained on Sentinel-1, Sentinel-2, Landsat data
- **Temporal Context**: Annual embeddings capture seasonal and long-term patterns
- **Spatial Context**: Embeddings include spatial relationships for cleaner boundaries
- **Unsupervised Analysis**: No need for labeled training data

## Technical Approach

### 1. Satellite Embeddings
- Access Google Earth Engine's `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` collection
- 64-band images representing compressed multi-sensor time-series
- Focus on Arctic regions with known permafrost presence

### 2. Clustering Analysis
- **✅ K-means clustering on 64D embedding space** - Implemented with optimal cluster selection
- **✅ Identify distinct landscape patterns related to permafrost** - 3 permafrost zones detected in Alaska
- **✅ Compare cluster stability across years** - Multi-year stability analysis with center distance metrics
- **✅ Enhanced cluster statistics** - Compactness, mean embeddings, and variability measures

### 3. Change Detection
- **✅ Temporal comparison of embedding vectors** - Multi-year embedding extraction and comparison
- **✅ Calculate embedding distance metrics between years** - Euclidean and cosine distance analysis
- **✅ Identify pixels with significant embedding changes** - Statistical threshold-based change detection
- **✅ Degradation trend analysis** - 2-sigma threshold for significant permafrost changes

## Project Structure

```
permafrost-embeddings-poc/
├── README.md
├── requirements.txt
├── src/
│   ├── earth_engine_analysis.js    # GEE JavaScript code
│   ├── permafrost_clustering.py    # Python clustering analysis
│   ├── temporal_analysis.py        # Change detection code
│   └── visualization.py            # Dashboard and plotting
├── data/
│   └── permafrost_regions.geojson  # Study area boundaries
├── notebooks/
│   └── exploration.ipynb           # Jupyter notebook for analysis
└── docs/
    └── methodology.md              # Detailed methodology
```

## Getting Started

1. Set up Google Earth Engine authentication
2. Install Python dependencies: `pip install -r requirements.txt`
3. Run the Earth Engine analysis in GEE Code Editor
4. Execute Python scripts for clustering and visualization

## Study Areas

Initial focus on:
- Alaska North Slope
- Siberian permafrost regions  
- Canadian Arctic Archipelago
- Tibetan Plateau (high-altitude permafrost)

## Climate Impact

This analysis can help identify:
- Permafrost thaw acceleration
- Vulnerable permafrost zones
- Carbon release risk areas
- Infrastructure impact zones

## Hackathon Presentation

The POC demonstrates how AI-powered satellite analysis can provide scalable monitoring of critical climate indicators without requiring extensive labeled datasets or computational resources for model training.
