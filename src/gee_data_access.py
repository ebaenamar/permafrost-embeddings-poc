"""
Real Google Earth Engine Data Access for Satellite Embeddings
This module handles authentication and data extraction from GEE
"""

import ee
import numpy as np
import pandas as pd
import geemap
from typing import Dict, List, Tuple, Optional
import json
import os
from datetime import datetime

class GEEEmbeddingExtractor:
    """
    Extract real satellite embeddings from Google Earth Engine
    """
    
    def __init__(self, service_account_key: Optional[str] = None):
        """
        Initialize GEE connection
        
        Args:
            service_account_key: Path to service account JSON key file
        """
        self.authenticated = False
        self.initialize_gee(service_account_key)
        
    def initialize_gee(self, service_account_key: Optional[str] = None):
        """Initialize Google Earth Engine authentication"""
        try:
            if service_account_key and os.path.exists(service_account_key):
                # Service account authentication
                credentials = ee.ServiceAccountCredentials(
                    email=None,  # Will be read from key file
                    key_file=service_account_key
                )
                ee.Initialize(credentials)
                print("✓ GEE authenticated with service account")
            else:
                # Interactive authentication
                try:
                    ee.Initialize(project='august-key-466319-s5')
                    self.authenticated = True
                    print("✓ GEE authenticated with existing credentials")
                except Exception as e:
                    print(f"❌ GEE authentication failed: {e}")
                    print("Please run: earthengine authenticate")
                    self.authenticated = False
            
        except Exception as e:
            print(f"❌ GEE authentication failed: {e}")
            print("Please run: earthengine authenticate")
            self.authenticated = False
    
    def get_embedding_collection(self) -> ee.ImageCollection:
        """Access the satellite embedding collection"""
        if not self.authenticated:
            raise RuntimeError("GEE not authenticated. Run initialize_gee() first.")
        
        return ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    
    def define_study_regions(self) -> Dict[str, ee.Geometry]:
        """Define permafrost study regions"""
        regions = {
            'alaska_north_slope': ee.Geometry.Polygon([
                [[-156.0, 70.5], [-140.0, 70.5], [-140.0, 69.0], [-156.0, 69.0]]
            ]),
            'siberian_permafrost': ee.Geometry.Polygon([
                [[100.0, 72.0], [140.0, 72.0], [140.0, 68.0], [100.0, 68.0]]
            ]),
            'canadian_arctic': ee.Geometry.Polygon([
                [[-120.0, 69.0], [-100.0, 69.0], [-100.0, 67.0], [-120.0, 67.0]]
            ]),
            'tibetan_plateau': ee.Geometry.Polygon([
                [[88.0, 36.0], [102.0, 36.0], [102.0, 32.0], [88.0, 32.0]]
            ])
        }
        return regions
    
    def extract_embeddings_for_region(
        self, 
        region_name: str, 
        year: int, 
        max_pixels: int = 5000,
        scale: int = 100
    ) -> Dict:
        """
        Extract embedding data for a specific region and year
        
        Args:
            region_name: Name of the study region
            year: Year to extract data for
            max_pixels: Maximum number of pixels to sample
            scale: Spatial resolution in meters
            
        Returns:
            Dictionary containing embedding data and metadata
        """
        if not self.authenticated:
            raise RuntimeError("GEE not authenticated")
        
        regions = self.define_study_regions()
        if region_name not in regions:
            raise ValueError(f"Region {region_name} not found. Available: {list(regions.keys())}")
        
        region = regions[region_name]
        
        # Get embedding collection
        embeddings = self.get_embedding_collection()
        
        # Filter by year and region
        start_date = ee.Date.fromYMD(year, 1, 1)
        end_date = start_date.advance(1, 'year')
        
        filtered_embeddings = embeddings.filter(
            ee.Filter.date(start_date, end_date)
        ).filter(
            ee.Filter.bounds(region)
        )
        
        # Mosaic tiles and clip to region
        embedding_image = filtered_embeddings.mosaic().clip(region)
        
        # Sample pixels
        sample_points = embedding_image.sample(
            region=region,
            scale=scale,
            numPixels=max_pixels,
            seed=42,
            geometries=True
        )
        
        # Convert to feature collection for export
        return {
            'image': embedding_image,
            'samples': sample_points,
            'region': region,
            'year': year,
            'region_name': region_name
        }
    
    def export_embeddings_to_drive(
        self, 
        region_name: str, 
        year: int, 
        folder_name: str = 'permafrost_embeddings'
    ):
        """
        Export embedding data to Google Drive
        
        Args:
            region_name: Name of the study region
            year: Year to extract
            folder_name: Google Drive folder name
        """
        data = self.extract_embeddings_for_region(region_name, year)
        
        # Export image
        task_image = ee.batch.Export.image.toDrive(
            image=data['image'],
            description=f'embeddings_{region_name}_{year}',
            folder=folder_name,
            scale=100,
            region=data['region'],
            maxPixels=1e9
        )
        
        # Export sample points
        task_table = ee.batch.Export.table.toDrive(
            collection=data['samples'],
            description=f'samples_{region_name}_{year}',
            folder=folder_name,
            fileFormat='CSV'
        )
        
        # Start export tasks
        task_image.start()
        task_table.start()
        
        print(f"✓ Export tasks started for {region_name} {year}")
        print(f"  - Image: {task_image.id}")
        print(f"  - Samples: {task_table.id}")
        
        return {
            'image_task': task_image,
            'table_task': task_table
        }
    
    def get_embeddings_as_array(
        self, 
        region_name: str, 
        year: int, 
        max_pixels: int = 5000
    ) -> Tuple[np.ndarray, Dict]:
        """
        Get embedding data directly as numpy array (for small regions)
        
        Args:
            region_name: Name of the study region
            year: Year to extract
            max_pixels: Maximum pixels to sample
            
        Returns:
            Tuple of (embedding_array, metadata)
        """
        data = self.extract_embeddings_for_region(region_name, year, max_pixels)
        
        # Get the sample data
        sample_data = data['samples'].getInfo()
        
        # Extract embedding vectors
        embeddings = []
        coordinates = []
        
        for feature in sample_data['features']:
            properties = feature['properties']
            coords = feature['geometry']['coordinates']
            
            # Extract the 64 embedding dimensions (A00 to A63)
            embedding_vector = []
            for i in range(64):
                band_name = f'A{i:02d}'
                if band_name in properties:
                    embedding_vector.append(properties[band_name])
                else:
                    embedding_vector.append(0.0)  # Handle missing values
            
            embeddings.append(embedding_vector)
            coordinates.append(coords)
        
        embedding_array = np.array(embeddings)
        
        metadata = {
            'region_name': region_name,
            'year': year,
            'num_pixels': len(embeddings),
            'coordinates': coordinates,
            'embedding_dimensions': 64
        }
        
        return embedding_array, metadata
    
    def extract_multi_year_data(
        self, 
        region_name: str, 
        years: List[int], 
        max_pixels: int = 2000
    ) -> Dict[int, Tuple[np.ndarray, Dict]]:
        """
        Extract embedding data for multiple years
        
        Args:
            region_name: Name of the study region
            years: List of years to extract
            max_pixels: Maximum pixels per year
            
        Returns:
            Dictionary mapping year to (embeddings, metadata)
        """
        multi_year_data = {}
        
        for year in years:
            try:
                print(f"Extracting data for {region_name} {year}...")
                embeddings, metadata = self.get_embeddings_as_array(
                    region_name, year, max_pixels
                )
                multi_year_data[year] = (embeddings, metadata)
                print(f"✓ Extracted {embeddings.shape[0]} pixels for {year}")
                
            except Exception as e:
                print(f"❌ Failed to extract {year}: {e}")
                continue
        
        return multi_year_data
    
    def validate_embedding_data(self, embeddings: np.ndarray) -> Dict:
        """
        Validate that embedding data has expected properties
        
        Args:
            embeddings: Numpy array of embedding vectors
            
        Returns:
            Validation results
        """
        validation = {
            'shape_valid': embeddings.shape[1] == 64,
            'no_nan_values': not np.isnan(embeddings).any(),
            'no_inf_values': not np.isinf(embeddings).any(),
            'unit_vectors': np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=0.1),
            'value_range': {
                'min': np.min(embeddings),
                'max': np.max(embeddings),
                'mean': np.mean(embeddings),
                'std': np.std(embeddings)
            }
        }
        
        return validation

def main():
    """
    Example usage of the GEE embedding extractor
    """
    print("Google Earth Engine Satellite Embedding Extractor")
    print("=" * 50)
    
    # Initialize extractor
    extractor = GEEEmbeddingExtractor()
    
    if not extractor.authenticated:
        print("❌ Authentication failed. Please run 'earthengine authenticate' first.")
        return
    
    # Extract data for Alaska North Slope
    try:
        print("\nExtracting embeddings for Alaska North Slope 2024...")
        embeddings, metadata = extractor.get_embeddings_as_array(
            'alaska_north_slope', 2024, max_pixels=1000
        )
        
        print(f"✓ Extracted {embeddings.shape[0]} pixels with {embeddings.shape[1]} dimensions")
        
        # Validate data
        validation = extractor.validate_embedding_data(embeddings)
        print(f"\nValidation Results:")
        for key, value in validation.items():
            if key != 'value_range':
                print(f"  {key}: {value}")
        
        print(f"  Value range: {validation['value_range']['min']:.3f} to {validation['value_range']['max']:.3f}")
        
        # Multi-year extraction
        print(f"\nExtracting multi-year data...")
        multi_year = extractor.extract_multi_year_data(
            'alaska_north_slope', 
            [2020, 2021, 2022, 2023, 2024], 
            max_pixels=500
        )
        
        print(f"✓ Extracted data for {len(multi_year)} years")
        
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        print("This might be due to:")
        print("  1. GEE authentication issues")
        print("  2. Network connectivity")
        print("  3. Data availability for the specified region/year")

if __name__ == "__main__":
    main()
