#!/usr/bin/env python3
"""
Test script to access real Google Earth Engine satellite embeddings
Using project: august-key-466319-s5
"""

import ee
import numpy as np
import sys
import os

def initialize_gee_with_project():
    """Initialize GEE with the specific Google Cloud project"""
    try:
        # Set the project ID
        project_id = 'august-key-466319-s5'
        
        # Try to initialize with the project
        ee.Initialize(project=project_id)
        print(f"✓ GEE initialized with project: {project_id}")
        return True
        
    except Exception as e:
        print(f"❌ GEE initialization failed: {e}")
        print("Trying alternative authentication methods...")
        
        try:
            # Try without project specification
            ee.Initialize()
            print("✓ GEE initialized with default credentials")
            return True
        except Exception as e2:
            print(f"❌ Default initialization also failed: {e2}")
            return False

def test_embedding_access():
    """Test access to the satellite embedding collection"""
    try:
        # Access the embedding collection
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        print("✓ Successfully accessed GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        
        # Get collection info
        collection_info = embeddings.getInfo()
        print(f"Collection type: {collection_info.get('type', 'Unknown')}")
        
        # Get available years
        years = embeddings.aggregate_array('system:index').getInfo()
        print(f"Available data: {len(years)} images")
        print(f"Sample indices: {years[:5] if len(years) > 5 else years}")
        
        return embeddings
        
    except Exception as e:
        print(f"❌ Failed to access embedding collection: {e}")
        return None

def test_small_region_extraction():
    """Test extracting embeddings from a small Arctic region"""
    try:
        # Define a small test region in Alaska
        test_region = ee.Geometry.Point([-150.0, 70.0]).buffer(10000)  # 10km buffer
        print("✓ Defined test region in Alaska")
        
        # Get embeddings for 2024
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        
        # Filter by date and region
        start_date = ee.Date('2024-01-01')
        end_date = ee.Date('2024-12-31')
        
        filtered = embeddings.filter(ee.Filter.date(start_date, end_date)).filter(
            ee.Filter.bounds(test_region)
        )
        
        print(f"Filtered collection size: {filtered.size().getInfo()}")
        
        if filtered.size().getInfo() > 0:
            # Get the first image
            first_image = filtered.first()
            
            # Get band names
            band_names = first_image.bandNames().getInfo()
            print(f"✓ Found {len(band_names)} bands")
            print(f"Sample bands: {band_names[:10]}")
            
            # Sample a few pixels
            sample = first_image.sample(
                region=test_region,
                scale=1000,  # 1km resolution for testing
                numPixels=10,
                seed=42
            )
            
            sample_data = sample.getInfo()
            print(f"✓ Extracted {len(sample_data['features'])} sample pixels")
            
            # Check the first pixel's embedding
            if sample_data['features']:
                first_pixel = sample_data['features'][0]['properties']
                embedding_values = []
                
                # Extract A00-A63 bands (the 64 embedding dimensions)
                for i in range(64):
                    band_name = f'A{i:02d}'
                    if band_name in first_pixel:
                        embedding_values.append(first_pixel[band_name])
                
                if embedding_values:
                    embedding_array = np.array(embedding_values)
                    print(f"✓ Extracted embedding vector with {len(embedding_values)} dimensions")
                    print(f"  Value range: {np.min(embedding_array):.3f} to {np.max(embedding_array):.3f}")
                    print(f"  Vector norm: {np.linalg.norm(embedding_array):.3f}")
                    print(f"  Sample values: {embedding_array[:5]}")
                    
                    return embedding_array
                else:
                    print("❌ No embedding bands found in sample")
            else:
                print("❌ No sample features returned")
        else:
            print("❌ No images found for the specified region and time")
            
    except Exception as e:
        print(f"❌ Region extraction failed: {e}")
        return None

def main():
    """Main test function"""
    print("Testing Real Google Earth Engine Satellite Embeddings")
    print("=" * 60)
    print(f"Project: august-key-466319-s5")
    print()
    
    # Step 1: Initialize GEE
    print("Step 1: Initializing Google Earth Engine...")
    if not initialize_gee_with_project():
        print("❌ Cannot proceed without GEE authentication")
        return
    
    print()
    
    # Step 2: Test collection access
    print("Step 2: Testing embedding collection access...")
    collection = test_embedding_access()
    if not collection:
        print("❌ Cannot access embedding collection")
        return
    
    print()
    
    # Step 3: Test data extraction
    print("Step 3: Testing data extraction from Arctic region...")
    embedding_sample = test_small_region_extraction()
    
    if embedding_sample is not None:
        print()
        print("✅ SUCCESS: Real satellite embeddings accessed!")
        print(f"   Extracted 64D embedding vector from Alaska")
        print(f"   Ready for permafrost analysis")
    else:
        print()
        print("❌ FAILED: Could not extract embedding data")
        print("   Check region availability and data access permissions")

if __name__ == "__main__":
    main()
