#!/usr/bin/env python3
"""
Test real Google Earth Engine satellite embeddings using API key
"""

import ee
import numpy as np
import os

# Set the API key
API_KEY = "AIzaSyCGPIq3PuD38_w6-Zzr7l7Gryyk2uUoxbE"

def initialize_gee_with_api_key():
    """Initialize GEE with API key"""
    try:
        # Set the API key as environment variable
        os.environ['GOOGLE_API_KEY'] = API_KEY
        
        # Initialize with API key
        ee.Initialize(opt_url='https://earthengine.googleapis.com', 
                     opt_credentials=None)
        
        print("✓ GEE initialized with API key")
        return True
        
    except Exception as e:
        print(f"❌ API key initialization failed: {e}")
        
        # Try alternative initialization
        try:
            ee.Initialize()
            print("✓ GEE initialized with default method")
            return True
        except Exception as e2:
            print(f"❌ All initialization methods failed: {e2}")
            return False

def test_embedding_collection():
    """Test access to satellite embedding collection"""
    try:
        # Access the embedding collection
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        
        # Get basic info
        size = embeddings.size().getInfo()
        print(f"✓ Embedding collection size: {size} images")
        
        # Get date range
        dates = embeddings.aggregate_array('system:time_start').getInfo()
        if dates:
            first_date = ee.Date(dates[0]).format('YYYY-MM-dd').getInfo()
            last_date = ee.Date(dates[-1]).format('YYYY-MM-dd').getInfo()
            print(f"✓ Date range: {first_date} to {last_date}")
        
        return embeddings
        
    except Exception as e:
        print(f"❌ Collection access failed: {e}")
        return None

def extract_alaska_embeddings():
    """Extract real embeddings from Alaska North Slope"""
    try:
        # Define Alaska North Slope region
        alaska_region = ee.Geometry.Polygon([
            [[-155.0, 70.2], [-145.0, 70.2], [-145.0, 69.5], [-155.0, 69.5]]
        ])
        
        print("✓ Defined Alaska North Slope region")
        
        # Get 2024 embeddings
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        
        # Filter by 2024 and region
        filtered = embeddings.filter(
            ee.Filter.date('2024-01-01', '2024-12-31')
        ).filter(
            ee.Filter.bounds(alaska_region)
        )
        
        print(f"✓ Filtered collection size: {filtered.size().getInfo()}")
        
        if filtered.size().getInfo() > 0:
            # Get the mosaic
            embedding_image = filtered.mosaic().clip(alaska_region)
            
            # Sample pixels
            sample = embedding_image.sample(
                region=alaska_region,
                scale=500,  # 500m resolution
                numPixels=100,
                seed=42,
                geometries=True
            )
            
            # Get sample data
            sample_data = sample.getInfo()
            features = sample_data.get('features', [])
            
            print(f"✓ Extracted {len(features)} sample pixels")
            
            if features:
                # Process first pixel
                first_pixel = features[0]['properties']
                
                # Extract embedding dimensions A00-A63
                embedding_vector = []
                for i in range(64):
                    band_name = f'A{i:02d}'
                    if band_name in first_pixel:
                        embedding_vector.append(first_pixel[band_name])
                
                if len(embedding_vector) == 64:
                    embedding_array = np.array(embedding_vector)
                    
                    print(f"✓ Real 64D embedding extracted!")
                    print(f"  Vector norm: {np.linalg.norm(embedding_array):.3f}")
                    print(f"  Value range: [{np.min(embedding_array):.3f}, {np.max(embedding_array):.3f}]")
                    print(f"  Sample values: {embedding_array[:5]}")
                    
                    # Validate it's a proper embedding
                    is_unit_vector = abs(np.linalg.norm(embedding_array) - 1.0) < 0.1
                    has_reasonable_range = np.max(np.abs(embedding_array)) < 1.0
                    
                    print(f"  Unit vector: {is_unit_vector}")
                    print(f"  Reasonable range: {has_reasonable_range}")
                    
                    return embedding_array, features
                else:
                    print(f"❌ Expected 64 dimensions, got {len(embedding_vector)}")
            else:
                print("❌ No features in sample")
        else:
            print("❌ No images found for Alaska 2024")
            
    except Exception as e:
        print(f"❌ Alaska extraction failed: {e}")
        
    return None, None

def main():
    """Main test function"""
    print("Testing Real Satellite Embeddings with API Key")
    print("=" * 55)
    
    # Step 1: Initialize
    if not initialize_gee_with_api_key():
        print("❌ Cannot proceed without GEE access")
        return
    
    # Step 2: Test collection access
    print("\nTesting embedding collection access...")
    collection = test_embedding_collection()
    if not collection:
        print("❌ Cannot access embedding collection")
        return
    
    # Step 3: Extract real data
    print("\nExtracting real embeddings from Alaska...")
    embedding_data, all_features = extract_alaska_embeddings()
    
    if embedding_data is not None:
        print(f"\n🎉 SUCCESS! Real satellite embeddings accessed")
        print(f"   ✓ Extracted 64D embedding from Alaska North Slope")
        print(f"   ✓ {len(all_features)} pixels available for analysis")
        print(f"   ✓ Ready for permafrost clustering analysis")
        
        # Save sample for further use
        np.save('alaska_sample_embedding.npy', embedding_data)
        print(f"   ✓ Sample saved to alaska_sample_embedding.npy")
        
    else:
        print(f"\n❌ Failed to extract real embedding data")

if __name__ == "__main__":
    main()
