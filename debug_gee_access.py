#!/usr/bin/env python3
"""
Debug GEE access and find the correct project configuration
"""

import ee

def debug_gee_access():
    """Debug GEE authentication and project access"""
    
    print("🔍 DEBUGGING GEE ACCESS")
    print("=" * 40)
    
    # Test basic initialization
    try:
        ee.Initialize(project='august-key-466319-s5')
        print("✓ Basic GEE initialization successful")
    except Exception as e:
        print(f"❌ Basic initialization failed: {e}")
        return
    
    # Test embedding collection access
    try:
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        size = embeddings.size().getInfo()
        print(f"✓ Embedding collection accessible: {size} images")
    except Exception as e:
        print(f"❌ Embedding collection access failed: {e}")
        return
    
    # Test region definition
    try:
        alaska_region = ee.Geometry.Polygon([
            [[-156.0, 70.5], [-150.0, 70.5], [-150.0, 69.0], [-156.0, 69.0]]
        ])
        print("✓ Region geometry created")
    except Exception as e:
        print(f"❌ Region creation failed: {e}")
        return
    
    # Test filtering
    try:
        filtered = embeddings.filter(
            ee.Filter.date('2024-01-01', '2024-12-31')
        ).filter(
            ee.Filter.bounds(alaska_region)
        )
        filtered_size = filtered.size().getInfo()
        print(f"✓ Filtering works: {filtered_size} images in Alaska 2024")
    except Exception as e:
        print(f"❌ Filtering failed: {e}")
        return
    
    # Test sampling with minimal pixels
    try:
        if filtered_size > 0:
            embedding_image = filtered.first()
            
            # Try very small sample first
            sample = embedding_image.sample(
                region=alaska_region,
                scale=5000,  # Larger scale = fewer pixels
                numPixels=5,  # Very small number
                seed=42,
                geometries=True
            )
            
            sample_data = sample.getInfo()
            features = sample_data.get('features', [])
            print(f"✓ Small sampling works: {len(features)} pixels")
            
            if features:
                # Check first feature structure
                first_feature = features[0]
                props = first_feature['properties']
                coords = first_feature['geometry']['coordinates']
                
                print(f"✓ Feature structure: {len(props)} properties")
                print(f"✓ Coordinates: {coords}")
                
                # Check for embedding bands
                embedding_bands = [key for key in props.keys() if key.startswith('A')]
                print(f"✓ Embedding bands found: {len(embedding_bands)}")
                
                if len(embedding_bands) >= 64:
                    print("✅ SUCCESS: Full 64D embeddings accessible")
                    return True
                else:
                    print(f"⚠️  Warning: Only {len(embedding_bands)} embedding bands found")
        else:
            print("❌ No images found for Alaska 2024")
            
    except Exception as e:
        print(f"❌ Sampling failed: {e}")
        # Print more detailed error info
        import traceback
        traceback.print_exc()
        return
    
    return False

if __name__ == "__main__":
    success = debug_gee_access()
    if success:
        print(f"\n🎉 GEE ACCESS FULLY WORKING")
    else:
        print(f"\n❌ GEE access needs troubleshooting")
