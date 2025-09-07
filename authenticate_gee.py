#!/usr/bin/env python3
"""
Authenticate Google Earth Engine with ebaena@gmail.com credentials
"""

import ee
import os

def authenticate_gee():
    """Authenticate with Google Earth Engine using existing credentials"""
    try:
        # Try to authenticate with the account
        print("Authenticating with Google Earth Engine...")
        print("Account: ebaena@gmail.com")
        
        # This will open a browser for authentication
        ee.Authenticate()
        
        # Initialize after authentication
        ee.Initialize()
        
        print("✅ Authentication successful!")
        return True
        
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        return False

def test_access():
    """Test basic GEE access"""
    try:
        # Test basic functionality
        image = ee.Image('USGS/SRTMGL1_003')
        print("✅ Basic GEE access working")
        
        # Test satellite embedding collection access
        embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
        size = embeddings.size()
        print(f"✅ Satellite embedding collection accessible: {size.getInfo()} images")
        
        return True
        
    except Exception as e:
        print(f"❌ Access test failed: {e}")
        return False

if __name__ == "__main__":
    print("Google Earth Engine Authentication Setup")
    print("=" * 50)
    
    if authenticate_gee():
        print("\nTesting access...")
        if test_access():
            print("\n🎉 Ready to access real satellite embeddings!")
        else:
            print("\n❌ Access test failed")
    else:
        print("\n❌ Authentication failed")
