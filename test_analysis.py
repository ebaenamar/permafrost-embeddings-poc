#!/usr/bin/env python3
"""
Test the core permafrost analysis functionality
"""

import numpy as np
import sys
sys.path.append('src')

def test_permafrost_analysis():
    """Test the main analysis pipeline"""
    
    print("🧪 TESTING PERMAFROST ANALYSIS")
    print("=" * 40)
    
    # Test 1: Load real embedding data
    try:
        embeddings = np.load('real_alaska_embeddings_full.npy')
        coordinates = np.load('real_alaska_coordinates.npy')
        print(f"✓ Data loaded: {embeddings.shape} embeddings, {coordinates.shape} coordinates")
    except FileNotFoundError as e:
        print(f"❌ Data loading failed: {e}")
        return False
    
    # Test 2: Import core modules
    try:
        from permafrost_clustering import PermafrostEmbeddingAnalyzer
        print("✓ Core analysis module imported")
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False
    
    # Test 3: Initialize analyzer
    try:
        analyzer = PermafrostEmbeddingAnalyzer(embedding_data=embeddings)
        print("✓ Analyzer initialized")
    except Exception as e:
        print(f"❌ Analyzer initialization failed: {e}")
        return False
    
    # Test 4: Preprocessing
    try:
        analyzer.preprocess_data()
        print(f"✓ Data preprocessed: {analyzer.scaled_data.shape}")
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return False
    
    # Test 5: Clustering
    try:
        cluster_stats = analyzer.perform_clustering(n_clusters=3)
        print("✓ Clustering completed")
        
        for cluster_name, stats in cluster_stats.items():
            print(f"   {cluster_name}: {stats['size']} pixels ({stats['percentage']:.1f}%)")
            
    except Exception as e:
        print(f"❌ Clustering failed: {e}")
        return False
    
    # Test 6: Dimensionality reduction
    try:
        dim_results = analyzer.dimensionality_reduction()
        print("✓ Dimensionality reduction completed")
        
        if 'pca' in dim_results:
            variance = dim_results['pca']['explained_variance']
            print(f"   PCA variance explained: {variance.sum():.3f}")
            
    except Exception as e:
        print(f"❌ Dimensionality reduction failed: {e}")
        return False
    
    # Test 7: Generate report
    try:
        report = analyzer.generate_report()
        print("✓ Report generated")
        print(f"   Total pixels: {report['summary']['total_pixels']}")
        print(f"   Clusters found: {report['summary']['num_clusters']}")
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        return False
    
    print(f"\n🎯 ANALYSIS SUMMARY:")
    print(f"   • {len(embeddings)} pixels from Alaska North Slope")
    print(f"   • {embeddings.shape[1]}D satellite embeddings")
    print(f"   • {report['summary']['num_clusters']} distinct clusters identified")
    print(f"   • Analysis pipeline working correctly")
    
    return True

if __name__ == "__main__":
    success = test_permafrost_analysis()
    if success:
        print(f"\n✅ ALL TESTS PASSED - CODE IS WORKING")
    else:
        print(f"\n❌ TESTS FAILED")
