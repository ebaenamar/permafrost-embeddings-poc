/*
 * Permafrost Zone Analysis using Satellite Embeddings
 * Google Earth Engine JavaScript Code
 * 
 * This script analyzes permafrost zones in Arctic regions using
 * Google's AlphaEarth Foundations satellite embeddings
 */

// ============================================================================
// CONFIGURATION
// ============================================================================

// Study regions - Arctic permafrost zones
var alaskaNorthSlope = ee.Geometry.Polygon([
  [[-156.0, 70.5], [-140.0, 70.5], [-140.0, 69.0], [-156.0, 69.0]]
]);

var siberianPermafrost = ee.Geometry.Polygon([
  [[100.0, 72.0], [140.0, 72.0], [140.0, 68.0], [100.0, 68.0]]
]);

var canadianArctic = ee.Geometry.Polygon([
  [[-120.0, 69.0], [-100.0, 69.0], [-100.0, 67.0], [-120.0, 67.0]]
]);

// Select study region (change this to focus on different areas)
var studyRegion = alaskaNorthSlope;
var regionName = 'Alaska North Slope';

// Time range for analysis
var startYear = 2020;
var endYear = 2024;

// ============================================================================
// DATA ACCESS
// ============================================================================

// Access the Satellite Embedding dataset
var embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL');

print('Available embedding years:', embeddings.aggregate_array('system:index'));

// Function to get embeddings for a specific year
var getEmbeddingsForYear = function(year) {
  var startDate = ee.Date.fromYMD(year, 1, 1);
  var endDate = startDate.advance(1, 'year');
  
  var yearEmbeddings = embeddings
    .filter(ee.Filter.date(startDate, endDate))
    .filter(ee.Filter.bounds(studyRegion))
    .mosaic();
    
  return yearEmbeddings.set('year', year);
};

// ============================================================================
// PERMAFROST ANALYSIS FUNCTIONS
// ============================================================================

// Function to perform clustering analysis on embeddings
var clusterEmbeddings = function(embeddingImage, nClusters, nSamples) {
  nSamples = nSamples || 2000;
  
  // Sample pixels for training
  var training = embeddingImage.sample({
    region: studyRegion,
    scale: 100, // 100m resolution for Arctic analysis
    numPixels: nSamples,
    seed: 42,
    geometries: true
  });
  
  // Train K-means clusterer
  var clusterer = ee.Clusterer.wekaKMeans({
    nClusters: nClusters,
    maxIterations: 100
  }).train(training);
  
  // Apply clustering to the full image
  var clustered = embeddingImage.cluster(clusterer);
  
  return {
    clustered: clustered,
    clusterer: clusterer,
    training: training
  };
};

// Function to calculate embedding distance between years
var calculateEmbeddingDistance = function(img1, img2) {
  // Calculate Euclidean distance between 64D embedding vectors
  var diff = img1.subtract(img2);
  var squaredDiff = diff.multiply(diff);
  var distance = squaredDiff.reduce(ee.Reducer.sum()).sqrt();
  
  return distance.rename('embedding_distance');
};

// Function to identify potential permafrost degradation areas
var identifyDegradationAreas = function(baselineImg, currentImg, threshold) {
  threshold = threshold || 0.5; // Adjust based on analysis
  
  var distance = calculateEmbeddingDistance(baselineImg, currentImg);
  var degradationMask = distance.gt(threshold);
  
  return {
    distance: distance,
    degradationAreas: degradationMask,
    threshold: threshold
  };
};

// ============================================================================
// MAIN ANALYSIS
// ============================================================================

// Set map options
Map.setOptions('SATELLITE');
Map.centerObject(studyRegion, 6);

// Get embeddings for analysis years
var embedding2020 = getEmbeddingsForYear(2020);
var embedding2024 = getEmbeddingsForYear(2024);

print('2020 Embeddings:', embedding2020);
print('2024 Embeddings:', embedding2024);

// ============================================================================
// CLUSTERING ANALYSIS
// ============================================================================

// Perform clustering analysis on recent embeddings
var clusterResults = clusterEmbeddings(embedding2024, 8, 2000);
var clustered2024 = clusterResults.clustered;

// Visualize clusters
var clusterVis = {
  min: 0,
  max: 7,
  palette: ['#d73027', '#f46d43', '#fdae61', '#fee08b', 
           '#e6f598', '#abdda4', '#66c2a5', '#3288bd']
};

Map.addLayer(clustered2024.clip(studyRegion), clusterVis, 
             'Permafrost Clusters 2024 (' + regionName + ')');

// ============================================================================
// TEMPORAL CHANGE ANALYSIS
// ============================================================================

// Calculate embedding changes between 2020 and 2024
var changeAnalysis = identifyDegradationAreas(embedding2020, embedding2024, 0.3);
var embeddingDistance = changeAnalysis.distance;
var potentialDegradation = changeAnalysis.degradationAreas;

// Visualize embedding distance (change magnitude)
var distanceVis = {
  min: 0,
  max: 1,
  palette: ['#000080', '#0000FF', '#00FFFF', '#FFFF00', '#FF8000', '#FF0000']
};

Map.addLayer(embeddingDistance.clip(studyRegion), distanceVis, 
             'Embedding Change 2020-2024');

// Visualize potential degradation areas
Map.addLayer(potentialDegradation.updateMask(potentialDegradation).clip(studyRegion), 
             {palette: ['red']}, 'Potential Degradation Areas');

// ============================================================================
// EMBEDDING VISUALIZATION
// ============================================================================

// Visualize raw embeddings as RGB (3 dimensions of 64D space)
var embeddingVis = {
  min: -0.3, 
  max: 0.3, 
  bands: ['A01', 'A16', 'A32']
};

Map.addLayer(embedding2024.clip(studyRegion), embeddingVis, 
             'Raw Embeddings RGB (2024)');

// ============================================================================
// STATISTICS AND EXPORT
// ============================================================================

// Calculate statistics for the analysis
var clusterStats = clustered2024.reduceRegion({
  reducer: ee.Reducer.frequencyHistogram(),
  geometry: studyRegion,
  scale: 100,
  maxPixels: 1e9
});

var changeStats = embeddingDistance.reduceRegion({
  reducer: ee.Reducer.mean().combine({
    reducer2: ee.Reducer.stdDev(),
    sharedInputs: true
  }).combine({
    reducer2: ee.Reducer.max(),
    sharedInputs: true
  }),
  geometry: studyRegion,
  scale: 100,
  maxPixels: 1e9
});

print('Cluster Distribution:', clusterStats);
print('Change Statistics:', changeStats);

// Calculate area of potential degradation
var degradationArea = potentialDegradation.multiply(ee.Image.pixelArea())
  .reduceRegion({
    reducer: ee.Reducer.sum(),
    geometry: studyRegion,
    scale: 100,
    maxPixels: 1e9
  });

print('Potential Degradation Area (sq km):', 
      ee.Number(degradationArea.get('cluster')).divide(1e6));

// ============================================================================
// EXPORT FUNCTIONS
// ============================================================================

// Export clustered image
Export.image.toDrive({
  image: clustered2024.clip(studyRegion),
  description: 'permafrost_clusters_2024_' + regionName.replace(/\s+/g, '_'),
  scale: 100,
  region: studyRegion,
  maxPixels: 1e9
});

// Export change analysis
Export.image.toDrive({
  image: embeddingDistance.clip(studyRegion),
  description: 'embedding_change_2020_2024_' + regionName.replace(/\s+/g, '_'),
  scale: 100,
  region: studyRegion,
  maxPixels: 1e9
});

// ============================================================================
// LEGEND AND INSTRUCTIONS
// ============================================================================

print('='.repeat(60));
print('PERMAFROST EMBEDDING ANALYSIS - ' + regionName.toUpperCase());
print('='.repeat(60));
print('');
print('LAYERS:');
print('1. Permafrost Clusters 2024: Unsupervised clustering of embedding space');
print('2. Embedding Change 2020-2024: Magnitude of change in embedding vectors');
print('3. Potential Degradation Areas: Areas with significant embedding changes');
print('4. Raw Embeddings RGB: Direct visualization of 3 embedding dimensions');
print('');
print('INTERPRETATION:');
print('- Different clusters represent distinct landscape patterns');
print('- High embedding changes may indicate permafrost degradation');
print('- Red areas show potential degradation zones requiring further investigation');
print('');
print('NEXT STEPS:');
print('1. Validate results with ground truth data');
print('2. Correlate with temperature and precipitation data');
print('3. Extend analysis to more years and regions');
print('4. Export results for further analysis in Python');

// Add study region boundary
Map.addLayer(ee.Image().paint(studyRegion, 1, 2), 
             {palette: 'yellow'}, 'Study Region Boundary');
