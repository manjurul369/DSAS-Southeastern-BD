/******************************************************************************
 MULTI-TEMPORAL MNDWI IMAGES FOR SHORELINE DELINEATION
 Char Sharat–Patenga coast, Bangladesh | 1990, 1995, 2000, 2005, 2010, 2015,
 2020 and 2025

 Google Earth Engine (JavaScript Code Editor) script for manuscript Section 3.1
 (upstream of the Python analysis in this repository).

 For every target year the script:
   1. searches Landsat Collection 2 Tier 1 Level-2 surface reflectance scenes
      between 1 January and 31 March (Landsat 5 TM for 1990–2010, Landsat 8 OLI
      for 2015–2020, Landsat 9 OLI-2 for 2025);
   2. masks fill, cloud, dilated cloud, cloud shadow, snow and (Landsat 8/9)
      cirrus pixels with QA_PIXEL, and saturated green/SWIR1 pixels with
      QA_RADSAT;
   3. mosaics scenes acquired on the same date only, and selects the date
      closest to 15 February with >= 80% clear coverage of the AOI in February;
      otherwise the January–March date with the best clear coverage (>= 60%);
      otherwise the best available date;
   4. computes MNDWI = (Green − SWIR1) / (Green + SWIR1) (Xu, 2006) from the
      scaled surface reflectance (TM bands 2 and 5; OLI/OLI-2 bands 3 and 6);
   5. exports one Float32 GeoTIFF per year (EPSG:32646, 30 m, NoData −9999)
      and a CSV report of the selected scene of every year to Google Drive.

 Shorelines were then digitised manually from the MNDWI images in a GIS and
 analysed with the standalone DSAS 6.1 application (data/dsas/).

 HOW TO RUN
   1. Open https://code.earthengine.google.com and paste this script.
   2. Import the study-area polygon (Assets > shapefile or a drawn geometry)
      and name the import: aoi
   3. Create the Google Drive folder named in EXPORT_FOLDER (default: mndwi).
   4. Click Run, then start the GeoTIFF and CSV tasks in the Tasks panel.
*******************************************************************************/


// ============================================================================
// 1. SETTINGS
// ============================================================================

var studyAOI = aoi;

var studyRegion = (typeof studyAOI.geometry === 'function')
  ? studyAOI.geometry()
  : studyAOI;

var YEARS = [
  1990,
  1995,
  2000,
  2005,
  2010,
  2015,
  2020,
  2025
];

var TARGET_MONTH = 2;
var TARGET_DAY = 15;

// Search January 1 to March 31.
var SEARCH_START_MONTH = 1;
var SEARCH_END_MONTH = 4;

// Selection thresholds.
var PREFERRED_FEB_COVERAGE = 80;
var MIN_FALLBACK_COVERAGE = 60;

var EXPORT_SCALE = 30;
var EXPORT_CRS = 'EPSG:32646';

// Google Drive folder name.
// Create this folder in Google Drive before starting the export tasks.
var EXPORT_FOLDER = 'mndwi';

var NODATA_VALUE = -9999;

var MNDWI_VIS = {
  min: -1,
  max: 1,
  palette: [
    '8c510a',
    'd8b365',
    'f6e8c3',
    'c7eae5',
    '5ab4ac',
    '01665e'
  ]
};


// ============================================================================
// 2. MAP SETUP
// ============================================================================

Map.centerObject(studyRegion, 10);

Map.addLayer(
  studyRegion,
  {color: 'yellow'},
  'Study AOI',
  true
);

print('==========================================');
print('MNDWI PROCESSING STARTED');
print('Target years:', YEARS);
print('Output: Google Drive folder', EXPORT_FOLDER);
print('CRS:', EXPORT_CRS);
print('Resolution:', EXPORT_SCALE);
print('==========================================');


// ============================================================================
// 3. LANDSAT COLLECTIONS
// ============================================================================

var LT05 = ee.ImageCollection(
  'LANDSAT/LT05/C02/T1_L2'
);

var LC08 = ee.ImageCollection(
  'LANDSAT/LC08/C02/T1_L2'
);

var LC09 = ee.ImageCollection(
  'LANDSAT/LC09/C02/T1_L2'
);


// ============================================================================
// 4. SENSOR CONFIGURATION
// ============================================================================

function getSensorConfig(year) {

  if (year <= 2010) {

    return {
      sensor: 'Landsat 5 TM',
      collection: LT05,
      green: 'SR_B2',
      swir1: 'SR_B5',
      cirrusBit: -1,
      saturationBits: (1 << 1) | (1 << 4)
    };

  }

  if (year <= 2020) {

    return {
      sensor: 'Landsat 8 OLI',
      collection: LC08,
      green: 'SR_B3',
      swir1: 'SR_B6',
      cirrusBit: 2,
      saturationBits: (1 << 2) | (1 << 5)
    };

  }

  return {
    sensor: 'Landsat 9 OLI-2',
    collection: LC09,
    green: 'SR_B3',
    swir1: 'SR_B6',
    cirrusBit: 2,
    saturationBits: (1 << 2) | (1 << 5)
  };

}


// ============================================================================
// 5. DATE PROPERTY
// ============================================================================

function addDateProperty(image) {

  image = ee.Image(image);

  var dateText = ee.Date(
    image.get('system:time_start')
  ).format('YYYY-MM-dd');

  return image.set('ACQ_DATE', dateText);

}


// ============================================================================
// 6. PIXEL-LEVEL QA MASKING
// ============================================================================

function maskLandsat(image, config) {

  image = ee.Image(image);

  var qa = image.select('QA_PIXEL');

  // Fill
  var fill = qa.bitwiseAnd(1 << 0).eq(0);

  // Dilated cloud
  var dilatedCloud = qa.bitwiseAnd(1 << 1).eq(0);

  // Cloud
  var cloud = qa.bitwiseAnd(1 << 3).eq(0);

  // Cloud shadow
  var shadow = qa.bitwiseAnd(1 << 4).eq(0);

  // Snow
  var snow = qa.bitwiseAnd(1 << 5).eq(0);

  var clear = fill
    .and(dilatedCloud)
    .and(cloud)
    .and(shadow)
    .and(snow);

  // Cirrus bit is used for Landsat 8/9.
  if (config.cirrusBit >= 0) {

    var cirrus = qa.bitwiseAnd(
      1 << config.cirrusBit
    ).eq(0);

    clear = clear.and(cirrus);

  }

  // Saturation only in MNDWI bands.
  var notSaturated = image
    .select('QA_RADSAT')
    .bitwiseAnd(config.saturationBits)
    .eq(0);

  return image
    .updateMask(clear)
    .updateMask(notSaturated);

}


// ============================================================================
// 7. SURFACE REFLECTANCE SCALING
// ============================================================================

function scaleMNDWIBands(image, config) {

  image = ee.Image(image);

  var scaled = image
    .select([
      config.green,
      config.swir1
    ])
    .multiply(0.0000275)
    .add(-0.2);

  return scaled.rename([
    'GREEN',
    'SWIR1'
  ]);

}


// ============================================================================
// 8. CALCULATE MNDWI
// ============================================================================

function calculateMNDWI(cleanMosaic) {

  var green = cleanMosaic.select('GREEN');

  var swir1 = cleanMosaic.select('SWIR1');

  var denominator = green.add(swir1);

  var mndwi = green
    .subtract(swir1)
    .divide(denominator)
    .updateMask(
      denominator.abs().gt(0.000001)
    )
    .rename('MNDWI')
    .toFloat()
    .clip(studyRegion);

  return mndwi;

}


// ============================================================================
// 9. BUILD SAME-DATE CANDIDATE TABLE
// ============================================================================

function buildCandidateTable(year, config) {

  var start = ee.Date.fromYMD(
    year,
    SEARCH_START_MONTH,
    1
  );

  var end = ee.Date.fromYMD(
    year,
    SEARCH_END_MONTH,
    1
  );

  var raw = config.collection
    .filterBounds(studyRegion)
    .filterDate(start, end)
    .map(addDateProperty);

  print(
    year + ' archive scene count:',
    raw.size()
  );

  var uniqueDates = ee.List(
    raw.aggregate_array('ACQ_DATE')
  ).distinct().sort();

  var dateRows = uniqueDates.map(function(dateText) {

    dateText = ee.String(dateText);

    var sameDate = raw.filter(
      ee.Filter.eq('ACQ_DATE', dateText)
    );

    // Mask before mosaicking.
    var cleanBands = sameDate.map(function(image) {

      return scaleMNDWIBands(
        maskLandsat(image, config),
        config
      );

    });

    // Same-date mosaicking only.
    var mosaic = ee.ImageCollection(
      cleanBands
    ).mosaic();

    // Both required bands must be valid.
    // Cloudy/unobserved pixels count as zero.
    var valid = mosaic
      .mask()
      .reduce(ee.Reducer.min())
      .unmask(0, false)
      .rename('valid');

    var stats = valid.reduceRegion({

      reducer: ee.Reducer.mean(),

      geometry: studyRegion,

      scale: EXPORT_SCALE,

      crs: EXPORT_CRS,

      maxPixels: 1e13,

      tileScale: 4

    });

    var clearFraction = ee.Number(
      stats.get('valid', 0)
    );

    var acquisitionDate = ee.Date(dateText);

    var targetDate = ee.Date.fromYMD(
      year,
      TARGET_MONTH,
      TARGET_DAY
    );

    var dateDifference = acquisitionDate
      .difference(targetDate, 'day')
      .abs();

    var month = ee.Number.parse(
      dateText.slice(5, 7)
    );

    // Score prioritizes clear coverage.
    var fallbackScore = clearFraction
      .multiply(1000)
      .subtract(dateDifference);

    return ee.Feature(null, {

      year: year,

      date: dateText,

      month: month,

      clear_coverage_pct: clearFraction.multiply(100),

      day_difference_from_15_feb: dateDifference,

      scene_count: sameDate.size(),

      fallback_score: fallbackScore

    });

  });

  return {

    raw: raw,

    sceneCount: raw.size(),

    candidates: ee.FeatureCollection(dateRows)

  };

}


// ============================================================================
// 10. SELECT THE BEST AVAILABLE DATE
// ============================================================================

function getSelectionInfo(year, config, table) {

  var candidates = table.candidates;

  var candidateCount = candidates.size();

  // Preferred: February and at least 80% clear coverage.
  var februaryPreferred = candidates
    .filter(ee.Filter.eq('month', 2))
    .filter(
      ee.Filter.gte(
        'clear_coverage_pct',
        PREFERRED_FEB_COVERAGE
      )
    )
    .sort('day_difference_from_15_feb');

  // Fallback: January-March and at least 60% coverage.
  var fallbackAcceptable = candidates
    .filter(
      ee.Filter.gte(
        'clear_coverage_pct',
        MIN_FALLBACK_COVERAGE
      )
    )
    .sort('fallback_score', false);

  // Last fallback: best available date, regardless of coverage.
  var sentinel = ee.Feature(null, {

    date: 'NO_SCENES',

    month: -1,

    clear_coverage_pct: -1,

    day_difference_from_15_feb: 99999,

    scene_count: 0,

    fallback_score: -999999

  });

  var safeCandidates = candidates.merge(
    ee.FeatureCollection([sentinel])
  );

  var bestAny = safeCandidates.sort(
    'fallback_score',
    false
  );

  var selected = ee.Feature(
    ee.Algorithms.If(

      februaryPreferred.size().gt(0),

      februaryPreferred.first(),

      ee.Algorithms.If(

        fallbackAcceptable.size().gt(0),

        fallbackAcceptable.first(),

        bestAny.first()

      )

    )
  );

  var selectionType = ee.String(
    ee.Algorithms.If(

      februaryPreferred.size().gt(0),

      'FEBRUARY_PREFERRED',

      ee.Algorithms.If(

        fallbackAcceptable.size().gt(0),

        'JAN_MAR_BEST_COVERAGE',

        'LOW_COVERAGE_BEST_AVAILABLE'

      )

    )
  );

  return ee.Dictionary(
    ee.Algorithms.If(

      candidateCount.gt(0),

      ee.Dictionary({

        valid: true,

        year: year,

        date: selected.get('date'),

        month: selected.get('month'),

        clear_coverage_pct: selected.get(
          'clear_coverage_pct'
        ),

        scene_count: selected.get('scene_count'),

        candidate_date_count: candidateCount,

        archive_scene_count: table.sceneCount,

        selection_type: selectionType

      }),

      ee.Dictionary({

        valid: false,

        year: year,

        date: 'NO_SCENES',

        clear_coverage_pct: 0,

        scene_count: 0,

        candidate_date_count: 0,

        archive_scene_count: table.sceneCount,

        selection_type: 'NO_SCENES'

      })

    )
  );

}


// ============================================================================
// 11. SUMMARY REPORT
// ============================================================================

var summaryRows = [];

var completedYears = 0;

var summaryExportStarted = false;

function addSummaryRow(properties) {

  summaryRows.push(
    ee.Feature(null, properties)
  );

  completedYears++;

  print(
    'Completed year checks:',
    completedYears,
    '/',
    YEARS.length
  );

  // Create the CSV after all eight years finish checking.
  if (
    completedYears === YEARS.length &&
    !summaryExportStarted
  ) {

    summaryExportStarted = true;

    Export.table.toDrive({

      collection: ee.FeatureCollection(summaryRows),

      description: 'MNDWI_CharSharat_Patenga_Selection_Report_1990_2025',

      folder: EXPORT_FOLDER,

      fileNamePrefix: 'MNDWI_CharSharat_Patenga_Selection_Report_1990_2025',

      fileFormat: 'CSV'

    });

    print('CSV selection report task created.');

  }

}


// ============================================================================
// 12. PROCESS EACH YEAR
// ============================================================================

function processYear(year) {

  var config = getSensorConfig(year);

  print('----------------------------------------------');

  print('Processing year:', year);

  print('Sensor:', config.sensor);

  var table = buildCandidateTable(year, config);

  var selection = getSelectionInfo(
    year,
    config,
    table
  );

  selection.evaluate(function(info) {

    // No available scenes.
    if (
      !info ||
      !info.valid ||
      info.date === 'NO_SCENES'
    ) {

      print(
        'NO SCENES FOUND:',
        year
      );

      addSummaryRow({

        year: year,

        sensor: config.sensor,

        selected_date: 'NO_SCENES',

        selection_type: 'NO_SCENES',

        clear_coverage_pct: 0,

        scene_count: 0,

        candidate_date_count: 0,

        archive_scene_count: info
          ? info.archive_scene_count
          : 0,

        export_status: 'NOT_EXPORTED_NO_SCENES'

      });

      return;

    }

    var selectedDate = info.date;

    print('YEAR:', year);

    print('Selected date:', selectedDate);

    print('Selection type:', info.selection_type);

    print('Clear AOI coverage:', info.clear_coverage_pct, '%');

    print('Scene count:', info.scene_count);


    // ------------------------------------------------------------
    // Rebuild selected same-date scenes.
    // ------------------------------------------------------------

    var start = ee.Date(selectedDate);

    var end = start.advance(1, 'day');

    var selectedScenes = config.collection

      .filterBounds(studyRegion)

      .filterDate(start, end)

      .map(function(image) {

        return scaleMNDWIBands(
          maskLandsat(image, config),
          config
        );

      });


    var cleanMosaic = ee.ImageCollection(
      selectedScenes
    ).mosaic();


    // ------------------------------------------------------------
    // Calculate MNDWI.
    // ------------------------------------------------------------

    var mndwi = calculateMNDWI(cleanMosaic);


    // ------------------------------------------------------------
    // DISPLAY
    // ------------------------------------------------------------

    Map.addLayer(

      mndwi,

      MNDWI_VIS,

      'MNDWI ' + year,

      year === 2025

    );


    // ------------------------------------------------------------
    // EXPORT GEOTIFF
    // ------------------------------------------------------------

    var exportImage = mndwi

      .unmask(NODATA_VALUE, false)

      .toFloat();


    Export.image.toDrive({

      image: exportImage,

      description: 'MNDWI_CharSharat_Patenga_' + year,

      folder: EXPORT_FOLDER,

      fileNamePrefix:
        'MNDWI_CharSharat_Patenga_' +
        year +
        '_' +
        selectedDate.replace(/-/g, ''),

      region: studyRegion,

      scale: EXPORT_SCALE,

      crs: EXPORT_CRS,

      maxPixels: 1e13,

      fileFormat: 'GeoTIFF',

      formatOptions: {

        cloudOptimized: true,

        noData: NODATA_VALUE

      }

    });


    print(
      'GeoTIFF export task created:',
      year
    );


    // ------------------------------------------------------------
    // ADD YEAR TO REPORT
    // ------------------------------------------------------------

    addSummaryRow({

      year: year,

      sensor: config.sensor,

      selected_date: selectedDate,

      selection_type: info.selection_type,

      clear_coverage_pct: info.clear_coverage_pct,

      scene_count: info.scene_count,

      candidate_date_count: info.candidate_date_count,

      archive_scene_count: info.archive_scene_count,

      export_status: 'EXPORT_TASK_CREATED'

    });

  }, function(error) {

    print(
      'ERROR IN YEAR:',
      year,
      error
    );

    addSummaryRow({

      year: year,

      sensor: config.sensor,

      selected_date: 'ERROR',

      selection_type: 'EVALUATION_ERROR',

      clear_coverage_pct: 0,

      scene_count: 0,

      candidate_date_count: 0,

      archive_scene_count: 0,

      export_status: 'ERROR_CHECK_CONSOLE'

    });

  });

}


// ============================================================================
// 13. RUN ALL EIGHT YEARS
// ============================================================================

YEARS.forEach(function(year) {

  processYear(year);

});


print('================================================');

print('ALL YEAR CHECKS SUBMITTED.');

print('Expected years:');

print(YEARS);

print('All successful MNDWI layers will appear in Layers.');

print('Start the GeoTIFF and CSV tasks from the Tasks panel.');

print('================================================');