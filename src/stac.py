import io
import os
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np
import rasterio as r
from rasterio import shutil as rio_shutil
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_origin, array_bounds
from affine import Affine
from rasterio.warp import transform_bounds
from rasterio import windows
from rasterio.enums import Resampling
from rasterio.control import GroundControlPoint
import pystac_client
import planetary_computer

from src.inference import SENTINEL_2_BAND_IDS

PLANETARY_COMPUTER_STAC_URL = 'https://planetarycomputer.microsoft.com/api/stac/v1'
EARTH_SEARCH_STAC_URL = 'https://earth-search.aws.element84.com/v1'
SENTINEL_2_COLLECTION = 'sentinel-2-l2a'
SENTINEL_2_L1C_COLLECTION = 'sentinel-2-l1c'
SENTINEL_2_BAND_ORDER = ['blue', 'green', 'red', 'nir', 'swir16', 'swir22']

# Radiometrically Terrain Corrected: analysis-ready, calibrated linear-scale
# backscatter. The alternative, raw sentinel-1-grd, needs the thermal-noise-
# removal/calibration/terrain-correction steps this tool's README has users
# run manually in SNAP; this tool calibrates it (see download_sentinel_1_grd_window)
# but doesn't terrain-correct it, so it isn't geometrically equivalent to RTC
# (see MANUAL.md) -- it's offered because, for some use cases, users have found
# its results preferable despite that.
SENTINEL_1_COLLECTION = 'sentinel-1-rtc'
SENTINEL_1_GRD_COLLECTION = 'sentinel-1-grd'
SENTINEL_1_BAND_ORDER = ['vh', 'vv']

# Items of the same acquisition date can come from different, adjacent tiles/orbits
# that aren't necessarily on the same CRS/pixel grid (e.g. neighboring Sentinel-2
# tiles straddling a UTM zone boundary). Mosaicking onto one common, bbox-sized
# grid in a fixed CRS (matching the approach in the reference notebook) sidesteps
# that, at the cost of one resampling pass even for a single-item "group".
MOSAIC_CRS = 'EPSG:3857'
MOSAIC_RESOLUTION = 10  # meters

def group_items_by_date(items, split_by_orbit=False):
    '''
    Groups STAC items by acquisition date (UTC), so that several scenes covering
    the same AOI on the same date (e.g. adjacent tiles/orbits) can be downloaded
    and mosaicked together as one. Returns a list of (date, items) tuples, most
    recent date first; each group's items keep their original relative order.

    If split_by_orbit, items are also split by ascending/descending overpass
    direction (sat:orbit_state) before grouping -- relevant for Sentinel-1, where
    ascending and descending scenes view the ground from different geometries and
    shouldn't be mosaicked together. A date with both then becomes two separate
    (date, items) entries, each with only one orbit direction's items.
    '''
    def group_key(item):
        date = item.datetime.date()
        return (date, item.properties.get('sat:orbit_state', 'unknown')) if split_by_orbit else date

    groups = {}
    for item in items:
        groups.setdefault(group_key(item), []).append(item)

    sorted_keys = sorted(groups, reverse=True)
    if split_by_orbit:
        return [(key[0], groups[key]) for key in sorted_keys]
    return [(key, groups[key]) for key in sorted_keys]

def search_sentinel_2(bbox, date_start, date_end, max_cloud_cover=90, limit=50):
    '''
    bbox: (min_lon, min_lat, max_lon, max_lat), in EPSG:4326.
    date_start, date_end: 'YYYY-MM-DD' strings.
    Returns signed pystac Items (most recent first), so their asset hrefs can be read directly.
    '''
    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER_STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[SENTINEL_2_COLLECTION],
        bbox=bbox,
        datetime=f'{date_start}/{date_end}',
        query={'eo:cloud_cover': {'lt': max_cloud_cover}},
        limit=limit
    )
    items = list(search.item_collection())
    # the server's query-extension support is inconsistent, so re-check client-side
    items = [item for item in items if item.properties.get('eo:cloud_cover', 0) < max_cloud_cover]
    items.sort(key=lambda item: item.datetime, reverse=True)
    return items

def get_sentinel_2_item_boa_offset(item):
    '''
    Mirrors get_sentinel_2_safe_folder_boa_offset in src/inference.py: Sentinel-2 L2A
    products since processing baseline 04.00 apply a constant -1000 offset to every
    band's digital numbers, to allow representing negative reflectances. Planetary
    Computer's STAC items don't expose the actual per-band metadata value (unlike a
    .SAFE product's own MTD_MSIL2A.xml), so the standard ESA constant is used instead.
    '''
    baseline = float(item.properties.get('s2:processing_baseline', '0'))
    return -1000 if baseline>=4.0 else 0

def build_mosaic_grid(bbox, resolution=MOSAIC_RESOLUTION):
    '''bbox: (min_lon, min_lat, max_lon, max_lat) in EPSG:4326. Returns (transform, width, height, crs) of a common grid covering it, in MOSAIC_CRS.'''
    min_x, min_y, max_x, max_y = transform_bounds('EPSG:4326', MOSAIC_CRS, *bbox)
    width = max(1, round((max_x-min_x)/resolution))
    height = max(1, round((max_y-min_y)/resolution))
    transform = from_origin(min_x, max_y, resolution, resolution)
    return transform, width, height, MOSAIC_CRS

def read_band_mosaic(hrefs, transform, width, height, resampling, offsets=None):
    '''
    Reads one band from each of several remote COG assets (only the pixels inside
    the (transform, width, height) grid are fetched, not the whole scenes), onto
    that common grid, and composites them with first-valid-pixel-wins (items
    earlier in `hrefs` take priority). offsets, if given, is a per-item constant
    added to that item's values (after masking nodata) before compositing, e.g.
    to correct Sentinel-2's processing-baseline digital number offset.
    '''
    composite = None
    for index, href in enumerate(hrefs):
        with r.open(href) as dataset:
            with WarpedVRT(dataset, crs=MOSAIC_CRS, transform=transform, width=width, height=height,
                            resampling=resampling, src_nodata=dataset.nodata, nodata=0) as vrt:
                band = vrt.read(1).astype(np.float32)
        if offsets is not None and offsets[index]:
            valid = band!=0
            band[valid] = np.clip(band[valid]+offsets[index], 0, None)
        if composite is None:
            composite = band
        else:
            composite = np.where(composite!=0, composite, band)
    return composite

def download_sentinel_2_window(items, bbox, output_path, progress_callback=None):
    '''
    Downloads only the bbox-cropped region (EPSG:4326: min_lon, min_lat, max_lon, max_lat)
    of the blue/green/red/nir/swir16/swir22 bands directly from each item's remote
    Cloud-Optimized GeoTIFF assets (only the needed pixels are fetched, not the full
    scenes), mosaicking them together if more than one item is given (e.g. several
    scenes from the same date), and writes the result as a single local GeoTIFF
    compatible with the tool's Sentinel-2 input.

    progress_callback(bands_done, bands_total), if given, is called after each
    item/band (including SCL) combination finishes downloading.
    '''
    transform, width, height, crs = build_mosaic_grid(bbox)
    band_names = SENTINEL_2_BAND_ORDER + ['SCL']
    bands_total = len(band_names)*len(items)
    bands_done = 0

    offsets = [get_sentinel_2_item_boa_offset(item) for item in items]

    bands = []
    for name in SENTINEL_2_BAND_ORDER:
        hrefs = [item.assets[SENTINEL_2_BAND_IDS[name]].href for item in items]
        bands.append(read_band_mosaic(hrefs, transform, width, height, Resampling.bilinear, offsets=offsets))
        bands_done += len(items)
        if progress_callback:
            progress_callback(bands_done, bands_total)

    # SCL (scene classification, for cloud/cloud-shadow masking) is categorical,
    # so it must be resampled with nearest neighbor, not bilinear, and never offset
    scl_hrefs = [item.assets['SCL'].href for item in items]
    bands.append(read_band_mosaic(scl_hrefs, transform, width, height, Resampling.nearest))
    bands_done += len(items)
    if progress_callback:
        progress_callback(bands_done, bands_total)

    data = np.stack(bands).astype(np.float32)

    profile = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': len(band_names),
        'dtype': 'float32',
        'crs': crs,
        'transform': transform,
        'compress': 'lzw',
    }
    with r.open(output_path, 'w', **profile) as dst:
        dst.write(data)
        dst.descriptions = band_names

    return output_path

def search_sentinel_1(bbox, date_start, date_end, limit=50):
    '''
    bbox: (min_lon, min_lat, max_lon, max_lat), in EPSG:4326.
    date_start, date_end: 'YYYY-MM-DD' strings.
    Returns signed pystac Items (most recent first) that have both VH and VV assets.
    '''
    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER_STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[SENTINEL_1_COLLECTION],
        bbox=bbox,
        datetime=f'{date_start}/{date_end}',
        limit=limit
    )
    items = list(search.item_collection())
    items = [item for item in items if 'vh' in item.assets and 'vv' in item.assets]
    items.sort(key=lambda item: item.datetime, reverse=True)
    return items

def download_sentinel_1_window(items, bbox, output_path, progress_callback=None):
    '''
    Downloads only the bbox-cropped region (EPSG:4326: min_lon, min_lat, max_lon, max_lat)
    of the VH and VV bands directly from each item's remote Cloud-Optimized GeoTIFF
    assets (only the needed pixels are fetched, not the full scenes), mosaicking them
    together if more than one item is given (e.g. adjacent orbits/frames from the same
    date), and writes the result as a single local GeoTIFF (VH first, then VV, as
    dB-scale backscatter) compatible with the tool's Sentinel-1 input, with the
    "SAR data is in dB" option checked.

    progress_callback(bands_done, bands_total), if given, is called after each
    item/band combination finishes downloading.
    '''
    transform, width, height, crs = build_mosaic_grid(bbox)
    bands_total = len(SENTINEL_1_BAND_ORDER)*len(items)
    bands_done = 0

    bands = []
    for name in SENTINEL_1_BAND_ORDER:
        hrefs = [item.assets[name].href for item in items]
        bands.append(read_band_mosaic(hrefs, transform, width, height, Resampling.bilinear))
        bands_done += len(items)
        if progress_callback:
            progress_callback(bands_done, bands_total)

    # the source assets are linear-scale; compositing above relies on 0 meaning
    # "no data" (a real dB value can legitimately be 0, so that must happen before
    # converting), and the final file keeps that same nodata=0 convention after
    # conversion rather than leaving nodata pixels as -inf
    data = np.stack(bands).astype(np.float32)
    nodata_mask = data==0
    with np.errstate(divide='ignore'):
        data = 10*np.log10(data)
    data[nodata_mask] = 0

    profile = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': len(SENTINEL_1_BAND_ORDER),
        'dtype': 'float32',
        'crs': crs,
        'transform': transform,
        'nodata': 0,
        'compress': 'lzw',
    }
    with r.open(output_path, 'w', **profile) as dst:
        dst.write(data)
        dst.descriptions = SENTINEL_1_BAND_ORDER

    return output_path

def search_sentinel_1_grd(bbox, date_start, date_end, limit=50):
    '''Same as search_sentinel_1, but against the raw (uncalibrated, ungeocoded) sentinel-1-grd collection.'''
    catalog = pystac_client.Client.open(
        PLANETARY_COMPUTER_STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[SENTINEL_1_GRD_COLLECTION],
        bbox=bbox,
        datetime=f'{date_start}/{date_end}',
        limit=limit
    )
    items = list(search.item_collection())
    items = [item for item in items if 'vh' in item.assets and 'vv' in item.assets]
    items.sort(key=lambda item: item.datetime, reverse=True)
    return items

def _parse_s1_grd_lut(href, value_tag):
    '''
    Parses one of a GRD item's calibration/noise annotation XML files (ESA's
    standard format: a coarse line/pixel grid of values across the scene) into
    arrays suitable for scipy.interpolate.RegularGridInterpolator.
    '''
    with urllib.request.urlopen(href) as resp:
        content = resp.read()
    root = ET.fromstring(content)
    list_tag = 'calibrationVectorList' if value_tag=='sigmaNought' else 'noiseRangeVectorList'
    vec_tag = 'calibrationVector' if value_tag=='sigmaNought' else 'noiseRangeVector'
    lines, grids, pixels_ref = [], [], None
    for vec in root.find(list_tag).findall(vec_tag):
        pixels = [int(x) for x in vec.find('pixel').text.split()]
        if pixels_ref is None:
            pixels_ref = pixels
        lines.append(int(vec.find('line').text))
        grids.append([float(x) for x in vec.find(value_tag).text.split()])
    return np.array(lines, dtype=np.float64), np.array(pixels_ref, dtype=np.float64), np.array(grids, dtype=np.float64)

def _interp_s1_grd_lut(lines, pixels, grid, row_coords, col_coords):
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((lines, pixels), grid, bounds_error=False, fill_value=None)
    rr, cc = np.meshgrid(row_coords, col_coords, indexing='ij')
    return interp(np.stack([rr.ravel(), cc.ravel()], axis=-1)).reshape(rr.shape)

def _native_window_for_bbox(ds, bbox, margin_px=100):
    '''
    Raw GRD assets have no CRS/affine transform -- they're geocoded with a
    coarse grid of Ground Control Points (GCPs) in EPSG:4326 instead (native
    ground-range geometry, not yet orthorectified). rasterio.transform.from_gcps
    fits a single approximate affine from them, good enough (plus a safety
    margin) to locate the native-pixel window covering our bbox; the precise
    GCP-based warp itself is done later by WarpedVRT once the array carries
    real GCPs (see calibrate_sentinel_1_grd_band).
    '''
    from rasterio.transform import from_gcps
    approx_transform = ~from_gcps(ds.gcps[0])
    min_lon, min_lat, max_lon, max_lat = bbox
    cols, rows = [], []
    for lon, lat in [(min_lon,min_lat), (min_lon,max_lat), (max_lon,min_lat), (max_lon,max_lat)]:
        col, row = approx_transform*(lon, lat)
        cols.append(col); rows.append(row)
    col0, col1 = max(0, int(min(cols))-margin_px), min(ds.width, int(max(cols))+margin_px)
    row0, row1 = max(0, int(min(rows))-margin_px), min(ds.height, int(max(rows))+margin_px)
    return windows.Window(col0, row0, col1-col0, row1-row0)

def calibrate_sentinel_1_grd_band(item, pol, transform, width, height):
    '''
    Radiometrically calibrates (digital numbers -> sigma0 backscatter, with
    thermal noise subtracted) one polarization of a raw sentinel-1-grd item,
    using its own calibration/noise annotation files, then warps it onto the
    given common (transform, width, height) grid in MOSAIC_CRS. This replicates
    SNAP's "S-1 Thermal Noise Removal" + "Calibrate" steps, but *not*
    "Range-Doppler Terrain Correction" -- there's no DEM-based orthorectification
    here, only the GCP-based geocoding every GRD product already carries. See
    MANUAL.md for what that means for accuracy relative to RTC.
    '''
    dn_href = item.assets[pol].href
    cal_href = item.assets[f'schema-calibration-{pol}'].href
    noise_href = item.assets[f'schema-noise-{pol}'].href

    with r.open(dn_href) as ds:
        win = _native_window_for_bbox(ds, transform_bounds(MOSAIC_CRS, 'EPSG:4326',
            *windows.bounds(windows.Window(0, 0, width, height), transform)))
        dn = ds.read(1, window=win, boundless=True, fill_value=0).astype(np.float64)
        window_gcps = [GroundControlPoint(row=g.row-win.row_off, col=g.col-win.col_off, x=g.x, y=g.y, z=g.z, id=g.id)
                       for g in ds.gcps[0]]
        gcp_crs = ds.gcps[1]

    row_coords = win.row_off + np.arange(win.height)
    col_coords = win.col_off + np.arange(win.width)
    cal_lines, cal_pixels, cal_grid = _parse_s1_grd_lut(cal_href, 'sigmaNought')
    sigma_lut = _interp_s1_grd_lut(cal_lines, cal_pixels, cal_grid, row_coords, col_coords)
    noise_lines, noise_pixels, noise_grid = _parse_s1_grd_lut(noise_href, 'noiseRangeLut')
    noise_lut = _interp_s1_grd_lut(noise_lines, noise_pixels, noise_grid, row_coords, col_coords)

    valid = dn!=0
    sigma0 = np.zeros_like(dn)
    # thermal-noise subtraction can fully cancel the signal over very smooth/dark
    # surfaces (e.g. open water -- exactly where a flood map needs signal), giving
    # an exact-zero sigma0 for an otherwise genuinely valid pixel. Flooring those
    # to a small positive epsilon (a physically tiny backscatter value, ~-80 dB)
    # instead of leaving them at 0 keeps them distinguishable from true nodata
    # and avoids log10(0)=-inf corrupting whole tiles through the model's
    # receptive field later on.
    calibrated = np.clip(dn[valid]**2-noise_lut[valid], 0, None)/(sigma_lut[valid]**2)
    sigma0[valid] = np.where(calibrated==0, 1e-8, calibrated)
    sigma0 = sigma0.astype(np.float32)

    # Step 1: GCP-based warp (the "ellipsoid geocoding" every GRD product gets)
    # onto a plain, affine-georeferenced grid, letting GDAL auto-compute the
    # destination extent/resolution -- passing an explicit transform/width/height
    # here makes rasterio's WarpedVRT silently return an all-nodata result for a
    # GCP-only source, so that's done as a separate, ordinary step 2 instead.
    tmp_path = f'/vsimem/_s1_grd_{pol}_{id(sigma0)}.tif'
    with r.open(tmp_path, 'w', driver='GTiff', height=sigma0.shape[0], width=sigma0.shape[1],
                count=1, dtype='float32', nodata=0, gcps=window_gcps, crs=gcp_crs) as dst:
        dst.write(sigma0, 1)
    try:
        with r.open(tmp_path) as src:
            with WarpedVRT(src, src_crs=gcp_crs, crs=MOSAIC_CRS, resampling=Resampling.bilinear, src_nodata=0, nodata=0) as vrt1:
                step1_transform, step1_w, step1_h = vrt1.transform, vrt1.width, vrt1.height
                step1_data = vrt1.read(1)
    finally:
        rio_shutil.delete(tmp_path)

    tmp_path2 = f'/vsimem/_s1_grd_{pol}_{id(sigma0)}_geocoded.tif'
    with r.open(tmp_path2, 'w', driver='GTiff', height=step1_h, width=step1_w, count=1,
                dtype='float32', crs=MOSAIC_CRS, transform=step1_transform, nodata=0) as dst:
        dst.write(step1_data, 1)
    try:
        # Step 2: ordinary affine-to-affine resample onto the requested grid
        with r.open(tmp_path2) as src2:
            with WarpedVRT(src2, crs=MOSAIC_CRS, transform=transform, width=width, height=height,
                            resampling=Resampling.bilinear, src_nodata=0, nodata=0) as vrt2:
                return vrt2.read(1)
    finally:
        rio_shutil.delete(tmp_path2)

PREVIEW_MAX_SIZE = 1024  # pixels, longest side of a georeferenced preview

def georeference_sentinel_1_grd_preview(item, pil_image):
    '''
    A sentinel-1-grd item's quick-look thumbnail is a downsampled copy of the
    measurement image in its raw acquisition geometry, not a north-up map:
    ascending passes come out upside-down, descending ones mirrored, and either
    way the swath is a rotated parallelogram rather than its axis-aligned bbox.
    Stretching it over item.bbox therefore shows it flipped and misplaced.

    This warps it onto a north-up EPSG:3857 grid (what the preview map draws in)
    covering the scene, using the GCPs of the item's own VV measurement asset
    (only its header is read) rescaled to the thumbnail's size. Returns
    (bbox, RGBA image), with everything outside the swath transparent.
    '''
    with r.open(item.assets['vv'].href) as ds:
        full_w, full_h = ds.width, ds.height
        gcps, gcp_crs = ds.gcps

    thumb_w, thumb_h = pil_image.size
    scale_x, scale_y = thumb_w/full_w, thumb_h/full_h
    thumb_gcps = [GroundControlPoint(row=g.row*scale_y, col=g.col*scale_x, x=g.x, y=g.y, z=g.z, id=g.id)
                  for g in gcps]

    # item.bbox can be smaller than the area the image actually covers (some
    # items' footprint traces only the valid-data area, a few km inside the
    # image edges), so using it alone as the destination grid would clip the
    # swath's corners; cover the GCPs' full extent too. The thumbnail's black
    # nodata border, which that extent also takes in, is made transparent.
    bbox = (min(item.bbox[0], min(g.x for g in gcps)), min(item.bbox[1], min(g.y for g in gcps)),
            max(item.bbox[2], max(g.x for g in gcps)), max(item.bbox[3], max(g.y for g in gcps)))

    src = np.asarray(pil_image.convert('RGBA'), dtype=np.uint8).transpose(2, 0, 1).copy()
    # the thumbnail has no alpha of its own: opaque except its zero-filled border
    src[3] = np.where(src[:3].any(axis=0), 255, 0)
    return _warp_preview(src, bbox, gcps=thumb_gcps, src_crs=gcp_crs)

# Per-channel output ranges (2nd-98th percentile) of ESA's GRD quick-look
# images, which colour dual-pol scenes as R=VV, G=VH, B=VH/VV amplitude.
# RTC previews are stretched to the same ranges so both levels look alike.
QUICK_LOOK_CHANNEL_RANGES = [(24, 130), (25, 208), (30, 88)]

def render_sentinel_1_rtc_preview(item):
    '''
    sentinel-1-rtc items mostly carry no preview image at all (only some older
    ones have a server-rendered one), so this builds one from the data itself:
    reads the coarsest overview of the VV/VH COGs that is still at least
    PREVIEW_MAX_SIZE pixels on its longest side (not the full scenes), colours
    it like a GRD quick-look (R=VV, G=VH, B=VH/VV, as amplitudes) and warps it
    onto the same north-up grid GRD previews use. Returns (bbox, RGBA image),
    with nodata transparent.
    '''
    bands = {}
    for name in ('vv', 'vh'):
        data, src_transform, crs, nodata, data_bbox = _read_preview_overview(item.assets[name].href)
        data = data[0].astype(np.float32)
        valid = np.isfinite(data) & (data > 0)
        if nodata is not None:
            valid &= data != nodata
        bands[name] = np.where(valid, data, np.nan)

    h, w = bands['vv'].shape
    amp_vv, amp_vh = np.sqrt(bands['vv']), np.sqrt(bands['vh'])
    valid = np.isfinite(amp_vv) & np.isfinite(amp_vh)

    src = np.zeros((4, h, w), dtype=np.uint8)
    with np.errstate(invalid='ignore', divide='ignore'):
        channels = [amp_vv, amp_vh, amp_vh/amp_vv]
    for c, channel in enumerate(channels):
        values = channel[valid]
        if values.size == 0:
            continue
        lo, hi = np.percentile(values, [2, 98])
        out_lo, out_hi = QUICK_LOOK_CHANNEL_RANGES[c]
        scaled = out_lo + (channel-lo)/max(hi-lo, 1e-12)*(out_hi-out_lo)
        src[c] = np.where(valid, np.clip(np.nan_to_num(scaled), 1, 255), 0).astype(np.uint8)
    src[3] = np.where(valid, 255, 0)

    # cover the raster's full extent as well as item.bbox, as for GRD
    return _warp_preview(src, _union_bbox(item.bbox, data_bbox), src_transform=src_transform, src_crs=crs)

# JPEG2000 files can only be read remotely tile by tile; older L1C TCI.jp2
# files use 256-pixel tiles (~1800 per file, minutes to read even at overview
# resolution), recent ones 1024-pixel tiles (~2 s). Below this, don't try.
MIN_REMOTE_JP2_BLOCK_SIZE = 1024

def render_sentinel_2_preview(item):
    '''
    Planetary Computer's L2A items no longer reliably carry a 'rendered_preview',
    nor earth-search's L1C items a 'thumbnail' (recent ones have neither), and
    the fallback 'visual' asset is the full-resolution true-colour image (10980
    pixels square: tens of seconds to fetch) in the tile's UTM grid, which is
    misplaced if stretched over item.bbox. So this:
    - uses the item's small 'thumbnail' (L1C's ~90 KB preview.jpg, which covers
      the whole tile, north-up in its UTM grid) when there is one, placed with
      the 'visual' asset's proj: metadata (no extra requests);
    - otherwise, as for Sentinel-1 RTC, reads only a coarse overview of the
      'visual' image (8-bit RGB already; a COG for L2A, a JPEG2000 for L1C) --
      except for a small-tiled JPEG2000, which would take minutes, so it gets
      no preview instead.
    Either way the result is warped onto the same north-up grid the other
    previews use. Returns (bbox, RGBA image) with nodata transparent, or None.
    '''
    # earth-search's L1C bucket is public but needs unsigned requests (see
    # read_band_mosaic_unsigned); harmless for Planetary Computer's https hrefs
    os.environ.setdefault('AWS_NO_SIGN_REQUEST', 'YES')
    visual = item.assets['visual']

    if 'thumbnail' in item.assets and 'proj:transform' in visual.extra_fields and 'proj:shape' in visual.extra_fields:
        from PIL import Image
        with urllib.request.urlopen(_https_href(item.assets['thumbnail'].href)) as response:
            thumb = Image.open(io.BytesIO(response.read())).convert('RGB')
        full_h, full_w = visual.extra_fields['proj:shape']
        full_transform = Affine(*visual.extra_fields['proj:transform'][:6])
        crs = visual.extra_fields.get('proj:code') or item.properties.get('proj:code') \
            or f"EPSG:{visual.extra_fields.get('proj:epsg') or item.properties['proj:epsg']}"
        src_transform = full_transform * Affine.scale(full_w/thumb.width, full_h/thumb.height)
        rgb = np.asarray(thumb, dtype=np.uint8).transpose(2, 0, 1)
        # preview.jpg fills no-data with white, which can't be told apart from
        # (saturated) clouds by colour, so mask with the item's valid-data
        # footprint polygon instead
        from rasterio.features import geometry_mask
        from rasterio.warp import transform_geom
        footprint = transform_geom('EPSG:4326', crs, item.geometry)
        inside = geometry_mask([footprint], out_shape=(thumb.height, thumb.width), transform=src_transform, invert=True)
        src = np.concatenate([rgb, np.where(inside, 255, 0).astype(np.uint8)[None]])
        data_bbox = transform_bounds(crs, 'EPSG:4326', *array_bounds(full_h, full_w, full_transform))
        return _warp_preview(src, _union_bbox(item.bbox, data_bbox), src_transform=src_transform, src_crs=crs)

    with r.open(visual.href) as ds:
        if ds.driver.startswith('JP2') and min(ds.block_shapes[0]) < MIN_REMOTE_JP2_BLOCK_SIZE:
            return None
    data, src_transform, crs, nodata, data_bbox = _read_preview_overview(visual.href)
    rgb = data[:3].astype(np.uint8)
    # the TCI's nodata (outside the swath) is black, whether tagged (L2A) or not (L1C)
    valid = rgb.any(axis=0)
    if nodata is not None:
        valid &= ~(data[:3]==nodata).all(axis=0)
    src = np.concatenate([rgb, np.where(valid, 255, 0).astype(np.uint8)[None]])
    return _warp_preview(src, _union_bbox(item.bbox, data_bbox), src_transform=src_transform, src_crs=crs)

def _read_preview_overview(href):
    '''
    Reads all bands of the coarsest overview of a remote raster that is still
    at least PREVIEW_MAX_SIZE pixels on its longest side (the full raster if it
    has no overviews). Returns (data, transform, crs, nodata, bbox), with the
    transform scaled to the overview's pixels and bbox the raster's full extent
    in EPSG:4326.
    '''
    with r.open(href) as ds:
        factors = ds.overviews(1)
        # overview_level=i opens the overview decimated by factors[i]
        usable = [i for i, f in enumerate(factors) if max(ds.width, ds.height)/f >= PREVIEW_MAX_SIZE]
        level = usable[-1] if usable else None
        full_w, full_h, full_transform, crs, nodata = ds.width, ds.height, ds.transform, ds.crs, ds.nodata
        bbox = transform_bounds(crs, 'EPSG:4326', *ds.bounds)
    with r.open(href, **({} if level is None else {'overview_level': level})) as ovr:
        data = ovr.read()
    h, w = data.shape[1:]
    return data, full_transform * full_transform.scale(full_w/w, full_h/h), crs, nodata, bbox

def _https_href(href):
    '''earth-search gives s3:// hrefs, which urllib can't fetch; roda.sentinel-hub.com
    is a public https mirror of the same Sinergise buckets, keyed the same way.'''
    return 'https://roda.sentinel-hub.com/' + href[len('s3://'):] if href.startswith('s3://') else href

def _union_bbox(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

def _warp_preview(src_rgba, bbox, **src_georeferencing):
    '''
    Warps a (4, h, w) uint8 RGBA array, georeferenced by src_georeferencing
    (rasterio.warp.reproject's gcps= or src_transform=, plus src_crs=), onto a
    north-up EPSG:3857 grid (what the preview map draws in) covering bbox
    (EPSG:4326), at most PREVIEW_MAX_SIZE pixels on its longest side. Anything
    outside the source stays fully transparent. Returns (bbox, PIL RGBA image).
    '''
    from rasterio.warp import reproject
    from PIL import Image

    min_x, min_y, max_x, max_y = transform_bounds('EPSG:4326', MOSAIC_CRS, *bbox)
    resolution = max(max_x-min_x, max_y-min_y)/PREVIEW_MAX_SIZE
    dst_w = max(1, round((max_x-min_x)/resolution))
    dst_h = max(1, round((max_y-min_y)/resolution))
    dst_transform = from_origin(min_x, max_y, resolution, resolution)

    dst = np.zeros((4, dst_h, dst_w), dtype=np.uint8)
    reproject(src_rgba, dst, dst_transform=dst_transform, dst_crs=MOSAIC_CRS,
              resampling=Resampling.bilinear, **src_georeferencing)
    return bbox, Image.fromarray(dst.transpose(1, 2, 0), 'RGBA')

def download_sentinel_1_grd_window(items, bbox, output_path, progress_callback=None):
    '''
    Downloads only the bbox-cropped region of the VH and VV bands from each raw
    sentinel-1-grd item, radiometrically calibrates them (see
    calibrate_sentinel_1_grd_band), mosaics them together if more than one item
    is given, and writes the result as a single local GeoTIFF (VH first, then
    VV, as dB-scale backscatter) compatible with the tool's Sentinel-1 input --
    the same format download_sentinel_1_window produces, but NOT terrain-corrected.

    progress_callback(bands_done, bands_total), if given, is called after each
    item/band combination finishes downloading.
    '''
    transform, width, height, crs = build_mosaic_grid(bbox)
    bands_total = len(SENTINEL_1_BAND_ORDER)*len(items)
    bands_done = 0

    bands = []
    for name in SENTINEL_1_BAND_ORDER:
        composite = None
        for item in items:
            band = calibrate_sentinel_1_grd_band(item, name, transform, width, height)
            composite = band if composite is None else np.where(composite!=0, composite, band)
            bands_done += 1
            if progress_callback:
                progress_callback(bands_done, bands_total)
        bands.append(composite)

    data = np.stack(bands).astype(np.float32)
    nodata_mask = data==0
    with np.errstate(divide='ignore'):
        data = 10*np.log10(data)
    data[nodata_mask] = 0

    profile = {
        'driver': 'GTiff', 'height': height, 'width': width, 'count': len(SENTINEL_1_BAND_ORDER),
        'dtype': 'float32', 'crs': crs, 'transform': transform, 'nodata': 0, 'compress': 'lzw',
    }
    with r.open(output_path, 'w', **profile) as dst:
        dst.write(data)
        dst.descriptions = SENTINEL_1_BAND_ORDER

    return output_path


def search_sentinel_2_l1c(bbox, date_start, date_end, max_cloud_cover=90, limit=50):
    '''Same as search_sentinel_2, but against earth-search's sentinel-2-l1c collection (Planetary Computer only hosts L2A).'''
    catalog = pystac_client.Client.open(EARTH_SEARCH_STAC_URL)
    search = catalog.search(
        collections=[SENTINEL_2_L1C_COLLECTION],
        bbox=bbox,
        datetime=f'{date_start}/{date_end}',
        query={'eo:cloud_cover': {'lt': max_cloud_cover}},
        limit=limit
    )
    items = list(search.item_collection())
    items = [item for item in items if item.properties.get('eo:cloud_cover', 0) < max_cloud_cover]
    items.sort(key=lambda item: item.datetime, reverse=True)
    return items

def read_band_mosaic_unsigned(hrefs, transform, width, height, resampling, offsets=None):
    '''
    Same as read_band_mosaic, except src_nodata is always explicitly 0 rather
    than taken from the dataset's own (possibly unset) nodata tag, and requests
    are made anonymously: earth-search's raw sentinel-s2-l1c JP2 tiles don't
    embed a nodata value (unlike Planetary Computer's L2A COGs) -- leaving it as
    None would let WarpedVRT blend real zero-padding into nearby valid pixels --
    and the bucket is public but needs unsigned S3 requests.
    '''
    os.environ.setdefault('AWS_NO_SIGN_REQUEST', 'YES')
    composite = None
    for index, href in enumerate(hrefs):
        with r.open(href) as dataset:
            with WarpedVRT(dataset, crs=MOSAIC_CRS, transform=transform, width=width, height=height,
                            resampling=resampling, src_nodata=0, nodata=0) as vrt:
                band = vrt.read(1).astype(np.float32)
        if offsets is not None and offsets[index]:
            valid = band!=0
            band[valid] = np.clip(band[valid]+offsets[index], 0, None)
        if composite is None:
            composite = band
        else:
            composite = np.where(composite!=0, composite, band)
    return composite

def download_sentinel_2_l1c_window(items, bbox, output_path, progress_callback=None):
    '''
    Same as download_sentinel_2_window, but for Sentinel-2 L1C (top-of-atmosphere,
    earth-search) instead of L2A: no SCL band (L1C doesn't have one, so the
    result has no cloud mask -- the tool already handles a 6-band Sentinel-2
    file without one). Still corrects the same baseline-04.00+ digital-number
    offset L2A has (get_sentinel_2_item_boa_offset only looks at
    s2:processing_baseline, which both collections expose the same way).

    progress_callback(bands_done, bands_total), if given, is called after each
    item/band combination finishes downloading.
    '''
    transform, width, height, crs = build_mosaic_grid(bbox)
    bands_total = len(SENTINEL_2_BAND_ORDER)*len(items)
    bands_done = 0

    offsets = [get_sentinel_2_item_boa_offset(item) for item in items]

    bands = []
    for name in SENTINEL_2_BAND_ORDER:
        hrefs = [item.assets[name].href for item in items]
        bands.append(read_band_mosaic_unsigned(hrefs, transform, width, height, Resampling.bilinear, offsets=offsets))
        bands_done += len(items)
        if progress_callback:
            progress_callback(bands_done, bands_total)

    data = np.stack(bands).astype(np.float32)

    profile = {
        'driver': 'GTiff', 'height': height, 'width': width, 'count': len(SENTINEL_2_BAND_ORDER),
        'dtype': 'float32', 'crs': crs, 'transform': transform, 'compress': 'lzw',
    }
    with r.open(output_path, 'w', **profile) as dst:
        dst.write(data)
        dst.descriptions = SENTINEL_2_BAND_ORDER

    return output_path
