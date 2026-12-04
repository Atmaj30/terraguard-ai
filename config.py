"""Central configuration for TerraGuard AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
PROCESSED_DIR = DATA_DIR / "processed"
DEMO_DIR = DATA_DIR / "demo"
ASSETS_DIR = BASE_DIR / "assets"
DOCS_DIR = BASE_DIR / "docs"

PROJECT_NAME = "TerraGuard AI"
PROJECT_SUBTITLE = (
    "AI-Based Land Degradation Assessment and Monitoring Using Remote Sensing & GIS"
)
APP_VERSION = "1.0.0"

# Canonical internal band roles used throughout the pipeline
CANONICAL_BANDS = ("blue", "green", "red", "nir", "swir")

SENSOR_PROFILES = {
    "Sentinel-2 L2A": {
        "description": "ESA Copernicus Sentinel-2 Level-2A Surface Reflectance (10m/20m)",
        "band_labels": {
            "blue": "B2 (Blue, 10m)",
            "green": "B3 (Green, 10m)",
            "red": "B4 (Red, 10m)",
            "nir": "B8 (NIR, 10m)",
            "swir": "B11 (SWIR-1, 20m)",
        },
        "default_band_order": ["blue", "green", "red", "nir", "swir"],
        "scale_multiplier": 0.0001,
        "scale_offset": 0.0,
        "dn_threshold": 1.5,
        # SCL classes masked when SCL band is provided:
        # 0=No Data, 1=Saturated/Defective, 3=Cloud Shadow, 8=Cloud Medium, 9=Cloud High, 10=Thin Cirrus
        "scl_mask_values": [0, 1, 3, 8, 9, 10],
    },
    "Landsat 8/9 C2 L2": {
        "description": "USGS/NASA Landsat 8/9 Collection 2 Level-2 Surface Reflectance (30m)",
        "band_labels": {
            "blue": "SR_B2 (Blue, 30m)",
            "green": "SR_B3 (Green, 30m)",
            "red": "SR_B4 (Red, 30m)",
            "nir": "SR_B5 (NIR, 30m)",
            "swir": "SR_B6 (SWIR-1, 30m)",
        },
        "default_band_order": ["blue", "green", "red", "nir", "swir"],
        "scale_multiplier": 0.0000275,
        "scale_offset": -0.2,
        "dn_threshold": 1.5,
        "scl_mask_values": [],
    },
}

# Maharashtra focus regions (approximate WGS84 bounding boxes: [min_lon, min_lat, max_lon, max_lat])
MAHARASHTRA_PRESETS = {
    "Chhatrapati Sambhajinagar (Marathwada)": {
        "district": "Chhatrapati Sambhajinagar (Aurangabad)",
        "region": "Marathwada, Maharashtra, India",
        "bbox": [75.20, 19.75, 75.50, 20.00],
        "agro_zone": "Central Maharashtra Plateau (Semi-Arid)",
        "notes": "Rain-fed cotton, sorghum, and dryland scrub mosaic prone to seasonal moisture stress.",
    },
    "Beed (Marathwada)": {
        "district": "Beed",
        "region": "Marathwada, Maharashtra, India",
        "bbox": [75.65, 18.88, 75.95, 19.12],
        "agro_zone": "Scarcity / Assured Rainfall Transition Zone",
        "notes": "Drought-vulnerable agrarian belt with pronounced kharif-to-summer bare-soil dynamics.",
    },
    "Yavatmal (Vidarbha)": {
        "district": "Yavatmal",
        "region": "Vidarbha, Maharashtra, India",
        "bbox": [78.00, 20.28, 78.30, 20.52],
        "agro_zone": "Central Vidarbha Moderate Rainfall Zone",
        "notes": "Mixed cotton/soybean cropland and undulating dry deciduous forest fringe.",
    },
    "Solapur (Western Maharashtra)": {
        "district": "Solapur",
        "region": "Western Maharashtra, India",
        "bbox": [75.80, 17.55, 76.10, 17.80],
        "agro_zone": "Western Maharashtra Scarcity Zone",
        "notes": "Rain-shadow semi-arid plain with high dry-season bare-soil exposure.",
    },
    "Ahilyanagar (Plateau)": {
        "district": "Ahilyanagar (Ahmednagar)",
        "region": "Western Maharashtra, India",
        "bbox": [74.60, 19.00, 74.90, 19.25],
        "agro_zone": "Scarcity Zone / Deccan Plateau",
        "notes": "Sharp contrast between canal-irrigated patches and rain-fed stony uplands.",
    },
    "Custom / Uploaded AOI": {
        "district": "Custom Area",
        "region": "User-Defined Location",
        "bbox": None,
        "agro_zone": "Determined from uploaded GeoTIFF / AOI",
        "notes": "Automatically uses the CRS and extent of the uploaded raster or AOI boundary.",
    },
}

DEFAULT_CHANGE_THRESHOLDS = {
    "ndvi_decline": -0.08,
    "ndvi_improve": 0.08,
    "bsi_increase": 0.06,
    "ndmi_decline": -0.06,
    "min_pct_baseline": 0.05,
}

CHANGE_CLASSES = {
    0: {"label": "NoData / Masked", "color": "#00000000"},
    1: {"label": "Improving vegetation condition", "color": "#2E7D32"},
    2: {"label": "Relatively stable condition", "color": "#A3B18A"},
    3: {"label": "Declining vegetation condition", "color": "#E09F3E"},
    4: {"label": "Increasing bare-soil exposure", "color": "#C96A2B"},
    5: {"label": "Potentially vulnerable areas", "color": "#B71C1C"},
}

DEFAULT_SCREENING_CONFIG = {
    "weight_veg": 0.40,
    "weight_soil": 0.35,
    "weight_moist": 0.25,
    "norm_scale_veg": 0.30,
    "norm_scale_soil": 0.30,
    "norm_scale_moist": 0.30,
    "low_max": 0.25,
    "moderate_max": 0.55,
}

SCREENING_CLASSES = {
    0: {"label": "NoData / Masked", "color": "#00000000"},
    1: {"label": "Low screening concern", "color": "#3B8C52"},
    2: {"label": "Moderate screening concern", "color": "#D99B26"},
    3: {"label": "High screening concern", "color": "#B83227"},
}

EARTHY_PALETTE = {
    "primary": "#2D5A27",
    "secondary": "#5C7A52",
    "accent": "#A6633C",
    "bg_card": "#F5F3EE",
    "border": "#D8D2C5",
    "text_dark": "#232B24",
    "text_muted": "#5A635B",
}
