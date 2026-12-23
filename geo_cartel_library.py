import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# 1. NATURAL EARTH GEOGRAPHY ENGINE (177 COUNTRIES + AUTO-CACHE + CLEAN FALLBACK)
# ==============================================================================
NATURAL_EARTH_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_110m_admin_0_countries.geojson"
)

# Clean built-in vector coastlines (offline pure-stdlib fallback)
BUILTIN_COUNTRIES = {
    "CAN": {"n": "Canada", "p": [[(-141.0, 69.6), (-124.0, 70.2), (-95.0, 69.5), (-79.0, 63.0), (-79.5, 54.0), (-76.0, 61.5), (-61.0, 57.5), (-55.5, 49.5), (-64.5, 44.0), (-67.5, 44.8), (-75.5, 45.0), (-83.0, 42.0), (-95.0, 49.0), (-123.0, 49.0), (-130.5, 54.5), (-139.0, 60.0), (-141.0, 69.6)]]},
    "USA": {"n": "United States", "p": [[(-124.6, 48.4), (-123.0, 49.0), (-95.0, 49.0), (-83.0, 42.0), (-75.5, 45.0), (-67.5, 44.8), (-70.6, 41.8), (-74.0, 40.5), (-76.0, 36.8), (-81.0, 31.8), (-80.1, 25.3), (-82.2, 26.8), (-84.0, 29.9), (-89.2, 29.1), (-94.0, 29.7), (-97.3, 26.0), (-106.5, 31.8), (-117.1, 32.5), (-120.6, 34.5), (-122.4, 37.8), (-124.5, 43.0), (-124.6, 48.4)], [(-168.0, 65.6), (-162.5, 70.3), (-156.5, 71.3), (-141.0, 69.6), (-141.0, 60.0), (-151.0, 59.5), (-163.5, 54.8), (-166.0, 60.2), (-168.0, 65.6)]]},
    "MEX": {"n": "Mexico", "p": [[(-117.1, 32.5), (-106.5, 31.8), (-97.3, 26.0), (-97.7, 24.0), (-96.1, 19.2), (-90.6, 19.8), (-86.8, 21.1), (-88.3, 18.4), (-92.2, 14.5), (-96.5, 15.7), (-105.5, 20.3), (-109.0, 26.5), (-114.5, 31.6), (-111.0, 23.5), (-115.2, 28.5), (-117.1, 32.5)]]},
    "PAN": {"n": "Panama", "p": [[(-82.8, 9.6), (-80.0, 9.4), (-77.4, 8.5), (-77.9, 7.6), (-80.5, 7.5), (-82.9, 8.3), (-82.8, 9.6)]]},
    "CEN": {"n": "Central America", "p": [[(-92.2, 14.5), (-88.3, 18.4), (-88.2, 16.2), (-83.2, 14.8), (-83.5, 10.5), (-82.8, 9.6), (-82.9, 8.3), (-85.8, 10.5), (-88.5, 13.2), (-92.2, 14.5)]]},
    "CUB": {"n": "Cuba", "p": [[(-84.9, 21.9), (-81.0, 23.1), (-74.1, 20.2), (-77.8, 19.9), (-82.0, 22.5), (-84.9, 21.9)]]},
    "HTI": {"n": "Hispaniola", "p": [[(-74.4, 18.5), (-72.8, 19.9), (-68.3, 18.6), (-71.6, 17.6), (-74.4, 18.5)]]},
    "COL": {"n": "Colombia", "p": [[(-77.4, 8.5), (-75.5, 10.4), (-71.5, 12.3), (-70.0, 7.0), (-67.0, 2.0), (-70.0, -4.0), (-75.0, 0.0), (-78.8, 2.0), (-77.2, 4.0), (-77.9, 7.6), (-77.4, 8.5)]]},
    "BRA": {"n": "Brazil", "p": [[(-70.0, -4.0), (-60.0, 4.0), (-51.5, 4.0), (-48.5, -0.5), (-38.0, -3.9), (-34.8, -7.8), (-39.0, -16.5), (-42.0, -23.0), (-53.2, -33.8), (-57.5, -26.0), (-60.0, -16.0), (-68.0, -10.0), (-70.0, -4.0)]]},
    "ARG": {"n": "South Cone", "p": [[(-78.8, 2.0), (-70.0, -4.0), (-57.5, -26.0), (-53.2, -33.8), (-62.5, -40.5), (-67.5, -50.0), (-66.0, -54.8), (-73.0, -54.0), (-74.8, -46.5), (-71.5, -32.0), (-70.3, -18.5), (-81.3, -4.8), (-78.8, 2.0)]]},
    "VEN": {"n": "Venezuela", "p": [[(-71.5, 12.3), (-61.8, 10.6), (-54.0, 5.7), (-51.5, 4.0), (-60.0, 4.0), (-70.0, 7.0), (-71.5, 12.3)]]},
    "GRL": {"n": "Greenland", "p": [[(-52.0, 60.0), (-40.0, 63.0), (-22.0, 70.5), (-16.0, 81.0), (-48.0, 82.8), (-72.0, 77.5), (-56.0, 72.5), (-52.0, 60.0)]]},
    "GBR": {"n": "United Kingdom", "p": [[(-5.6, 50.1), (-4.8, 55.2), (-4.8, 58.6), (-1.2, 54.8), (1.7, 52.6), (1.3, 51.3), (-5.6, 50.1)]]},
    "ESP": {"n": "Spain", "p": [[(-9.2, 43.3), (-1.8, 43.4), (3.2, 42.3), (-1.0, 37.6), (-5.4, 36.0), (-7.0, 37.0), (-7.2, 41.8), (-9.2, 43.3)]]},
    "PRT": {"n": "Portugal", "p": [[(-9.4, 38.7), (-8.9, 41.8), (-7.2, 41.8), (-7.0, 37.0), (-9.0, 37.0), (-9.4, 38.7)]]},
    "FRA": {"n": "France", "p": [[(-4.6, 48.3), (2.2, 51.0), (8.0, 49.0), (7.5, 45.0), (5.4, 43.2), (3.2, 42.3), (-1.8, 43.4), (-1.2, 45.8), (-4.6, 48.3)]]},
    "DEU": {"n": "Germany", "p": [[(6.0, 51.0), (8.2, 54.2), (14.2, 53.8), (14.8, 51.0), (12.0, 47.6), (7.5, 47.6), (6.0, 51.0)]]},
    "ITA": {"n": "Italy", "p": [[(7.5, 45.0), (13.8, 45.6), (12.5, 44.2), (18.4, 40.1), (15.6, 38.0), (12.2, 42.0), (8.8, 44.4), (7.5, 45.0)]]},
    "GRC": {"n": "Greece", "p": [[(19.4, 41.2), (26.2, 40.5), (23.8, 38.0), (22.5, 36.4), (20.8, 38.5), (19.4, 41.2)]]},
    "TUR": {"n": "Turkey", "p": [[(26.2, 40.5), (35.0, 42.0), (43.5, 41.0), (44.0, 37.2), (36.0, 36.8), (30.5, 36.5), (27.2, 37.0), (26.2, 40.5)]]},
    "EUR": {"n": "Eastern Europe", "p": [[(14.2, 53.8), (10.5, 59.8), (28.0, 71.1), (60.5, 69.5), (52.0, 51.5), (40.0, 43.4), (30.5, 46.4), (26.2, 40.5), (19.4, 41.2), (13.8, 45.6), (14.8, 51.0), (14.2, 53.8)]]},
    "MAR": {"n": "Morocco", "p": [[(-5.8, 35.8), (-2.0, 35.2), (-2.0, 31.0), (-9.6, 28.0), (-13.0, 27.5), (-9.6, 30.5), (-5.8, 35.8)]]},
    "DZA": {"n": "Algeria", "p": [[(-2.0, 35.2), (8.5, 36.8), (9.5, 30.0), (5.0, 20.0), (-5.0, 25.0), (-2.0, 31.0), (-2.0, 35.2)]]},
    "TUN": {"n": "Tunisia", "p": [[(8.5, 36.8), (11.0, 37.0), (11.2, 33.2), (8.5, 33.0), (8.5, 36.8)]]},
    "LBY": {"n": "Libya", "p": [[(11.2, 33.2), (25.0, 31.6), (25.0, 20.0), (15.0, 22.0), (9.5, 30.0), (11.2, 33.2)]]},
    "EGY": {"n": "Egypt", "p": [[(25.0, 31.6), (34.3, 31.5), (35.8, 22.0), (25.0, 22.0), (25.0, 31.6)]]},
    "AFR": {"n": "Africa", "p": [[(-13.0, 27.5), (25.0, 22.0), (35.8, 22.0), (43.4, 12.6), (51.3, 11.9), (40.5, -7.0), (35.4, -24.0), (27.8, -33.0), (18.4, -34.4), (12.0, -17.0), (9.2, 4.0), (-7.5, 4.4), (-17.5, 14.7), (-13.0, 27.5)]]},
    "SAU": {"n": "Arabian Peninsula", "p": [[(34.8, 29.5), (48.0, 29.0), (56.2, 27.0), (59.8, 22.5), (54.0, 17.0), (43.4, 12.7), (39.0, 21.5), (34.8, 29.5)]]},
    "ASI": {"n": "Asia", "p": [[(43.5, 41.0), (60.5, 69.5), (104.0, 77.5), (179.0, 66.5), (156.5, 51.0), (135.5, 44.0), (129.1, 35.1), (121.8, 31.2), (114.2, 22.3), (103.8, 1.3), (94.2, 16.0), (85.0, 19.5), (77.5, 8.1), (68.5, 23.5), (57.0, 25.8), (48.0, 29.0), (43.5, 41.0)]]},
    "JPN": {"n": "Japan", "p": [[(130.9, 34.0), (137.0, 36.8), (141.5, 45.4), (145.5, 43.3), (140.8, 36.0), (135.5, 33.5), (130.9, 34.0)]]},
    "IDN": {"n": "SE Asia Islands", "p": [[(95.3, 5.5), (105.8, -5.8), (114.5, -7.8), (108.0, -7.8), (96.0, 4.0), (95.3, 5.5)], [(109.2, 1.5), (117.2, 7.0), (116.0, -3.8), (109.2, 1.5)]]},
    "AUS": {"n": "Australia", "p": [[(114.0, -21.8), (130.8, -12.4), (142.5, -10.8), (153.5, -27.0), (145.0, -38.5), (128.5, -31.8), (115.2, -34.2), (114.0, -21.8)]]},
    "NZL": {"n": "New Zealand", "p": [[(173.0, -34.5), (178.5, -37.7), (174.0, -41.2), (168.0, -46.6), (170.5, -42.5), (173.0, -34.5)]]},
}

_WORLD_COUNTRIES: Optional[Dict[str, dict]] = None


def _extract_polygons_from_geojson(gj: dict) -> Dict[str, dict]:
    out = {}
    for feat in gj.get("features", []):
        props = feat.get("properties", {})
        iso = props.get("ISO_A3_EH") or props.get("ADM0_A3") or props.get("ISO_A3") or ""
        if not iso or iso == "-99":
            name = props.get("ADMIN") or props.get("NAME") or "UNK"
            iso = {
                "France": "FRA", "Norway": "NOR", "Kosovo": "XKX", "Somaliland": "SOL",
            }.get(name, name[:3].upper())
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        raw_polys = (
            [geom.get("coordinates", [])]
            if gtype == "Polygon"
            else (geom.get("coordinates", []) if gtype == "MultiPolygon" else [])
        )
        polys = []
        for poly in raw_polys:
            if poly and len(poly[0]) >= 4:
                ring = [(round(float(x), 2), round(float(y), 2)) for x, y in poly[0]]
                polys.append(ring)
        if polys:
            out[iso] = {"n": props.get("NAME") or props.get("ADMIN") or iso, "p": polys}
    return out


def get_world_countries(geo_dir: str = "./assets/geo", auto_download: bool = True) -> Dict[str, dict]:
    """Loads 177 Natural Earth countries from disk cache, auto-download, or built-in fallback."""
    global _WORLD_COUNTRIES
    if _WORLD_COUNTRIES is not None:
        return _WORLD_COUNTRIES

    os.makedirs(geo_dir, exist_ok=True)
    cache_path = os.path.join(geo_dir, "ne_110m_admin_0_countries.geojson")

    # 1. Local cached GeoJSON
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10000:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                loaded = _extract_polygons_from_geojson(json.load(f))
            if len(loaded) > 100:
                _WORLD_COUNTRIES = loaded
                return _WORLD_COUNTRIES
        except Exception:
            pass

    # 2. Auto-download Natural Earth GeoJSON
    if auto_download:
        try:
            req = urllib.request.Request(NATURAL_EARTH_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = resp.read()
            if len(data) > 50000:
                with open(cache_path, "wb") as f:
                    f.write(data)
                loaded = _extract_polygons_from_geojson(json.loads(data.decode("utf-8")))
                if len(loaded) > 100:
                    print(f"[GeoEngine] Downloaded Natural Earth 110m ({len(loaded)} countries) -> {cache_path}")
                    _WORLD_COUNTRIES = loaded
                    return _WORLD_COUNTRIES
        except Exception:
            pass

    # 3. Optional local shapefile via pyogrio/geopandas (offline sandboxes)
    try:
        import geopandas as gpd
        import pyogrio
        shp = os.path.join(
            os.path.dirname(pyogrio.__file__), "tests", "fixtures",
            "naturalearth_lowres", "naturalearth_lowres.shp",
        )
        if os.path.exists(shp):
            gdf = gpd.read_file(shp)
            special_iso = {"France": "FRA", "Norway": "NOR", "Somaliland": "SOL", "Kosovo": "XKX", "N. Cyprus": "NCY"}
            loaded = {}
            for _, row in gdf.iterrows():
                name = str(row["name"])
                iso = special_iso.get(name, str(row["iso_a3"]))
                geom = row.geometry.simplify(0.06, preserve_topology=True)
                geoms = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
                polys = [
                    [(round(float(x), 2), round(float(y), 2)) for x, y in g.exterior.coords]
                    for g in geoms if len(g.exterior.coords) >= 4
                ]
                if polys:
                    loaded[iso] = {"n": name, "p": polys}
            if len(loaded) > 100:
                _WORLD_COUNTRIES = loaded
                return _WORLD_COUNTRIES
    except Exception:
        pass

    # 4. Built-in clean fallback
    _WORLD_COUNTRIES = BUILTIN_COUNTRIES
    return _WORLD_COUNTRIES


# ==============================================================================
# 2. GOOGLE FONTS STUDIO ENGINE (24 VERIFIED FONTS + AUTO-WRAP + MASK REVEALS)
# ==============================================================================
GOOGLE_FONTS = {
    "PlayfairDisplay": ("PlayfairDisplay[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf", "playfairdisplay"),
    "PlayfairDisplay-Italic": ("PlayfairDisplay-Italic[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf", "playfairdisplay"),
    "InstrumentSerif": ("InstrumentSerif-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/instrumentserif/InstrumentSerif-Regular.ttf", "instrumentserif"),
    "InstrumentSerif-Italic": ("InstrumentSerif-Italic.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/instrumentserif/InstrumentSerif-Italic.ttf", "instrumentserif"),
    "Newsreader": ("Newsreader[opsz,wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/newsreader/Newsreader%5Bopsz%2Cwght%5D.ttf", "newsreader"),
    "Lora": ("Lora[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf", "lora"),
    "Fraunces": ("Fraunces[SOFT,WONK,opsz,wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/fraunces/Fraunces%5BSOFT%2CWONK%2Copsz%2Cwght%5D.ttf", "fraunces"),
    "BebasNeue": ("BebasNeue-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/bebasneue/BebasNeue-Regular.ttf", "bebasneue"),
    "Anton": ("Anton-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf", "anton"),
    "Oswald": ("Oswald[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/oswald/Oswald%5Bwght%5D.ttf", "oswald"),
    "BarlowCondensed-Bold": ("BarlowCondensed-Bold.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-Bold.ttf", "barlowcondensed"),
    "BarlowCondensed-SemiBold": ("BarlowCondensed-SemiBold.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf", "barlowcondensed"),
    "BigShouldersDisplay": ("BigShouldersDisplay[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/bigshouldersdisplay/BigShouldersDisplay%5Bwght%5D.ttf", "bigshouldersdisplay"),
    "SpaceGrotesk": ("SpaceGrotesk[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/spacegrotesk/SpaceGrotesk%5Bwght%5D.ttf", "spacegrotesk"),
    "PlusJakartaSans": ("PlusJakartaSans[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/plusjakartasans/PlusJakartaSans%5Bwght%5D.ttf", "plusjakartasans"),
    "DMSans": ("DMSans[opsz,wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/DMSans%5Bopsz%2Cwght%5D.ttf", "dmsans"),
    "BricolageGrotesque": ("BricolageGrotesque[opsz,wdth,wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/bricolagegrotesque/BricolageGrotesque%5Bopsz%2Cwdth%2Cwght%5D.ttf", "bricolagegrotesque"),
    "Syne": ("Syne[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/syne/Syne%5Bwght%5D.ttf", "syne"),
    "Inter": ("Inter[opsz,wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf", "inter"),
    "JetBrainsMono": ("JetBrainsMono[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf", "jetbrainsmono"),
    "IBMPlexMono": ("IBMPlexMono-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexmono/IBMPlexMono-Regular.ttf", "ibmplexmono"),
    "SpecialElite": ("SpecialElite-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/apache/specialelite/SpecialElite-Regular.ttf", "specialelite"),
    "Caveat": ("Caveat[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf", "caveat"),
    "FiraCode": ("FiraCode[wght].ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/firacode/FiraCode%5Bwght%5D.ttf", "firacode"),
}


class FontEngine:
    """Manages Google Fonts downloading, variable axes, word wrapping, and text reveals."""

    def __init__(self, font_dir: str = "./assets/fonts", auto_download: bool = True):
        self.font_dir = font_dir
        os.makedirs(self.font_dir, exist_ok=True)
        self._cache: Dict[Tuple[str, int, Optional[int]], ImageFont.FreeTypeFont] = {}
        self._paths: Dict[str, str] = {}
        self._fallbacks = self._discover_fallbacks()
        if auto_download:
            self.download_all()

    def _discover_fallbacks(self) -> Dict[str, str]:
        candidates = {
            "sans_bold": [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "C:/Windows/Fonts/arialbd.ttf",
            ],
            "sans": [
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "C:/Windows/Fonts/arial.ttf",
            ],
            "mono": [
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "C:/Windows/Fonts/consola.ttf",
            ],
            "mono_bold": [
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            ],
            "serif": [
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "C:/Windows/Fonts/timesbd.ttf",
            ],
            "serif_italic": [
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
            ],
            "condensed": [
                "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ],
            "hand": [
                "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
            ],
        }
        resolved = {}
        for k, paths in candidates.items():
            for p in paths:
                if os.path.exists(p):
                    resolved[k] = p
                    break
        return resolved

    def _fetch_bytes(self, url: str, timeout: float = 6.0) -> Optional[bytes]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        return data if len(data) > 1024 else None

    def _github_dir_fallback(self, slug: str, preferred_file: str, timeout: float = 6.0) -> Optional[bytes]:
        for license_dir in ("ofl", "apache"):
            try:
                api_url = f"https://api.github.com/repos/google/fonts/contents/{license_dir}/{slug}"
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    items = json.loads(resp.read().decode("utf-8"))
                ttfs = [it for it in items if it.get("name", "").lower().endswith(".ttf")]
                if ttfs:
                    chosen = next((t for t in ttfs if t["name"] == preferred_file), None)
                    if chosen is None:
                        non_italic = [t for t in ttfs if "italic" not in t["name"].lower()]
                        chosen = non_italic[0] if non_italic else ttfs[0]
                    return self._fetch_bytes(chosen["download_url"], timeout=timeout)
            except Exception:
                continue
        return None

    def download_all(self, timeout: float = 6.0) -> Dict[str, bool]:
        status = {}
        print(f"[FontEngine] Checking/downloading {len(GOOGLE_FONTS)} Google Fonts -> {self.font_dir}")
        for name, (fname, url, slug) in GOOGLE_FONTS.items():
            fpath = os.path.join(self.font_dir, fname)
            if os.path.exists(fpath) and os.path.getsize(fpath) > 1024:
                self._paths[name] = fpath
                status[name] = True
                continue
            data = None
            try:
                data = self._fetch_bytes(url, timeout=timeout)
            except Exception:
                try:
                    data = self._github_dir_fallback(slug, fname, timeout=timeout)
                except Exception:
                    data = None
            if data:
                with open(fpath, "wb") as f:
                    f.write(data)
                self._paths[name] = fpath
                status[name] = True
                print(f"  + Downloaded {name}")
            else:
                status[name] = False
        offline_cnt = sum(1 for v in status.values() if not v)
        if offline_cnt:
            print(f"  ! Offline fallback active for {offline_cnt} fonts")
        return status

    def _resolve_path(self, name: str) -> Optional[str]:
        if name in self._paths and os.path.exists(self._paths[name]):
            return self._paths[name]
        if name in GOOGLE_FONTS:
            p = os.path.join(self.font_dir, GOOGLE_FONTS[name][0])
            if os.path.exists(p):
                self._paths[name] = p
                return p
        if name in ("JetBrainsMono", "IBMPlexMono", "SpecialElite", "FiraCode"):
            return self._fallbacks.get("mono_bold" if name == "JetBrainsMono" else "mono")
        if name in ("PlayfairDisplay-Italic", "InstrumentSerif-Italic"):
            return self._fallbacks.get("serif_italic")
        if name in ("PlayfairDisplay", "InstrumentSerif", "Newsreader", "Lora", "Fraunces"):
            return self._fallbacks.get("serif")
        if name in ("Caveat",):
            return self._fallbacks.get("hand")
        if name in ("BarlowCondensed-Bold", "BarlowCondensed-SemiBold", "Oswald", "BebasNeue", "Anton", "BigShouldersDisplay"):
            return self._fallbacks.get("condensed")
        if name in ("Inter", "DMSans", "PlusJakartaSans"):
            return self._fallbacks.get("sans")
        return self._fallbacks.get("sans_bold")

    def get(self, name: str, size: int, weight: Optional[int] = None) -> ImageFont.FreeTypeFont:
        sz = max(8, int(size))
        key = (name, sz, weight)
        if key in self._cache:
            return self._cache[key]
        path = self._resolve_path(name)
        if path is None:
            fnt = ImageFont.load_default()
        else:
            fnt = ImageFont.truetype(path, sz)
            if weight is not None and hasattr(fnt, "set_variation_by_axes"):
                try:
                    axes = fnt.get_variation_axes()
                    if axes:
                        vals = []
                        for ax in axes:
                            tag = ax.get("name", b"").decode("utf-8", "ignore").lower()
                            if "weight" in tag or "wght" in tag:
                                vals.append(max(ax["minimum"], min(ax["maximum"], weight)))
                            elif "optical" in tag or "opsz" in tag:
                                vals.append(max(ax["minimum"], min(ax["maximum"], float(sz))))
                            else:
                                vals.append(ax["default"])
                        fnt.set_variation_by_axes(vals)
                except Exception:
                    pass
        self._cache[key] = fnt
        return fnt

    def measure(self, text: str, font_name: str, size: int, weight: Optional[int] = None, tracking: float = 0.0) -> Tuple[int, int]:
        if not text:
            return 0, 0
        fnt = self.get(font_name, size, weight)
        if abs(tracking) < 0.05:
            bb = fnt.getbbox(text)
            return max(0, bb[2] - bb[0]), max(0, bb[3] - bb[1])
        w = 0.0
        top_min, bot_max = 10**6, -10**6
        for i, ch in enumerate(text):
            w += fnt.getlength(ch) + (tracking if i < len(text) - 1 else 0.0)
            bb = fnt.getbbox(ch)
            top_min = min(top_min, bb[1])
            bot_max = max(bot_max, bb[3])
        return int(math.ceil(w)), max(1, int(bot_max - top_min))

    def fit_size(self, text: str, font_name: str, start_size: int, max_width: int, min_size: int = 10, weight: Optional[int] = None, tracking: float = 0.0) -> int:
        sz = start_size
        while sz > min_size:
            tw, _ = self.measure(text, font_name, sz, weight, tracking)
            if tw <= max_width:
                return sz
            sz -= 1
        return min_size

    def draw_text(
        self,
        draw: ImageDraw.ImageDraw,
        xy: Tuple[float, float],
        text: str,
        font_name: str,
        size: int,
        color_rgba: Tuple[int, int, int, int],
        weight: Optional[int] = None,
        tracking: float = 0.0,
        align: str = "left",
        anchor_y: str = "top",
        shadow_rgba: Optional[Tuple[int, int, int, int]] = None,
        shadow_offset: Tuple[int, int] = (1, 2),
    ) -> Tuple[int, int]:
        if not text:
            return 0, 0
        fnt = self.get(font_name, size, weight)
        bb = fnt.getbbox(text)
        tw, th = self.measure(text, font_name, size, weight, tracking)
        x, y = float(xy[0]), float(xy[1])
        if align == "center":
            x -= tw * 0.5
        elif align == "right":
            x -= tw
        if anchor_y == "top":
            y -= bb[1]
        elif anchor_y == "middle":
            y -= (bb[1] + bb[3]) * 0.5
        elif anchor_y == "bottom":
            y -= bb[3]

        def _render_at(dx: float, dy: float, col: Tuple[int, int, int, int]):
            if abs(tracking) < 0.05:
                draw.text((dx, dy), text, font=fnt, fill=col)
            else:
                cx = dx
                for ch in text:
                    draw.text((cx, dy), ch, font=fnt, fill=col)
                    cx += fnt.getlength(ch) + tracking

        if shadow_rgba is not None:
            _render_at(x + shadow_offset[0], y + shadow_offset[1], shadow_rgba)
        _render_at(x, y, color_rgba)
        return tw, th

    def wrap_lines(self, text: str, font_name: str, size: int, max_width: int, weight: Optional[int] = None, tracking: float = 0.0, max_lines: Optional[int] = None) -> List[str]:
        words = text.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            cw, _ = self.measure(cand, font_name, size, weight, tracking)
            if cw <= max_width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        if max_lines is not None and len(lines) > max_lines:
            lines = lines[:max_lines]
            last = lines[-1]
            while len(last) > 3 and self.measure(last + "...", font_name, size, weight, tracking)[0] > max_width:
                last = last[:-1].rstrip()
            lines[-1] = last + "..."
        return lines

    def draw_wrapped(
        self,
        draw: ImageDraw.ImageDraw,
        xy: Tuple[float, float],
        text: str,
        font_name: str,
        size: int,
        max_width: int,
        color_rgba: Tuple[int, int, int, int],
        weight: Optional[int] = None,
        tracking: float = 0.0,
        line_height: float = 1.38,
        align: str = "left",
        max_lines: Optional[int] = None,
    ) -> Tuple[int, int]:
        lines = self.wrap_lines(text, font_name, size, max_width, weight, tracking, max_lines)
        step_y = int(round(size * line_height))
        x, y = float(xy[0]), float(xy[1])
        max_w = 0
        for idx, ln in enumerate(lines):
            tw, _ = self.draw_text(
                draw, (x, y + idx * step_y), ln, font_name, size,
                color_rgba, weight=weight, tracking=tracking, align=align, anchor_y="top",
            )
            max_w = max(max_w, tw)
        return max_w, len(lines) * step_y

    def draw_masked_reveal(
        self,
        target_img: Image.Image,
        xy: Tuple[int, int],
        text: str,
        font_name: str,
        size: int,
        color_rgba: Tuple[int, int, int, int],
        progress: float,
        weight: Optional[int] = None,
        tracking: float = 0.0,
        shadow_rgba: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int]:
        """Editorial masked baseline slide-up text reveal."""
        p = ease_out_expo(clamp01(progress))
        if p <= 0.01 or not text:
            return 0, 0
        tw, th = self.measure(text, font_name, size, weight, tracking)
        pad_x, pad_y = 8, 8
        box_w, box_h = max(4, tw + pad_x * 2), max(4, th + pad_y * 2)
        strip = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(strip)
        slide_y = int((1.0 - p) * (th + 14))
        col_a = (color_rgba[0], color_rgba[1], color_rgba[2], int(color_rgba[3] * min(1.0, p * 1.4)))
        self.draw_text(
            sd, (pad_x, pad_y + slide_y), text, font_name, size,
            col_a, weight=weight, tracking=tracking, anchor_y="top", shadow_rgba=shadow_rgba,
        )
        target_img.alpha_composite(strip, (int(xy[0] - pad_x), int(xy[1] - pad_y)))
        return tw, th


# ==============================================================================
# 3. EDITORIAL DOCUMENTARY THEMES & EASING UTILITIES
# ==============================================================================
def hex_to_bgr(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def bgr_to_rgba(bgr: Tuple[int, int, int], alpha: int = 255) -> Tuple[int, int, int, int]:
    return (bgr[2], bgr[1], bgr[0], alpha)


def mix_bgr(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


@dataclass
class Theme:
    name: str
    is_light: bool
    bg: Tuple[int, int, int]
    bg_elevated: Tuple[int, int, int]
    grid: Tuple[int, int, int]
    border: Tuple[int, int, int]
    primary: Tuple[int, int, int]
    secondary: Tuple[int, int, int]
    tertiary: Tuple[int, int, int]
    emerald: Tuple[int, int, int]
    text: Tuple[int, int, int]
    muted: Tuple[int, int, int]
    ocean: Tuple[int, int, int]
    land_fill: Tuple[int, int, int]
    land_edge: Tuple[int, int, int]


THEMES = {
    "VOX_ATLAS": Theme(
        "VOX_ATLAS", True,
        bg=hex_to_bgr("#F4EFE4"), bg_elevated=hex_to_bgr("#FCF9F2"),
        grid=hex_to_bgr("#E0D8C7"), border=hex_to_bgr("#C8BEA8"),
        primary=hex_to_bgr("#C93B2B"), secondary=hex_to_bgr("#1D5673"),
        tertiary=hex_to_bgr("#E2A024"), emerald=hex_to_bgr("#2B7A5B"),
        text=hex_to_bgr("#1B1E24"), muted=hex_to_bgr("#6A655C"),
        ocean=hex_to_bgr("#355C74"), land_fill=hex_to_bgr("#EBE3D1"),
        land_edge=hex_to_bgr("#4C5157"),
    ),
    "HARRIS_CARTOGRAPHY": Theme(
        "HARRIS_CARTOGRAPHY", False,
        bg=hex_to_bgr("#131B24"), bg_elevated=hex_to_bgr("#1B2531"),
        grid=hex_to_bgr("#253344"), border=hex_to_bgr("#36495E"),
        primary=hex_to_bgr("#E3A33B"), secondary=hex_to_bgr("#D94B38"),
        tertiary=hex_to_bgr("#4AA3A1"), emerald=hex_to_bgr("#52B27A"),
        text=hex_to_bgr("#F4EFE6"), muted=hex_to_bgr("#98A6B5"),
        ocean=hex_to_bgr("#193044"), land_fill=hex_to_bgr("#D5C9B1"),
        land_edge=hex_to_bgr("#2B353F"),
    ),
    "NYT_INVESTIGATION": Theme(
        "NYT_INVESTIGATION", False,
        bg=hex_to_bgr("#171A21"), bg_elevated=hex_to_bgr("#21252F"),
        grid=hex_to_bgr("#2A2F3B"), border=hex_to_bgr("#3D4556"),
        primary=hex_to_bgr("#E3483A"), secondary=hex_to_bgr("#E2A93B"),
        tertiary=hex_to_bgr("#5B92BA"), emerald=hex_to_bgr("#3FA37C"),
        text=hex_to_bgr("#F5F2EB"), muted=hex_to_bgr("#9BA3B0"),
        ocean=hex_to_bgr("#1E2C3B"), land_fill=hex_to_bgr("#363F4D"),
        land_edge=hex_to_bgr("#8A9BAE"),
    ),
    "ECONOMIST_DATA": Theme(
        "ECONOMIST_DATA", True,
        bg=hex_to_bgr("#FAF4EB"), bg_elevated=hex_to_bgr("#FFFFFF"),
        grid=hex_to_bgr("#E7DFD3"), border=hex_to_bgr("#CFC4B4"),
        primary=hex_to_bgr("#A31C31"), secondary=hex_to_bgr("#1B4965"),
        tertiary=hex_to_bgr("#D9822B"), emerald=hex_to_bgr("#247358"),
        text=hex_to_bgr("#1A1715"), muted=hex_to_bgr("#706860"),
        ocean=hex_to_bgr("#B9CEDB"), land_fill=hex_to_bgr("#EFE7D9"),
        land_edge=hex_to_bgr("#5A554D"),
    ),
}


def clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)


def ease_out_expo(t: float) -> float:
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def spring_damped(t: float, damping: float = 7.2, freq: float = 13.5) -> float:
    t = clamp01(t)
    return 1.0 if t >= 0.999 else 1.0 - math.exp(-damping * t) * math.cos(freq * t)


def stagger(t: float, start: float, duration: float) -> float:
    return (1.0 if t >= start else 0.0) if duration <= 0 else clamp01((t - start) / duration)


def catmull_rom_spline(points: List[Tuple[float, float]], samples_per_seg: int = 18) -> np.ndarray:
    if len(points) < 2:
        return np.array(points, dtype=np.float32)
    pts = [points[0]] + list(points) + [points[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = [np.array(p, dtype=np.float32) for p in (pts[i - 1], pts[i], pts[i + 1], pts[i + 2])]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(
                0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
            )
    out.append(np.array(points[-1], dtype=np.float32))
    return np.array(out, dtype=np.float32)


# ==============================================================================
# 4. COMPOSITOR, ARCHIVAL PAPER FINISH & CARDS (ZERO SMUDGE)
# ==============================================================================
_MASK_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}
_FINISH_CACHE: Dict[Tuple[int, int, bool], Tuple[np.ndarray, List[np.ndarray]]] = {}


def get_rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    key = (w, h, radius)
    if key not in _MASK_CACHE:
        r = max(1, min(radius, min(w, h) // 2))
        img = Image.new("L", (w * 2, h * 2), 0)
        ImageDraw.Draw(img).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], radius=r * 2, fill=255)
        _MASK_CACHE[key] = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    return _MASK_CACHE[key]


def apply_editorial_finish(frame: np.ndarray, is_light: bool, time_s: float = 0.0) -> np.ndarray:
    """Clean optical vignette + fine archival film grain."""
    h, w = frame.shape[:2]
    key = (w, h, is_light)
    if key not in _FINISH_CACHE:
        yy, xx = np.mgrid[0:h, 0:w]
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        strength = 0.08 if is_light else 0.16
        vig = np.clip(1.0 - strength * ((nx * nx + ny * ny) ** 1.3), 0.78, 1.0)
        vig_u8 = np.clip(vig * 255.0, 0, 255).astype(np.uint8)
        vig_u8_3 = np.dstack([vig_u8, vig_u8, vig_u8])
        grains = []
        for s in range(6):
            rng = np.random.default_rng(900 + s)
            tile = rng.integers(0, 4, (120, 160, 1), dtype=np.uint8)
            grains.append(np.tile(tile, (h // 120 + 1, w // 160 + 1, 3))[:h, :w, :])
        _FINISH_CACHE[key] = (vig_u8_3, grains)
    vig_u8_3, grains = _FINISH_CACHE[key]
    out = cv2.multiply(frame, vig_u8_3, scale=1.0 / 255.0)
    return cv2.add(out, grains[int(time_s * 12) % len(grains)])


class RenderContext:
    """Bulletproof 1080p/4K compositor supporting BGR video & BGRA transparent alpha exports."""

    def __init__(self, width: int, height: int, theme: Theme, fonts: FontEngine, alpha_mode: bool = False):
        self.w, self.h = width, height
        self.theme = theme
        self.fonts = fonts
        self.alpha_mode = alpha_mode
        self.frame = np.zeros((height, width, 3), dtype=np.uint8)
        self.alpha_mask = np.zeros((height, width), dtype=np.uint8) if alpha_mode else None
        self.txt_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.txt_img)

    def clear(self, bg_bgr: Optional[Tuple[int, int, int]] = None):
        """Wipes frame + PIL RGBA overlay + alpha mask to guarantee zero cross-frame smudge."""
        if self.alpha_mode:
            self.frame[:] = 0
            if self.alpha_mask is not None:
                self.alpha_mask[:] = 0
        else:
            self.frame[:] = bg_bgr if bg_bgr is not None else self.theme.bg
        self.txt_img.paste((0, 0, 0, 0), (0, 0, self.w, self.h))

    def draw_soft_shadow(self, x: int, y: int, w: int, h: int, spread: int = 14, offset_y: int = 6, opacity: float = 0.22):
        if self.alpha_mode:
            return
        sx1, sy1 = max(0, int(x - spread)), max(0, int(y - spread + offset_y))
        sx2, sy2 = min(self.w, int(x + w + spread)), min(self.h, int(y + h + spread + offset_y))
        sw, sh = sx2 - sx1, sy2 - sy1
        if sw <= 8 or sh <= 8:
            return
        qw, qh = max(4, sw // 4), max(4, sh // 4)
        mask = np.zeros((qh, qw), dtype=np.float32)
        ix1, iy1 = max(1, (x - sx1) // 4), max(1, (y + offset_y - sy1) // 4)
        ix2, iy2 = min(qw - 1, ix1 + max(2, w // 4)), min(qh - 1, iy1 + max(2, h // 4))
        mask[iy1:iy2, ix1:ix2] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, spread / 4.0))
        shadow_full = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_LINEAR)[:, :, None] * opacity
        roi = self.frame[sy1:sy2, sx1:sx2].astype(np.float32)
        self.frame[sy1:sy2, sx1:sx2] = np.clip(roi * (1.0 - shadow_full), 0, 255).astype(np.uint8)

    def composite(self, cinema_fx: bool = True, time_s: float = 0.0) -> np.ndarray:
        out = self.frame.copy()
        bbox = self.txt_img.getbbox()
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            crop = np.asarray(self.txt_img.crop(bbox))
            a = crop[:, :, 3:4].astype(np.uint16)
            roi = out[y1:y2, x1:x2].astype(np.uint16)
            bgr = crop[:, :, [2, 1, 0]].astype(np.uint16)
            out[y1:y2, x1:x2] = ((roi * (255 - a) + bgr * a + 127) // 255).astype(np.uint8)
        return apply_editorial_finish(out, self.theme.is_light, time_s) if cinema_fx else out

    def composite_bgra(self) -> np.ndarray:
        shape_lum = np.max(self.frame, axis=2)
        shape_alpha = np.where(shape_lum > 4, np.clip(shape_lum.astype(np.int32) * 5, 0, 255), 0).astype(np.uint8)
        alpha = np.maximum(self.alpha_mask, shape_alpha) if self.alpha_mask is not None else shape_alpha
        bgra = np.dstack([self.frame.copy(), alpha])
        bbox = self.txt_img.getbbox()
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            crop = np.asarray(self.txt_img.crop(bbox))
            ta = crop[:, :, 3:4].astype(np.uint16)
            roi_rgb = bgra[y1:y2, x1:x2, :3].astype(np.uint16)
            tbgr = crop[:, :, [2, 1, 0]].astype(np.uint16)
            bgra[y1:y2, x1:x2, :3] = ((roi_rgb * (255 - ta) + tbgr * ta + 127) // 255).astype(np.uint8)
            bgra[y1:y2, x1:x2, 3] = np.maximum(bgra[y1:y2, x1:x2, 3], crop[:, :, 3])
        return bgra


def draw_editorial_card(
    ctx: RenderContext,
    x: int,
    y: int,
    w: int,
    h: int,
    radius: int = 10,
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    alpha: float = 0.96,
    border_bgr: Optional[Tuple[int, int, int]] = None,
    accent_side: Optional[str] = "top",
    accent_bgr: Optional[Tuple[int, int, int]] = None,
    crop_marks: bool = False,
    shadow: bool = True,
):
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(ctx.w, int(x + w)), min(ctx.h, int(y + h))
    pw, ph = x2 - x1, y2 - y1
    if pw <= 8 or ph <= 8:
        return

    fill = fill_bgr if fill_bgr is not None else ctx.theme.bg_elevated
    border = border_bgr if border_bgr is not None else ctx.theme.border
    accent = accent_bgr if accent_bgr is not None else ctx.theme.primary

    if shadow:
        ctx.draw_soft_shadow(x1, y1, pw, ph, spread=14, offset_y=5, opacity=0.14 if ctx.theme.is_light else 0.34)

    roi = ctx.frame[y1:y2, x1:x2]
    card_fill = np.full_like(roi, fill) if alpha >= 0.99 else cv2.addWeighted(roi, 1.0 - alpha, np.full_like(roi, fill), alpha, 0)
    mask = get_rounded_mask(pw, ph, radius)
    m16 = mask[:, :, None].astype(np.uint16)
    ctx.frame[y1:y2, x1:x2] = ((roi.astype(np.uint16) * (255 - m16) + card_fill.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)

    if ctx.alpha_mask is not None:
        panel_a = ((mask.astype(np.uint16) * int(alpha * 255)) // 255).astype(np.uint8)
        ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], panel_a)

    ctx.draw.rounded_rectangle(
        [x1 + 1, y1 + 1, x2 - 2, y2 - 2],
        radius=max(1, radius - 1),
        outline=bgr_to_rgba(border, 195),
        width=1,
    )

    if accent_side == "top":
        cv2.rectangle(ctx.frame, (x1 + radius, y1), (x2 - radius, y1 + 4), accent, -1)
    elif accent_side == "left":
        cv2.rectangle(ctx.frame, (x1, y1 + radius), (x1 + 4, y2 - radius), accent, -1)

    if crop_marks:
        ml = 10
        for pts in [
            [(x1 - 5, y1 + ml), (x1 - 5, y1 - 5), (x1 + ml, y1 - 5)],
            [(x2 + 4 - ml, y1 - 5), (x2 + 4, y1 - 5), (x2 + 4, y1 + ml)],
            [(x1 - 5, y2 + 4 - ml), (x1 - 5, y2 + 4), (x1 + ml, y2 + 4)],
            [(x2 + 4 - ml, y2 + 4), (x2 + 4, y2 + 4), (x2 + 4, y2 + 4 - ml)],
        ]:
            cv2.polylines(ctx.frame, [np.array(pts, dtype=np.int32)], False, ctx.theme.muted, 1, cv2.LINE_AA)


# ==============================================================================
# 5. BACKGROUND ENGINE (ARCHIVAL PAPER TEXTURE + CARTOGRAPHIC GRID)
# ==============================================================================
class EditorialPaperBG:
    """Procedural archival drafting parchment background."""

    def __init__(self, width: int, height: int, theme: Theme):
        base = np.full((height, width, 3), theme.bg, dtype=np.float32)
        yy, xx = np.mgrid[0:height, 0:width]
        r = np.hypot((xx - width * 0.45) / (width * 0.65), (yy - height * 0.42) / (height * 0.65))
        wash = np.clip(1.0 - r, 0.0, 1.0) ** 1.6
        base += wash[:, :, None] * (10.0 if theme.is_light else 14.0)

        rng = np.random.default_rng(101)
        fiber = rng.normal(0.0, 2.1 if theme.is_light else 1.7, (height // 2, width // 2, 1)).astype(np.float32)
        base += cv2.resize(fiber, (width, height), interpolation=cv2.INTER_LINEAR)[:, :, None]
        self.base = np.clip(base, 0, 255).astype(np.uint8)

        step = 96
        for x in range(64, width, step):
            cv2.line(self.base, (x, 0), (x, height), theme.grid, 1)
        for y in range(44, height, step):
            cv2.line(self.base, (0, y), (width, y), theme.grid, 1)
        for x in range(64, width, step):
            for y in range(44, height, step):
                cv2.line(self.base, (x - 3, y), (x + 3, y), theme.border, 1)
                cv2.line(self.base, (x, y - 3), (x, y + 3), theme.border, 1)
        for rad in range(220, 660, 90):
            cv2.ellipse(
                self.base, (int(width * 0.90), int(height * 0.88)),
                (rad, int(rad * 0.72)), -12, 0, 360, theme.grid, 1, cv2.LINE_AA,
            )

    def render(self, ctx: RenderContext, t_s: float):
        ctx.clear()
        ctx.frame[:] = self.base


# ==============================================================================
# 6. MAP & CARTOGRAPHY COMPONENT SUITE (7 DISTINCT MAP COMPONENTS)
# ==============================================================================
class Globe3DNavigator:
    """Component 1: Raycast 3D Textured Earth (Natural Earth + Bathymetry + Arcs)."""

    def __init__(self, cx: int, cy: int, radius: int, theme: Theme):
        self.cx, self.cy, self.radius = cx, cy, radius
        self.theme = theme
        self.aw, self.ah = 1800, 900
        self.atlas = self._build_atlas_texture(theme)
        self._geom_cache: Dict[int, tuple] = {}

    def _build_atlas_texture(self, th: Theme) -> np.ndarray:
        aw, ah = self.aw, self.ah
        countries = get_world_countries()
        yy = np.linspace(-1, 1, ah, dtype=np.float32)[:, None]
        atlas = np.clip(
            np.array(th.ocean, dtype=np.float32)[None, None, :] * (1.0 - 0.12 * (yy ** 2))[:, :, None],
            0, 255,
        ).astype(np.uint8)

        grat_col = mix_bgr(th.ocean, th.land_edge, 0.22)
        for lon in range(-180, 181, 20):
            x = int((lon + 180.0) / 360.0 * (aw - 1))
            cv2.line(atlas, (x, 0), (x, ah - 1), grat_col, 1)
        for lat in range(-60, 61, 20):
            y = int((90.0 - lat) / 180.0 * (ah - 1))
            cv2.line(atlas, (0, y), (aw - 1, y), grat_col, 1)

        land_mask = np.zeros((ah, aw), dtype=np.uint8)
        for info in countries.values():
            for poly in info["p"]:
                pts = np.array([
                    [(lon + 180.0) / 360.0 * (aw - 1), (90.0 - lat) / 180.0 * (ah - 1)]
                    for lon, lat in poly
                ], dtype=np.int32)
                cv2.fillPoly(land_mask, [pts], 255)

        dist_o = cv2.distanceTransform(255 - land_mask, cv2.DIST_L2, 5)
        shelf = np.clip(1.0 - dist_o / 20.0, 0.0, 1.0) ** 1.5
        shallow_col = mix_bgr(th.ocean, (255, 255, 255), 0.22)
        atlas = np.clip(
            atlas.astype(np.float32) * (1.0 - shelf[:, :, None] * 0.45)
            + np.array(shallow_col, dtype=np.float32) * (shelf[:, :, None] * 0.45),
            0, 255,
        ).astype(np.uint8)

        dist_l = cv2.distanceTransform(land_mask, cv2.DIST_L2, 5)
        interior = np.clip(dist_l / 30.0, 0.0, 1.0)
        land_tex = np.full((ah, aw, 3), th.land_fill, dtype=np.float32)
        edge_tint = mix_bgr(th.land_fill, th.land_edge, 0.18)
        land_tex = land_tex * interior[:, :, None] + np.array(edge_tint, dtype=np.float32) * (1.0 - interior)[:, :, None]
        atlas[land_mask > 0] = np.clip(land_tex[land_mask > 0], 0, 255).astype(np.uint8)

        border_col = mix_bgr(th.land_fill, th.land_edge, 0.45)
        for info in countries.values():
            for poly in info["p"]:
                pts = np.array([
                    [(lon + 180.0) / 360.0 * (aw - 1), (90.0 - lat) / 180.0 * (ah - 1)]
                    for lon, lat in poly
                ], dtype=np.int32)
                cv2.polylines(atlas, [pts], True, border_col, 1, cv2.LINE_AA)
        contours, _ = cv2.findContours(land_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(atlas, contours, -1, th.land_edge, 2, cv2.LINE_AA)
        return atlas

    @staticmethod
    def _rot_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
        y, p = math.radians(-yaw_deg), math.radians(-pitch_deg)
        Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], dtype=np.float32)
        Rp = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]], dtype=np.float32)
        return Rp @ Ry

    def project_latlon(self, lat_deg: float, lon_deg: float, R: np.ndarray, rad: float, alt: float = 1.0) -> Tuple[float, float, float]:
        lon, lat = math.radians(lon_deg), math.radians(lat_deg)
        vr = R @ (np.array([math.cos(lat) * math.sin(lon), -math.sin(lat), math.cos(lat) * math.cos(lon)], dtype=np.float32) * alt)
        return self.cx + vr[0] * rad, self.cy + vr[1] * rad, float(vr[2])

    def render(
        self,
        ctx: RenderContext,
        yaw_deg: float,
        pitch_deg: float,
        arcs: List[dict],
        t_s: float,
        appear: float = 1.0,
        zoom: float = 1.0,
    ) -> Dict[str, Tuple[float, float, float]]:
        ap = ease_out_expo(appear)
        if ap <= 0.02:
            return {}
        rad = int(self.radius * zoom * (0.88 + 0.12 * ap))
        D = rad * 2
        R = self._rot_matrix(yaw_deg, pitch_deg)
        Rinv = R.T

        if not ctx.alpha_mode:
            sh_cx, sh_cy = self.cx + 12, self.cy + rad + 18
            if sh_cy < ctx.h - 10:
                sh_w, sh_h = int(rad * 0.85), max(12, int(rad * 0.11))
                x1s, y1s = max(0, sh_cx - sh_w - 20), max(0, sh_cy - sh_h - 20)
                x2s, y2s = min(ctx.w, sh_cx + sh_w + 20), min(ctx.h, sh_cy + sh_h + 20)
                if x2s > x1s and y2s > y1s:
                    sm = np.zeros((y2s - y1s, x2s - x1s), dtype=np.float32)
                    cv2.ellipse(sm, (sh_cx - x1s, sh_cy - y1s), (sh_w, sh_h), 0, 0, 360, 1.0, -1)
                    sm = cv2.GaussianBlur(sm, (0, 0), 16.0)[:, :, None] * (0.18 if ctx.theme.is_light else 0.38)
                    ctx.frame[y1s:y2s, x1s:x2s] = np.clip(
                        ctx.frame[y1s:y2s, x1s:x2s].astype(np.float32) * (1.0 - sm), 0, 255,
                    ).astype(np.uint8)

        if rad not in self._geom_cache:
            gy, gx = np.mgrid[0:D, 0:D].astype(np.float32)
            nx = (gx - rad) / max(1.0, float(rad))
            ny = (gy - rad) / max(1.0, float(rad))
            r2 = nx * nx + ny * ny
            nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
            L = np.array([-0.42, -0.45, 0.78], dtype=np.float32)
            L /= np.linalg.norm(L)
            ndotl = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0.0, 1.0)
            shade = (0.64 + 0.42 * ndotl)[:, :, None].astype(np.float32)
            rim_col = np.array(mix_bgr(self.theme.ocean, (255, 248, 232), 0.45), dtype=np.float32)
            rim_add = ((1.0 - nz) ** 2.8)[:, :, None].astype(np.float32) * rim_col * 0.42
            edge_a = np.clip((1.0 - np.sqrt(r2)) * rad * 0.7, 0.0, 1.0)
            self._geom_cache[rad] = (nx, ny, nz, shade, rim_add, edge_a)
            if len(self._geom_cache) > 10:
                self._geom_cache.pop(next(iter(self._geom_cache)))
        nx, ny, nz, shade, rim_add, edge_a = self._geom_cache[rad]

        vx = Rinv[0, 0] * nx + Rinv[0, 1] * ny + Rinv[0, 2] * nz
        vy = Rinv[1, 0] * nx + Rinv[1, 1] * ny + Rinv[1, 2] * nz
        vz = Rinv[2, 0] * nx + Rinv[2, 1] * ny + Rinv[2, 2] * nz

        lat = np.arcsin(np.clip(-vy, -1.0, 1.0))
        lon = np.arctan2(vx, vz)
        map_x = np.mod((np.degrees(lon) + 180.0) / 360.0 * (self.aw - 1), self.aw - 1).astype(np.float32)
        map_y = np.clip((90.0 - np.degrees(lat)) / 180.0 * (self.ah - 1), 0.0, self.ah - 2).astype(np.float32)

        sphere = cv2.remap(self.atlas, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        sphere = sphere * shade + rim_add

        px1, py1 = self.cx - rad, self.cy - rad
        cx1, cy1, cx2, cy2 = max(0, px1), max(0, py1), min(ctx.w, px1 + D), min(ctx.h, py1 + D)
        if cx2 > cx1 and cy2 > cy1:
            sx1, sy1 = cx1 - px1, cy1 - py1
            sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
            a_crop = edge_a[sy1:sy2, sx1:sx2, None]
            roi = ctx.frame[cy1:cy2, cx1:cx2].astype(np.float32)
            ctx.frame[cy1:cy2, cx1:cx2] = np.clip(sphere[sy1:sy2, sx1:sx2] * a_crop + roi * (1.0 - a_crop), 0, 255).astype(np.uint8)
            if ctx.alpha_mask is not None:
                ctx.alpha_mask[cy1:cy2, cx1:cx2] = np.maximum(ctx.alpha_mask[cy1:cy2, cx1:cx2], (edge_a[sy1:sy2, sx1:sx2] * 255).astype(np.uint8))

        cv2.circle(ctx.frame, (self.cx, self.cy), rad, ctx.theme.land_edge, 2, cv2.LINE_AA)

        projected_nodes: Dict[str, Tuple[float, float, float]] = {}
        for arc in arcs:
            lat1, lon1 = arc["from"]
            lat2, lon2 = arc["to"]
            prog = clamp01(arc.get("progress", 1.0))
            col = arc.get("color", ctx.theme.primary)
            max_alt = arc.get("alt", 0.22)
            v1 = np.array([math.cos(math.radians(lat1)) * math.sin(math.radians(lon1)), -math.sin(math.radians(lat1)), math.cos(math.radians(lat1)) * math.cos(math.radians(lon1))], dtype=np.float32)
            v2 = np.array([math.cos(math.radians(lat2)) * math.sin(math.radians(lon2)), -math.sin(math.radians(lat2)), math.cos(math.radians(lat2)) * math.cos(math.radians(lon2))], dtype=np.float32)
            omega = math.acos(float(np.clip(np.dot(v1, v2), -0.9999, 0.9999)))

            arc_pts, shadow_pts = [], []
            for s in range(65):
                u = (s / 64.0) * prog
                vi = v1 if omega < 1e-4 else (math.sin((1 - u) * omega) * v1 + math.sin(u * omega) * v2) / math.sin(omega)
                vi = vi / np.linalg.norm(vi)
                vr_s = R @ vi
                vr_e = R @ (vi * (1.0 + max_alt * math.sin(math.pi * u)))
                shadow_pts.append((self.cx + vr_s[0] * rad, self.cy + vr_s[1] * rad, float(vr_s[2])))
                arc_pts.append((self.cx + vr_e[0] * rad, self.cy + vr_e[1] * rad, float(vr_e[2])))

            for i in range(len(shadow_pts) - 1):
                if shadow_pts[i][2] > 0.0 and shadow_pts[i + 1][2] > 0.0 and i % 3 != 2:
                    cv2.line(ctx.frame, (int(shadow_pts[i][0]), int(shadow_pts[i][1])), (int(shadow_pts[i + 1][0]), int(shadow_pts[i + 1][1])), (35, 42, 50), 1, cv2.LINE_AA)
            for i in range(len(arc_pts) - 1):
                if arc_pts[i][2] > -0.05 and arc_pts[i + 1][2] > -0.05:
                    p1 = (int(arc_pts[i][0]), int(arc_pts[i][1]))
                    p2 = (int(arc_pts[i + 1][0]), int(arc_pts[i + 1][1]))
                    cv2.line(ctx.frame, p1, p2, mix_bgr(col, (20, 20, 20), 0.4), 5, cv2.LINE_AA)
                    cv2.line(ctx.frame, p1, p2, col, 3, cv2.LINE_AA)

            if len(arc_pts) >= 2 and arc_pts[-1][2] > 0.0:
                hx, hy = int(arc_pts[-1][0]), int(arc_pts[-1][1])
                ang = math.atan2(arc_pts[-1][1] - arc_pts[-2][1], arc_pts[-1][0] - arc_pts[-2][0])
                tip = (int(hx + 8 * math.cos(ang)), int(hy + 8 * math.sin(ang)))
                left = (int(hx - 6 * math.cos(ang - 0.65)), int(hy - 6 * math.sin(ang - 0.65)))
                right = (int(hx - 6 * math.cos(ang + 0.65)), int(hy - 6 * math.sin(ang + 0.65)))
                cv2.fillPoly(ctx.frame, [np.array([tip, left, right], dtype=np.int32)], (255, 255, 255), cv2.LINE_AA)
                cv2.polylines(ctx.frame, [np.array([tip, left, right], dtype=np.int32)], True, col, 2, cv2.LINE_AA)

            if "from_name" in arc:
                projected_nodes[arc["from_name"]] = self.project_latlon(lat1, lon1, R, rad, 1.0)
            if "to_name" in arc:
                projected_nodes[arc["to_name"]] = self.project_latlon(lat2, lon2, R, rad, 1.0)

        for _, (nx_, ny_, nz_) in projected_nodes.items():
            if nz_ > 0.05:
                pulse = (t_s * 1.1) % 1.0
                cv2.circle(ctx.frame, (int(nx_), int(ny_)), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(ctx.frame, (int(nx_), int(ny_)), 4, ctx.theme.primary, -1, cv2.LINE_AA)
                cv2.circle(ctx.frame, (int(nx_), int(ny_)), int(7 + pulse * 15), ctx.theme.primary, 1, cv2.LINE_AA)
        return projected_nodes


class TopographicZoomMap:
    """Component 2: Regional Map with Bathymetry, Contours & Camera Pan/Zoom."""

    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        lon_bounds: Tuple[float, float],
        lat_bounds: Tuple[float, float],
        theme: Theme,
        highlight_isos: Optional[Dict[str, Tuple[int, int, int]]] = None,
        sea_labels: Optional[List[Tuple[float, float, str]]] = None,
    ):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.lon_min, self.lon_max = lon_bounds
        self.lat_min, self.lat_max = lat_bounds
        self.theme = theme
        self.highlight_isos = highlight_isos or {}
        self.sea_labels = sea_labels or []
        self.scale = 1.6
        self.bw, self.bh = int(w * self.scale), int(h * self.scale)
        self.base_map = self._prerender_base_map()

    def _proj_base(self, lon: float, lat: float) -> Tuple[float, float]:
        u = (lon - self.lon_min) / max(1e-5, (self.lon_max - self.lon_min))
        v = 1.0 - (lat - self.lat_min) / max(1e-5, (self.lat_max - self.lat_min))
        return u * self.bw, v * self.bh

    def _prerender_base_map(self) -> np.ndarray:
        th = self.theme
        countries = get_world_countries()
        bw, bh = self.bw, self.bh
        land_mask = np.zeros((bh, bw), dtype=np.uint8)
        for info in countries.values():
            for poly in info["p"]:
                pts = np.array([self._proj_base(lon, lat) for lon, lat in poly], dtype=np.int32)
                cv2.fillPoly(land_mask, [pts], 255)

        img = np.full((bh, bw, 3), th.ocean, dtype=np.float32)
        dist_o = cv2.distanceTransform(255 - land_mask, cv2.DIST_L2, 5)
        s1 = np.clip(1.0 - dist_o / (56.0 * self.scale), 0.0, 1.0)
        s2 = np.clip(1.0 - dist_o / (18.0 * self.scale), 0.0, 1.0)
        shelf_col = mix_bgr(th.ocean, (255, 255, 255), 0.20 if not th.is_light else 0.30)
        img = img * (1.0 - s1[:, :, None] * 0.32) + np.array(shelf_col, dtype=np.float32) * (s1[:, :, None] * 0.32)
        img = img * (1.0 - s2[:, :, None] * 0.25) + np.array(shelf_col, dtype=np.float32) * (s2[:, :, None] * 0.25)
        for thr in (12 * self.scale, 28 * self.scale, 48 * self.scale):
            ring = np.abs(dist_o - thr) < 0.85
            img[ring] = img[ring] * 0.86 + np.array((235, 240, 245), dtype=np.float32) * 0.14

        dist_l = cv2.distanceTransform(land_mask, cv2.DIST_L2, 5)
        interior = np.clip(dist_l / (32.0 * self.scale), 0.0, 1.0)
        land_col = np.full((bh, bw, 3), th.land_fill, dtype=np.float32)
        coastal_shade = mix_bgr(th.land_fill, th.land_edge, 0.20)
        land_col = land_col * interior[:, :, None] + np.array(coastal_shade, dtype=np.float32) * (1.0 - interior)[:, :, None]

        for iso, hcol in self.highlight_isos.items():
            if iso in countries:
                hm = np.zeros((bh, bw), dtype=np.uint8)
                for poly in countries[iso]["p"]:
                    pts = np.array([self._proj_base(lon, lat) for lon, lat in poly], dtype=np.int32)
                    cv2.fillPoly(hm, [pts], 255)
                land_col[hm > 0] = land_col[hm > 0] * 0.58 + np.array(hcol, dtype=np.float32) * 0.42

        img[land_mask > 0] = land_col[land_mask > 0]
        out = np.clip(img, 0, 255).astype(np.uint8)

        grat_col = mix_bgr(th.ocean, th.land_edge, 0.22)
        for lon in range(int(self.lon_min) // 5 * 5, int(self.lon_max) + 1, 5):
            lx = int(self._proj_base(lon, self.lat_min)[0])
            if 0 <= lx < bw:
                cv2.line(out, (lx, 0), (lx, bh), grat_col, 1)
        for lat in range(int(self.lat_min) // 5 * 5, int(self.lat_max) + 1, 5):
            ly = int(self._proj_base(self.lon_min, lat)[1])
            if 0 <= ly < bh:
                cv2.line(out, (0, ly), (bw, ly), grat_col, 1)

        border_col = mix_bgr(th.land_fill, th.land_edge, 0.45)
        for info in countries.values():
            for poly in info["p"]:
                pts = np.array([self._proj_base(lon, lat) for lon, lat in poly], dtype=np.int32)
                cv2.polylines(out, [pts], True, border_col, 1, cv2.LINE_AA)
        contours, _ = cv2.findContours(land_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, th.land_edge, 2, cv2.LINE_AA)
        return out

    def _cam_window(self, cam_zoom: float, focus_lonlat: Optional[Tuple[float, float]]) -> Tuple[float, float, float, float]:
        z = max(1.0, cam_zoom)
        span_lon = (self.lon_max - self.lon_min) / z
        span_lat = (self.lat_max - self.lat_min) / z
        clon = (self.lon_min + self.lon_max) * 0.5 if focus_lonlat is None else focus_lonlat[0]
        clat = (self.lat_min + self.lat_max) * 0.5 if focus_lonlat is None else focus_lonlat[1]
        v_lon_min = max(self.lon_min, min(self.lon_max - span_lon, clon - span_lon * 0.5))
        v_lat_min = max(self.lat_min, min(self.lat_max - span_lat, clat - span_lat * 0.5))
        return v_lon_min, v_lon_min + span_lon, v_lat_min, v_lat_min + span_lat

    def project_view(self, lon: float, lat: float, cam_zoom: float = 1.0, focus_lonlat: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        vmin_x, vmax_x, vmin_y, vmax_y = self._cam_window(cam_zoom, focus_lonlat)
        u = (lon - vmin_x) / max(1e-5, vmax_x - vmin_x)
        v = 1.0 - (lat - vmin_y) / max(1e-5, vmax_y - vmin_y)
        return self.x + u * self.w, self.y + v * self.h

    def render(
        self,
        ctx: RenderContext,
        hazard_zones: List[dict],
        flow_routes: List[dict],
        hotspots: List[dict],
        t_s: float,
        title: str = "REGIONAL SECTOR",
        cam_zoom: float = 1.0,
        focus_lonlat: Optional[Tuple[float, float]] = None,
        scale_km_label: str = "500 KM",
    ):
        x1, y1, x2, y2 = self.x, self.y, self.x + self.w, self.y + self.h
        draw_editorial_card(ctx, x1, y1, self.w, self.h, radius=10, alpha=1.0, accent_side=None, crop_marks=True)

        vmin_x, vmax_x, vmin_y, vmax_y = self._cam_window(cam_zoom, focus_lonlat)
        bx1 = int((vmin_x - self.lon_min) / (self.lon_max - self.lon_min) * self.bw)
        bx2 = int((vmax_x - self.lon_min) / (self.lon_max - self.lon_min) * self.bw)
        by1 = int((1.0 - (vmax_y - self.lat_min) / (self.lat_max - self.lat_min)) * self.bh)
        by2 = int((1.0 - (vmin_y - self.lat_min) / (self.lat_max - self.lat_min)) * self.bh)
        bx1, bx2 = max(0, bx1), min(self.bw, max(bx1 + 4, bx2))
        by1, by2 = max(0, by1), min(self.bh, max(by1 + 4, by2))

        map_roi = cv2.resize(self.base_map[by1:by2, bx1:bx2], (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        for hz in hazard_zones:
            pts = np.array([
                [self.project_view(lon, lat, cam_zoom, focus_lonlat)[0] - x1, self.project_view(lon, lat, cam_zoom, focus_lonlat)[1] - y1]
                for lon, lat in hz["poly"]
            ], dtype=np.int32)
            col = hz.get("color", ctx.theme.secondary)
            mask = np.zeros((self.h, self.w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            stripe = np.zeros_like(map_roi)
            off = int(t_s * 24) % 16
            for d in range(-self.h, self.w + self.h, 16):
                cv2.line(stripe, (d + off, 0), (d + off - self.h, self.h), col, 2, cv2.LINE_AA)
            mix = cv2.addWeighted(cv2.addWeighted(map_roi, 0.78, np.full_like(map_roi, col), 0.22, 0), 1.0, stripe, 0.28, 0)
            m3 = mask > 0
            map_roi[m3] = mix[m3]
            cv2.polylines(map_roi, [pts], True, col, 2, cv2.LINE_AA)

        for route in flow_routes:
            spline = catmull_rom_spline([
                (self.project_view(lon, lat, cam_zoom, focus_lonlat)[0] - x1, self.project_view(lon, lat, cam_zoom, focus_lonlat)[1] - y1)
                for lon, lat in route["coords"]
            ], 22)
            sub = spline[:max(2, int(len(spline) * clamp01(route.get("progress", 1.0))))]
            col, thick = route.get("color", ctx.theme.primary), route.get("width", 5)
            arr = sub.astype(np.int32)
            cv2.polylines(map_roi, [arr], False, (245, 240, 232) if not ctx.theme.is_light else (35, 38, 44), thick + 4, cv2.LINE_AA)
            cv2.polylines(map_roi, [arr], False, col, thick, cv2.LINE_AA)

            if len(sub) > 8:
                phase = (t_s * 0.42) % 1.0
                for k in range(3):
                    idx = min(len(sub) - 2, max(1, int(((phase + k / 3.0) % 1.0) * (len(sub) - 2))))
                    ang = math.atan2(sub[idx + 1][1] - sub[idx][1], sub[idx + 1][0] - sub[idx][0])
                    sz = 8 + thick * 0.5
                    pL = (int(sub[idx][0] - sz * math.cos(ang - 0.55)), int(sub[idx][1] - sz * math.sin(ang - 0.55)))
                    pR = (int(sub[idx][0] - sz * math.cos(ang + 0.55)), int(sub[idx][1] - sz * math.sin(ang + 0.55)))
                    pTip = (int(sub[idx][0] + 5 * math.cos(ang)), int(sub[idx][1] + 5 * math.sin(ang)))
                    cv2.polylines(map_roi, [np.array([pL, pTip, pR], dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

        mask = get_rounded_mask(self.w, self.h, 10)
        m16 = mask[:, :, None].astype(np.uint16)
        roi = ctx.frame[y1:y2, x1:x2]
        ctx.frame[y1:y2, x1:x2] = ((roi.astype(np.uint16) * (255 - m16) + map_roi.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)
        if ctx.alpha_mask is not None:
            ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], mask)
        ctx.draw.rounded_rectangle([x1, y1, x2 - 1, y2 - 1], radius=10, outline=bgr_to_rgba(ctx.theme.border, 220), width=2)

        for slon, slat, sname in self.sea_labels:
            sx, sy = self.project_view(slon, slat, cam_zoom, focus_lonlat)
            if x1 + 40 < sx < x2 - 40 and y1 + 35 < sy < y2 - 35:
                ctx.fonts.draw_text(ctx.draw, (sx, sy), sname, "PlayfairDisplay-Italic", 15, bgr_to_rgba((210, 225, 236), 150), tracking=2.6, align="center", anchor_y="middle")

        for hs in hotspots:
            hx, hy = self.project_view(hs["lon"], hs["lat"], cam_zoom, focus_lonlat)
            if not (x1 + 20 < hx < x2 - 20 and y1 + 20 < hy < y2 - 20):
                continue
            col = hs.get("color", ctx.theme.secondary)
            pulse = (t_s * 1.1 + hs.get("phase", 0.0)) % 1.0
            cv2.circle(ctx.frame, (int(hx), int(hy)), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ctx.frame, (int(hx), int(hy)), 5, col, -1, cv2.LINE_AA)
            cv2.circle(ctx.frame, (int(hx), int(hy)), int(8 + pulse * 22), col, 1, cv2.LINE_AA)
            lw, lh = ctx.fonts.measure(hs["label"], "BarlowCondensed-Bold", 15, tracking=1.0)
            lx, ly = int(min(x2 - lw - 24, hx + 12)), int(hy - lh // 2 - 4)
            ctx.draw.rounded_rectangle([lx, ly, lx + lw + 14, ly + lh + 8], radius=4, fill=(20, 24, 30, 215), outline=bgr_to_rgba(col, 220), width=1)
            ctx.fonts.draw_text(ctx.draw, (lx + 7, ly + 4), hs["label"], "BarlowCondensed-Bold", 15, (248, 245, 238, 255), tracking=1.0)

        tw, _ = ctx.fonts.measure(title, "SpaceGrotesk", 16, weight=700, tracking=1.2)
        ctx.draw.rounded_rectangle([x1 + 14, y1 + 12, x1 + 36 + tw, y1 + 42], radius=6, fill=bgr_to_rgba(ctx.theme.bg_elevated, 235), outline=bgr_to_rgba(ctx.theme.border, 220), width=1)
        ctx.fonts.draw_text(ctx.draw, (x1 + 25, y1 + 18), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.2)

        ncx, ncy = x2 - 36, y1 + 36
        cv2.circle(ctx.frame, (ncx, ncy), 18, (24, 30, 38), -1, cv2.LINE_AA)
        cv2.circle(ctx.frame, (ncx, ncy), 18, ctx.theme.border, 1, cv2.LINE_AA)
        cv2.fillPoly(ctx.frame, [np.array([(ncx, ncy - 13), (ncx - 5, ncy + 3), (ncx, ncy), (ncx + 5, ncy + 3)], dtype=np.int32)], ctx.theme.primary, cv2.LINE_AA)
        ctx.fonts.draw_text(ctx.draw, (ncx, ncy + 5), "N", "JetBrainsMono", 10, (240, 236, 228, 240), align="center")

        sx1, sy = x2 - 140, y2 - 22
        cv2.line(ctx.frame, (sx1, sy), (sx1 + 110, sy), (240, 236, 228), 2)
        cv2.line(ctx.frame, (sx1, sy - 5), (sx1, sy + 5), (240, 236, 228), 2)
        cv2.line(ctx.frame, (sx1 + 110, sy - 5), (sx1 + 110, sy + 5), (240, 236, 228), 2)
        ctx.fonts.draw_text(ctx.draw, (sx1 + 55, sy - 18), scale_km_label, "JetBrainsMono", 11, (240, 236, 228, 240), align="center", weight=700)


class ChoroplethHeatmapMap:
    """Component 3: Country Choropleth Intensity Map with Pre-rasterized LUT."""

    def __init__(self, x: int, y: int, w: int, h: int, lon_bounds: Tuple[float, float], lat_bounds: Tuple[float, float], theme: Theme):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.lon_min, self.lon_max = lon_bounds
        self.lat_min, self.lat_max = lat_bounds
        countries = get_world_countries()
        self.iso_list = list(countries.keys())
        self.iso_to_id = {iso: i + 1 for i, iso in enumerate(self.iso_list)}
        self.id_map = np.zeros((h, w), dtype=np.int32)
        border_mask = np.zeros((h, w), dtype=np.uint8)
        for iso, info in countries.items():
            cid = self.iso_to_id[iso]
            for poly in info["p"]:
                pts = np.array([[self.project(lon, lat)[0] - x, self.project(lon, lat)[1] - y] for lon, lat in poly], dtype=np.int32)
                cv2.fillPoly(self.id_map, [pts], cid)
                cv2.polylines(border_mask, [pts], True, 255, 1, cv2.LINE_AA)
        self.border_a = (border_mask.astype(np.float32) / 255.0)[:, :, None] * 0.72

    def project(self, lon: float, lat: float) -> Tuple[float, float]:
        u = (lon - self.lon_min) / max(1e-5, self.lon_max - self.lon_min)
        v = 1.0 - (lat - self.lat_min) / max(1e-5, self.lat_max - self.lat_min)
        return self.x + u * self.w, self.y + v * self.h

    @staticmethod
    def _ramp_bgr(val01: float, th: Theme) -> Tuple[int, int, int]:
        v = clamp01(val01)
        stops = [mix_bgr(th.land_fill, th.tertiary, 0.15), th.tertiary, mix_bgr(th.tertiary, th.primary, 0.55), th.primary]
        pos = v * (len(stops) - 1)
        idx = min(len(stops) - 2, int(pos))
        return mix_bgr(stops[idx], stops[idx + 1], pos - idx)

    def render(self, ctx: RenderContext, title: str, iso_values_t0: Dict[str, float], iso_values_t1: Dict[str, float], progress: float, max_val: float, unit_label: str, callout_isos: Optional[List[Tuple[str, float, float, str]]] = None):
        draw_editorial_card(ctx, self.x, self.y, self.w, self.h, radius=10, alpha=1.0, accent_side=None, crop_marks=True)
        x1, y1, x2, y2 = self.x, self.y, self.x + self.w, self.y + self.h
        p = ease_in_out_cubic(clamp01(progress))
        lut = np.zeros((len(self.iso_list) + 1, 3), dtype=np.uint8)
        lut[0] = ctx.theme.ocean
        for iso, cid in self.iso_to_id.items():
            if iso in iso_values_t0 or iso in iso_values_t1:
                v0 = iso_values_t0.get(iso, 0.0)
                v1 = iso_values_t1.get(iso, v0)
                lut[cid] = self._ramp_bgr((v0 + (v1 - v0) * p) / max(1e-5, max_val), ctx.theme)
            else:
                lut[cid] = ctx.theme.land_fill
        roi = lut[self.id_map].astype(np.float32)
        roi = np.clip(roi * (1.0 - self.border_a) + np.array(ctx.theme.land_edge, dtype=np.float32) * self.border_a, 0, 255).astype(np.uint8)

        mask = get_rounded_mask(self.w, self.h, 10)
        m16 = mask[:, :, None].astype(np.uint16)
        ctx.frame[y1:y2, x1:x2] = ((ctx.frame[y1:y2, x1:x2].astype(np.uint16) * (255 - m16) + roi.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)
        if ctx.alpha_mask is not None:
            ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], mask)
        ctx.draw.rounded_rectangle([x1, y1, x2 - 1, y2 - 1], radius=10, outline=bgr_to_rgba(ctx.theme.border, 220), width=2)

        tw, _ = ctx.fonts.measure(title, "SpaceGrotesk", 16, weight=700, tracking=1.1)
        ctx.draw.rounded_rectangle([x1 + 14, y1 + 12, x1 + 36 + tw, y1 + 42], radius=6, fill=bgr_to_rgba(ctx.theme.bg_elevated, 240), outline=bgr_to_rgba(ctx.theme.border, 210), width=1)
        ctx.fonts.draw_text(ctx.draw, (x1 + 25, y1 + 18), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.1)

        lx1, ly1, lw, lh = x1 + 18, y2 - 54, 240, 38
        ctx.draw.rounded_rectangle([lx1, ly1, lx1 + lw, ly1 + lh], radius=6, fill=bgr_to_rgba(ctx.theme.bg_elevated, 235), outline=bgr_to_rgba(ctx.theme.border, 200), width=1)
        for gx in range(lw - 24):
            cv2.line(ctx.frame, (lx1 + 12 + gx, ly1 + 10), (lx1 + 12 + gx, ly1 + 18), self._ramp_bgr(gx / max(1, lw - 25), ctx.theme), 1)
        ctx.fonts.draw_text(ctx.draw, (lx1 + 12, ly1 + 22), "0", "JetBrainsMono", 10, bgr_to_rgba(ctx.theme.muted, 240))
        ctx.fonts.draw_text(ctx.draw, (lx1 + lw - 12, ly1 + 22), f"{int(max_val)}{unit_label}", "JetBrainsMono", 10, bgr_to_rgba(ctx.theme.text, 255), align="right", weight=700)

        if callout_isos:
            for iso, lon, lat, label in callout_isos:
                cx, cy = self.project(lon, lat)
                val = iso_values_t0.get(iso, 0.0) + (iso_values_t1.get(iso, 0.0) - iso_values_t0.get(iso, 0.0)) * p
                txt = f"{label}: {val:.0f}{unit_label}"
                bw, _ = ctx.fonts.measure(txt, "BarlowCondensed-Bold", 14, tracking=0.7)
                ctx.draw.rounded_rectangle([cx - bw // 2 - 7, cy - 11, cx + bw // 2 + 7, cy + 11], radius=4, fill=(24, 26, 30, 220), outline=bgr_to_rgba(ctx.theme.tertiary, 220), width=1)
                ctx.fonts.draw_text(ctx.draw, (cx, cy), txt, "BarlowCondensed-Bold", 14, (248, 244, 236, 255), align="center", anchor_y="middle", tracking=0.7)


class SplitComparisonMap:
    """Component 4: Animated Vertical Wipe Comparison Divider Map."""

    def __init__(self, x: int, y: int, w: int, h: int, lon_bounds: Tuple[float, float], lat_bounds: Tuple[float, float], theme: Theme):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.lon_min, self.lon_max = lon_bounds
        self.lat_min, self.lat_max = lat_bounds
        self.base_resized = cv2.resize(
            TopographicZoomMap(x, y, w, h, lon_bounds, lat_bounds, theme)._prerender_base_map(),
            (w, h), interpolation=cv2.INTER_AREA,
        )

    def project(self, lon: float, lat: float) -> Tuple[float, float]:
        u = (lon - self.lon_min) / max(1e-5, self.lon_max - self.lon_min)
        v = 1.0 - (lat - self.lat_min) / max(1e-5, self.lat_max - self.lat_min)
        return self.x + u * self.w, self.y + v * self.h

    def render(self, ctx: RenderContext, left_label: str, right_label: str, left_routes: List[dict], right_routes: List[dict], split_pos01: float, t_s: float, hazard_right: Optional[List[Tuple[float, float]]] = None):
        x1, y1, x2, y2 = self.x, self.y, self.x + self.w, self.y + self.h
        draw_editorial_card(ctx, x1, y1, self.w, self.h, radius=10, alpha=1.0, accent_side=None, crop_marks=True)

        left_img = self.base_resized.copy()
        right_img = cv2.addWeighted(self.base_resized, 0.88, np.full_like(self.base_resized, ctx.theme.primary), 0.12, 0)

        if hazard_right:
            pts = np.array([[self.project(lon, lat)[0] - x1, self.project(lon, lat)[1] - y1] for lon, lat in hazard_right], dtype=np.int32)
            cv2.fillPoly(right_img, [pts], mix_bgr(ctx.theme.ocean, ctx.theme.primary, 0.45), cv2.LINE_AA)
            cv2.polylines(right_img, [pts], True, ctx.theme.primary, 2, cv2.LINE_AA)

        for canvas, routes in ((left_img, left_routes), (right_img, right_routes)):
            for rt in routes:
                sp = catmull_rom_spline([(self.project(lon, lat)[0] - x1, self.project(lon, lat)[1] - y1) for lon, lat in rt["coords"]], 20)
                sub = sp[:max(2, int(len(sp) * clamp01(rt.get("progress", 1.0))))]
                col, thick = rt.get("color", ctx.theme.tertiary), rt.get("width", 5)
                cv2.polylines(canvas, [sub.astype(np.int32)], False, (20, 24, 28), thick + 4, cv2.LINE_AA)
                cv2.polylines(canvas, [sub.astype(np.int32)], False, col, thick, cv2.LINE_AA)
                if len(sub) > 6:
                    idx = min(len(sub) - 2, max(1, int(((t_s * 0.45) % 1.0) * (len(sub) - 2))))
                    ang = math.atan2(sub[idx + 1][1] - sub[idx][1], sub[idx + 1][0] - sub[idx][0])
                    pL = (int(sub[idx][0] - 9 * math.cos(ang - 0.55)), int(sub[idx][1] - 9 * math.sin(ang - 0.55)))
                    pR = (int(sub[idx][0] - 9 * math.cos(ang + 0.55)), int(sub[idx][1] - 9 * math.sin(ang + 0.55)))
                    pTip = (int(sub[idx][0] + 5 * math.cos(ang)), int(sub[idx][1] + 5 * math.sin(ang)))
                    cv2.polylines(canvas, [np.array([pL, pTip, pR], dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

        sp_x = max(60, min(self.w - 60, int(self.w * clamp01(split_pos01))))
        combined = left_img.copy()
        combined[:, sp_x:] = right_img[:, sp_x:]

        mask = get_rounded_mask(self.w, self.h, 10)
        m16 = mask[:, :, None].astype(np.uint16)
        ctx.frame[y1:y2, x1:x2] = ((ctx.frame[y1:y2, x1:x2].astype(np.uint16) * (255 - m16) + combined.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)
        if ctx.alpha_mask is not None:
            ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], mask)
        ctx.draw.rounded_rectangle([x1, y1, x2 - 1, y2 - 1], radius=10, outline=bgr_to_rgba(ctx.theme.border, 220), width=2)

        div_x = x1 + sp_x
        cv2.line(ctx.frame, (div_x, y1), (div_x, y2), (255, 255, 255), 3, cv2.LINE_AA)
        hy = y1 + self.h // 2
        cv2.circle(ctx.frame, (div_x, hy), 18, ctx.theme.bg_elevated, -1, cv2.LINE_AA)
        cv2.circle(ctx.frame, (div_x, hy), 18, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.polylines(ctx.frame, [np.array([(div_x - 4, hy - 6), (div_x - 9, hy), (div_x - 4, hy + 6)], dtype=np.int32)], False, ctx.theme.text, 2, cv2.LINE_AA)
        cv2.polylines(ctx.frame, [np.array([(div_x + 4, hy - 6), (div_x + 9, hy), (div_x + 4, hy + 6)], dtype=np.int32)], False, ctx.theme.text, 2, cv2.LINE_AA)

        lw, _ = ctx.fonts.measure(left_label, "SpaceGrotesk", 15, weight=700, tracking=1.0)
        ctx.draw.rounded_rectangle([x1 + 14, y1 + 14, x1 + 36 + lw, y1 + 44], radius=6, fill=bgr_to_rgba(ctx.theme.tertiary, 235))
        ctx.fonts.draw_text(ctx.draw, (x1 + 25, y1 + 20), left_label, "SpaceGrotesk", 15, (20, 22, 26, 255), weight=700, tracking=1.0)

        rw, _ = ctx.fonts.measure(right_label, "SpaceGrotesk", 15, weight=700, tracking=1.0)
        ctx.draw.rounded_rectangle([x2 - 36 - rw, y1 + 14, x2 - 14, y1 + 44], radius=6, fill=bgr_to_rgba(ctx.theme.primary, 240))
        ctx.fonts.draw_text(ctx.draw, (x2 - 25, y1 + 20), right_label, "SpaceGrotesk", 15, (255, 252, 246, 255), weight=700, tracking=1.0, align="right")


class GeoBubbleFlowMap:
    """Component 5: Proportional Volume Bubbles + Curved Flow Arcs."""

    def __init__(self, x: int, y: int, w: int, h: int, lon_bounds: Tuple[float, float], lat_bounds: Tuple[float, float], theme: Theme):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.lon_min, self.lon_max = lon_bounds
        self.lat_min, self.lat_max = lat_bounds
        self.base_resized = cv2.resize(
            TopographicZoomMap(x, y, w, h, lon_bounds, lat_bounds, theme)._prerender_base_map(),
            (w, h), interpolation=cv2.INTER_AREA,
        )

    def project(self, lon: float, lat: float) -> Tuple[float, float]:
        u = (lon - self.lon_min) / max(1e-5, self.lon_max - self.lon_min)
        v = 1.0 - (lat - self.lat_min) / max(1e-5, self.lat_max - self.lat_min)
        return self.x + u * self.w, self.y + v * self.h

    def render(self, ctx: RenderContext, title: str, flows: List[dict], bubbles: List[dict], progress: float, t_s: float):
        x1, y1, x2, y2 = self.x, self.y, self.x + self.w, self.y + self.h
        draw_editorial_card(ctx, x1, y1, self.w, self.h, radius=10, alpha=1.0, accent_side=None, crop_marks=True)

        roi = self.base_resized.copy()
        for fl in flows:
            p1, p2 = self.project(*fl["from"]), self.project(*fl["to"])
            p1, p2 = (p1[0] - x1, p1[1] - y1), (p2[0] - x1, p2[1] - y1)
            mid = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            bend = fl.get("bend", 0.22)
            ctrl = (mid[0] - dy * bend, mid[1] + dx * bend)
            prog = clamp01(progress * 1.15)
            pts = [
                ((1 - u) ** 2 * p1[0] + 2 * (1 - u) * u * ctrl[0] + u ** 2 * p2[0],
                 (1 - u) ** 2 * p1[1] + 2 * (1 - u) * u * ctrl[1] + u ** 2 * p2[1])
                for u in (s / 40.0 * prog for s in range(41))
            ]
            col, w_px = fl.get("color", ctx.theme.primary), fl.get("width", 4)
            cv2.polylines(roi, [np.array(pts, dtype=np.int32)], False, (25, 28, 34), w_px + 3, cv2.LINE_AA)
            cv2.polylines(roi, [np.array(pts, dtype=np.int32)], False, col, w_px, cv2.LINE_AA)
            if len(pts) > 4:
                idx = min(len(pts) - 2, max(1, int(((t_s * 0.5) % 1.0) * (len(pts) - 2))))
                ang = math.atan2(pts[idx + 1][1] - pts[idx][1], pts[idx + 1][0] - pts[idx][0])
                pL = (int(pts[idx][0] - 8 * math.cos(ang - 0.55)), int(pts[idx][1] - 8 * math.sin(ang - 0.55)))
                pR = (int(pts[idx][0] - 8 * math.cos(ang + 0.55)), int(pts[idx][1] - 8 * math.sin(ang + 0.55)))
                pTip = (int(pts[idx][0] + 4 * math.cos(ang)), int(pts[idx][1] + 4 * math.sin(ang)))
                cv2.polylines(roi, [np.array([pL, pTip, pR], dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

        mask = get_rounded_mask(self.w, self.h, 10)
        m16 = mask[:, :, None].astype(np.uint16)
        ctx.frame[y1:y2, x1:x2] = ((ctx.frame[y1:y2, x1:x2].astype(np.uint16) * (255 - m16) + roi.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)
        if ctx.alpha_mask is not None:
            ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], mask)
        ctx.draw.rounded_rectangle([x1, y1, x2 - 1, y2 - 1], radius=10, outline=bgr_to_rgba(ctx.theme.border, 220), width=2)

        for i, b in enumerate(bubbles):
            bx, by = self.project(b["lon"], b["lat"])
            sp = spring_damped(stagger(progress, i * 0.08, 0.55))
            r = max(6, int(b["radius"] * sp))
            col = b.get("color", ctx.theme.primary)
            cv2.circle(ctx.frame, (int(bx), int(by)), r + 3, (255, 252, 245), -1, cv2.LINE_AA)
            cv2.circle(ctx.frame, (int(bx), int(by)), r, col, -1, cv2.LINE_AA)
            cv2.circle(ctx.frame, (int(bx), int(by)), r, (28, 30, 34), 2, cv2.LINE_AA)
            if sp > 0.55:
                ctx.fonts.draw_text(ctx.draw, (bx, by), b["metric"], "BebasNeue", max(14, int(r * 0.85)), (255, 252, 246, 255), align="center", anchor_y="middle")
                lw, _ = ctx.fonts.measure(b["label"], "BarlowCondensed-Bold", 14, tracking=0.8)
                ctx.draw.rounded_rectangle([bx - lw // 2 - 6, by + r + 5, bx + lw // 2 + 6, by + r + 24], radius=4, fill=(22, 24, 28, 225))
                ctx.fonts.draw_text(ctx.draw, (bx, by + r + 14), b["label"], "BarlowCondensed-Bold", 14, (248, 244, 236, 255), align="center", anchor_y="middle", tracking=0.8)

        tw, _ = ctx.fonts.measure(title, "SpaceGrotesk", 16, weight=700, tracking=1.1)
        ctx.draw.rounded_rectangle([x1 + 14, y1 + 12, x1 + 36 + tw, y1 + 42], radius=6, fill=bgr_to_rgba(ctx.theme.bg_elevated, 240), outline=bgr_to_rgba(ctx.theme.border, 210), width=1)
        ctx.fonts.draw_text(ctx.draw, (x1 + 25, y1 + 18), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.1)


class InsetLocatorMinimap:
    """Component 6: Picture-in-Picture World Context Locator."""

    def __init__(self, x: int, y: int, w: int, h: int, theme: Theme):
        self.x, self.y, self.w, self.h = x, y, w, h
        countries = get_world_countries()
        self.base = np.full((h, w, 3), theme.ocean, dtype=np.uint8)
        for info in countries.values():
            for poly in info["p"]:
                pts = np.array([[(lon + 180.0) / 360.0 * w, (90.0 - lat) / 180.0 * h] for lon, lat in poly], dtype=np.int32)
                cv2.fillPoly(self.base, [pts], theme.land_fill, cv2.LINE_AA)
                cv2.polylines(self.base, [pts], True, theme.land_edge, 1)

    def render(self, ctx: RenderContext, focus_lon_bounds: Tuple[float, float], focus_lat_bounds: Tuple[float, float], label: str = "GLOBAL CONTEXT", t_s: float = 0.0):
        x1, y1, x2, y2 = self.x, self.y, self.x + self.w, self.y + self.h
        draw_editorial_card(ctx, x1, y1, self.w, self.h, radius=8, alpha=1.0, accent_side=None)
        mask = get_rounded_mask(self.w, self.h, 8)
        m16 = mask[:, :, None].astype(np.uint16)
        ctx.frame[y1:y2, x1:x2] = ((ctx.frame[y1:y2, x1:x2].astype(np.uint16) * (255 - m16) + self.base.astype(np.uint16) * m16 + 127) // 255).astype(np.uint8)
        if ctx.alpha_mask is not None:
            ctx.alpha_mask[y1:y2, x1:x2] = np.maximum(ctx.alpha_mask[y1:y2, x1:x2], mask)
        ctx.draw.rounded_rectangle([x1, y1, x2 - 1, y2 - 1], radius=8, outline=bgr_to_rgba(ctx.theme.border, 220), width=2)

        bx1 = int(x1 + (focus_lon_bounds[0] + 180.0) / 360.0 * self.w)
        bx2 = int(x1 + (focus_lon_bounds[1] + 180.0) / 360.0 * self.w)
        by1 = int(y1 + (90.0 - focus_lat_bounds[1]) / 180.0 * self.h)
        by2 = int(y1 + (90.0 - focus_lat_bounds[0]) / 180.0 * self.h)
        cv2.rectangle(ctx.frame, (bx1, by1), (bx2, by2), ctx.theme.primary, 2)
        lw_m, _ = ctx.fonts.measure(label, "JetBrainsMono", 10, weight=700)
        ctx.draw.rounded_rectangle([x1 + 6, y2 - 22, x1 + 18 + lw_m, y2 - 6], radius=3, fill=(18, 22, 28, 215))
        ctx.fonts.draw_text(ctx.draw, (x1 + 12, y2 - 14), label, "JetBrainsMono", 10, (245, 240, 232, 250), weight=700, anchor_y="middle")


class ElevationTerrainProfile:
    """Component 7: Mountain/Sea Topographic Cross-Section Profile."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, title: str, elevations_m: List[float], peaks: List[Tuple[float, str]], progress: float):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="top", accent_bgr=ctx.theme.primary)
        ctx.fonts.draw_text(ctx.draw, (x + 20, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        gx1, gy1, gx2, gy2 = x + 64, y + 48, x + w - 28, y + h - 32
        gw, gh = gx2 - gx1, gy2 - gy1
        if gw <= 40 or gh <= 40:
            return
        max_e = max(max(elevations_m), 100.0) * 1.18
        for step in range(3):
            gy = int(gy1 + gh * (step / 2.0))
            cv2.line(ctx.frame, (gx1, gy), (gx2, gy), ctx.theme.grid, 1)
            ctx.fonts.draw_text(ctx.draw, (gx1 - 8, gy), f"{int(max_e * (1.0 - step / 2.0)):,}m", "JetBrainsMono", 11, bgr_to_rgba(ctx.theme.muted, 220), align="right", anchor_y="middle")

        pts = [(gx1 + (i / (len(elevations_m) - 1)) * gw, gy2 - (ev / max_e) * gh) for i, ev in enumerate(elevations_m)]
        spline = catmull_rom_spline(pts, 14)
        sub = spline[:max(2, int(len(spline) * ease_out_expo(clamp01(progress))))]

        poly_fill = np.vstack([sub, [[sub[-1, 0], gy2], [sub[0, 0], gy2]]]).astype(np.int32)
        cv2.fillPoly(ctx.frame, [poly_fill], mix_bgr(ctx.theme.bg_elevated, ctx.theme.primary, 0.32), cv2.LINE_AA)
        cv2.polylines(ctx.frame, [sub.astype(np.int32)], False, ctx.theme.primary, 3, cv2.LINE_AA)

        for pos01, lbl in peaks:
            if clamp01(progress) >= pos01 * 0.85:
                idx = min(len(spline) - 1, max(0, int(pos01 * (len(spline) - 1))))
                px, py = int(spline[idx, 0]), int(spline[idx, 1])
                cv2.line(ctx.frame, (px, py), (px, max(gy1 + 4, py - 24)), ctx.theme.muted, 1)
                cv2.circle(ctx.frame, (px, py), 4, ctx.theme.primary, -1, cv2.LINE_AA)
                ctx.fonts.draw_text(ctx.draw, (px, max(gy1 - 10, py - 38)), lbl, "BarlowCondensed-Bold", 14, bgr_to_rgba(ctx.theme.text, 245), align="center", tracking=0.7)

        hx, hy = int(sub[-1, 0]), int(sub[-1, 1])
        cv2.circle(ctx.frame, (hx, hy), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(ctx.frame, (hx, hy), 4, ctx.theme.secondary, -1, cv2.LINE_AA)


# ==============================================================================
# 7. EDITORIAL & DATA MOTION COMPONENTS (15 STUDIO WIDGETS)
# ==============================================================================
class CalloutPinHUD:
    """Component 8: Animated Pin + Auto-Sized Card with smooth text alpha fade."""

    def render(
        self,
        ctx: RenderContext,
        px: float,
        py: float,
        title: str,
        metric: str,
        badge: str = "ACTIVE",
        direction: str = "NE",
        progress: float = 1.0,
        accent_bgr: Optional[Tuple[int, int, int]] = None,
        t_s: float = 0.0,
        elbow_dx: int = 44,
        elbow_dy: int = 40,
    ):
        p = clamp01(progress)
        if p <= 0.01:
            return
        accent = accent_bgr if accent_bgr is not None else ctx.theme.primary
        p_pin = spring_damped(stagger(p, 0.0, 0.28))
        p_line = ease_out_expo(stagger(p, 0.08, 0.30))
        p_card = ease_out_expo(stagger(p, 0.18, 0.34))

        cv2.circle(ctx.frame, (int(px), int(py)), max(3, int(7 * p_pin)), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(ctx.frame, (int(px), int(py)), max(2, int(5 * p_pin)), accent, -1, cv2.LINE_AA)

        dx = 1 if "E" in direction else -1
        dy = -1 if "N" in direction else 1
        tw_t, _ = ctx.fonts.measure(title, "SpaceGrotesk", 15, weight=700, tracking=0.6)
        tw_b, _ = ctx.fonts.measure(badge, "BarlowCondensed-Bold", 12, tracking=0.8)
        tw_m, _ = ctx.fonts.measure(metric, "JetBrainsMono", 17, weight=700)
        full_cw = max(236, tw_t + tw_b + 42, tw_m + 34)

        ex, ey = px + dx * elbow_dx * p_line, py + dy * elbow_dy * p_line
        cv2.line(ctx.frame, (int(px), int(py)), (int(ex), int(ey)), accent, 2, cv2.LINE_AA)

        if p_card > 0.08:
            cw, ch = int(full_cw * p_card), 64
            cx = max(16, min(ctx.w - cw - 16, int(ex) if dx > 0 else int(ex - cw)))
            cy = max(16, min(ctx.h - ch - 16, int(ey - ch - 5) if dy < 0 else int(ey + 5)))
            hx = cx + cw if dx > 0 else cx
            cv2.line(ctx.frame, (int(ex), int(ey)), (int(hx), int(ey)), accent, 2, cv2.LINE_AA)
            draw_editorial_card(ctx, cx, cy, cw, ch, radius=8, alpha=0.96, border_bgr=accent, accent_side="left", accent_bgr=accent)
            if p_card > 0.55:
                ta = int(255 * clamp01((p_card - 0.55) / 0.35))
                ctx.fonts.draw_text(ctx.draw, (cx + 14, cy + 10), title, "SpaceGrotesk", 15, bgr_to_rgba(ctx.theme.text, ta), weight=700, tracking=0.6)
                ctx.fonts.draw_text(ctx.draw, (cx + cw - 12, cy + 12), badge, "BarlowCondensed-Bold", 12, bgr_to_rgba(ctx.theme.muted, int(ta * 0.94)), align="right", tracking=0.8)
                ctx.fonts.draw_text(ctx.draw, (cx + 14, cy + 34), metric, "JetBrainsMono", 17, bgr_to_rgba(accent, ta), weight=700)


class KineticHeroStat:
    """Component 9: Large Typographic Stat Card + Animated Highlighter Brush."""

    def render(
        self,
        ctx: RenderContext,
        x: int,
        y: int,
        w: int,
        h: int,
        kicker: str,
        target_val: float,
        prefix: str,
        suffix: str,
        decimals: int,
        caption: str,
        delta_pill: str,
        progress: float,
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ):
        accent = accent_bgr if accent_bgr is not None else ctx.theme.primary
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="left", accent_bgr=accent)
        p = ease_out_expo(clamp01(progress))
        val = target_val * p
        val_str = f"{prefix}{val:,.{decimals}f}{suffix}" if decimals > 0 else f"{prefix}{int(round(val)):,}{suffix}"

        kw, _ = ctx.fonts.measure(kicker, "JetBrainsMono", 12, weight=700, tracking=1.2)
        hw = int((kw + 14) * ease_out_expo(stagger(progress, 0.15, 0.45)))
        if hw > 4:
            cv2.rectangle(ctx.frame, (x + 22, y + 24), (x + 22 + hw, y + 40), mix_bgr(ctx.theme.bg_elevated, ctx.theme.tertiary, 0.38 if ctx.theme.is_light else 0.30), -1)
        ctx.fonts.draw_text(ctx.draw, (x + 26, y + 22), kicker, "JetBrainsMono", 12, bgr_to_rgba(ctx.theme.text, 240), weight=700, tracking=1.2)

        dw, _ = ctx.fonts.measure(delta_pill, "BarlowCondensed-Bold", 15, tracking=0.8)
        ctx.draw.rounded_rectangle([x + w - dw - 36, y + 18, x + w - 18, y + 44], radius=5, fill=bgr_to_rgba(accent, 38), outline=bgr_to_rgba(accent, 180), width=1)
        ctx.fonts.draw_text(ctx.draw, (x + w - 27, y + 22), delta_pill, "BarlowCondensed-Bold", 15, bgr_to_rgba(accent, 255), align="right", tracking=0.8)

        ctx.fonts.draw_text(ctx.draw, (x + 24, y + 52), val_str, "Anton", 68, bgr_to_rgba(ctx.theme.text, 255), tracking=1.0)
        ctx.fonts.draw_wrapped(ctx.draw, (x + 24, y + 142), caption, "PlusJakartaSans", 15, w - 48, bgr_to_rgba(ctx.theme.muted, 245), line_height=1.35, max_lines=3)


class NewspaperHighlightCard:
    """Component 10: Dispatch Newsprint Card + Animated Marker Highlight."""

    def render(
        self,
        ctx: RenderContext,
        x: int,
        y: int,
        w: int,
        h: int,
        masthead: str,
        headline: str,
        lines: List[str],
        highlight_idx: int,
        progress: float,
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ):
        accent = accent_bgr if accent_bgr is not None else ctx.theme.tertiary
        paper_col = hex_to_bgr("#FDF9F0") if ctx.theme.is_light else ctx.theme.bg_elevated
        draw_editorial_card(ctx, x, y, w, h, radius=8, fill_bgr=paper_col, alpha=0.98, accent_side="top", accent_bgr=accent, crop_marks=True)

        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 16), masthead, "IBMPlexMono", 12, bgr_to_rgba(ctx.theme.primary, 245), tracking=1.3)
        hsz = ctx.fonts.fit_size(headline, "PlayfairDisplay", 23, w - 44, min_size=16, weight=700)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 36), headline, "PlayfairDisplay", hsz, bgr_to_rgba(ctx.theme.text, 255), weight=700)
        cv2.line(ctx.frame, (x + 22, y + 72), (x + w - 22, y + 72), ctx.theme.border, 1)

        hp = ease_out_expo(stagger(progress, 0.22, 0.55))
        body_y = y + 86
        step = max(24, (h - 100) // max(1, len(lines)))
        for idx, raw_ln in enumerate(lines):
            ly = body_y + idx * step
            if ly > y + h - 24:
                break
            fsz = ctx.fonts.fit_size(raw_ln, "SpecialElite", 14, w - 48, min_size=10)
            if idx == highlight_idx and hp > 0.02:
                tw, _ = ctx.fonts.measure(raw_ln, "SpecialElite", fsz)
                hw = int(min(w - 44, tw + 10) * hp)
                cv2.rectangle(ctx.frame, (x + 19, ly - 2), (x + 19 + hw, ly + 19), mix_bgr(paper_col, accent, 0.42 if ctx.theme.is_light else 0.34), -1)
            ctx.fonts.draw_text(ctx.draw, (x + 22, ly), raw_ln, "SpecialElite", fsz, bgr_to_rgba(ctx.theme.text, 240))


class QuotePullCard:
    """Component 11: Editorial Pull-Quote with Large Serif Mark & Attribution."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, quote: str, attribution: str, progress: float):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="left", accent_bgr=ctx.theme.secondary)
        p = ease_out_expo(clamp01(progress))
        ctx.fonts.draw_text(ctx.draw, (x + 24, y + 10), "“", "PlayfairDisplay", 64, bgr_to_rgba(ctx.theme.primary, 180))
        ctx.fonts.draw_wrapped(ctx.draw, (x + 30, y + 54), quote, "InstrumentSerif-Italic", 25, w - 60, bgr_to_rgba(ctx.theme.text, int(255 * min(1.0, p * 1.4))), line_height=1.28, max_lines=4)
        cv2.line(ctx.frame, (x + 30, y + h - 42), (x + 120, y + h - 42), ctx.theme.primary, 2)
        ctx.fonts.draw_text(ctx.draw, (x + 134, y + h - 48), attribution, "JetBrainsMono", 12, bgr_to_rgba(ctx.theme.muted, 240), tracking=1.0)


class DonutBreakdownRing:
    """Component 12: Multi-Segment Composition Donut Ring + Legend."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, title: str, segments: List[Tuple[str, float, Tuple[int, int, int]]], center_num: str, center_sub: str, progress: float):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="top", accent_bgr=ctx.theme.secondary)
        ctx.fonts.draw_text(ctx.draw, (x + 20, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        p = ease_out_expo(clamp01(progress))
        total = max(1e-5, sum(s[1] for s in segments))
        rad = min(int((h - 72) * 0.44), int(w * 0.20))
        cx, cy = x + 36 + rad, y + 48 + (h - 60) // 2
        thick = max(14, int(rad * 0.34))

        cv2.circle(ctx.frame, (cx, cy), rad, ctx.theme.grid, thick, cv2.LINE_AA)
        cur_ang = -90.0
        for _, val, col in segments:
            sweep = (val / total) * 360.0 * p
            if sweep > 1.5:
                cv2.ellipse(ctx.frame, (cx, cy), (rad, rad), 0, cur_ang, cur_ang + max(1.0, sweep - 3.0), col, thick, cv2.LINE_AA)
            cur_ang += sweep

        ctx.fonts.draw_text(ctx.draw, (cx, cy - 6), center_num, "BebasNeue", 28, bgr_to_rgba(ctx.theme.text, 255), align="center", anchor_y="middle")
        ctx.fonts.draw_text(ctx.draw, (cx, cy + 16), center_sub, "JetBrainsMono", 10, bgr_to_rgba(ctx.theme.muted, 230), align="center", anchor_y="middle")

        lx = cx + rad + 38
        row_h = max(24, (h - 74) // max(1, len(segments)))
        for idx, (lbl, val, col) in enumerate(segments):
            ry = y + 54 + idx * row_h
            cv2.rectangle(ctx.frame, (lx, ry + 3), (lx + 12, ry + 15), col, -1)
            ctx.fonts.draw_text(ctx.draw, (lx + 20, ry), lbl, "PlusJakartaSans", 14, bgr_to_rgba(ctx.theme.text, 240), weight=600)
            ctx.fonts.draw_text(ctx.draw, (x + w - 22, ry), f"{int(round(val / total * 100))}%", "JetBrainsMono", 14, bgr_to_rgba(ctx.theme.text, 255), align="right", weight=700)


class WaffleGridMatrix:
    """Component 13: 10x10 Unit Matrix (100 Squares) + Big Percentage."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, title: str, pct_filled: float, caption: str, progress: float, accent_bgr: Optional[Tuple[int, int, int]] = None):
        accent = accent_bgr if accent_bgr is not None else ctx.theme.primary
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="left", accent_bgr=accent)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        p = ease_out_expo(clamp01(progress))
        target_cells = int(round(clamp01(pct_filled) * 100 * p))
        grid_sz = min(h - 64, 165)
        cell = max(8, (grid_sz - 9 * 3) // 10)
        gap = 3
        gx0, gy0 = x + 24, y + 48
        for idx in range(100):
            r, c = 9 - (idx // 10), idx % 10
            cx1, cy1 = gx0 + c * (cell + gap), gy0 + r * (cell + gap)
            cv2.rectangle(ctx.frame, (cx1, cy1), (cx1 + cell, cy1 + cell), accent if idx < target_cells else ctx.theme.grid, -1)

        tx = gx0 + 10 * (cell + gap) + 28
        ctx.fonts.draw_text(ctx.draw, (tx, y + 44), f"{int(round(pct_filled * 100 * p))}%", "Anton", 58, bgr_to_rgba(accent, 255))
        ctx.fonts.draw_wrapped(ctx.draw, (tx, y + 118), caption, "PlusJakartaSans", 15, max(120, x + w - tx - 24), bgr_to_rgba(ctx.theme.muted, 245), line_height=1.35, max_lines=3)


class KineticAreaChart:
    """Component 14: Spline Area Chart + Threshold Line + Tracking Badge."""

    def render(
        self,
        ctx: RenderContext,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        x_labels: List[str],
        values: List[float],
        progress: float,
        unit_prefix: str = "",
        unit_suffix: str = "",
        threshold: Optional[float] = None,
        threshold_label: str = "CRISIS THRESHOLD",
        accent_bgr: Optional[Tuple[int, int, int]] = None,
    ):
        accent = accent_bgr if accent_bgr is not None else ctx.theme.primary
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="top", accent_bgr=accent)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        gx1, gy1, gx2, gy2 = x + 72, y + 54, x + w - 28, y + h - 38
        gw, gh = gx2 - gx1, gy2 - gy1
        if gw <= 30 or gh <= 30 or len(values) < 2:
            return
        v_max = max(max(values), threshold or 0.0) * 1.15

        for step in range(4):
            gy = int(gy1 + (gh * step / 3.0))
            cv2.line(ctx.frame, (gx1, gy), (gx2, gy), ctx.theme.grid, 1)
            ctx.fonts.draw_text(ctx.draw, (gx1 - 10, gy), f"{int(v_max * (1.0 - step / 3.0)):,}", "JetBrainsMono", 11, bgr_to_rgba(ctx.theme.muted, 220), align="right", anchor_y="middle")

        if threshold is not None:
            ty = int(gy2 - (threshold / v_max) * gh)
            for dx in range(gx1, gx2, 14):
                cv2.line(ctx.frame, (dx, ty), (min(gx2, dx + 7), ty), ctx.theme.secondary, 1)
            ctx.fonts.draw_text(ctx.draw, (gx2 - 4, ty - 16), threshold_label, "BarlowCondensed-Bold", 13, bgr_to_rgba(ctx.theme.secondary, 240), align="right", tracking=0.9)

        pts = [(gx1 + (i / (len(values) - 1)) * gw, gy2 - (val / max(1e-5, v_max)) * gh) for i, val in enumerate(values)]
        spline = catmull_rom_spline(pts, 18)
        sub = spline[:max(2, int(len(spline) * ease_out_expo(clamp01(progress))))]

        poly_rel = (np.vstack([sub, [[sub[-1, 0], gy2], [sub[0, 0], gy2]]]) - np.array([[gx1, gy1]])).astype(np.int32)
        mask = np.zeros((gh + 2, gw + 2), dtype=np.uint8)
        cv2.fillPoly(mask, [poly_rel], 255)
        alpha_map = (mask[:, :, None].astype(np.float32) / 255.0) * np.linspace(0.32, 0.03, gh + 2, dtype=np.float32)[:, None, None]
        roi = ctx.frame[gy1:gy2 + 2, gx1:gx2 + 2].astype(np.float32)
        ctx.frame[gy1:gy2 + 2, gx1:gx2 + 2] = np.clip(roi * (1.0 - alpha_map) + np.array(accent, dtype=np.float32)[None, None, :] * alpha_map, 0, 255).astype(np.uint8)

        cv2.polylines(ctx.frame, [sub.astype(np.int32)], False, accent, 3, cv2.LINE_AA)
        hx, hy = int(sub[-1, 0]), int(sub[-1, 1])
        cv2.line(ctx.frame, (hx, hy), (hx, gy2), ctx.theme.muted, 1)
        cv2.circle(ctx.frame, (hx, hy), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(ctx.frame, (hx, hy), 4, accent, -1, cv2.LINE_AA)

        cur_val = v_max * ((gy2 - sub[-1, 1]) / gh)
        txt = f"{unit_prefix}{cur_val:,.0f}{unit_suffix}"
        tx, ty = min(gx2 - 96, max(gx1, hx - 44)), max(gy1, hy - 32)
        ctx.draw.rounded_rectangle([tx, ty, tx + 92, ty + 24], radius=4, fill=bgr_to_rgba(ctx.theme.bg_elevated, 245), outline=bgr_to_rgba(accent, 235), width=1)
        ctx.fonts.draw_text(ctx.draw, (tx + 46, ty + 12), txt, "JetBrainsMono", 13, bgr_to_rgba(ctx.theme.text, 255), align="center", anchor_y="middle", weight=700)

        for i, lbl in enumerate(x_labels):
            ctx.fonts.draw_text(ctx.draw, (gx1 + (i / max(1, len(x_labels) - 1)) * gw, gy2 + 10), lbl, "JetBrainsMono", 11, bgr_to_rgba(ctx.theme.muted, 230), align="center")


class AnimatedBarRaceHUD:
    """Component 15: Smooth Vertical Rank-Swapping Comparative Flow Chart."""

    def render(
        self,
        ctx: RenderContext,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        items_t0: List[Tuple[str, float, Tuple[int, int, int]]],
        items_t1: List[Tuple[str, float, Tuple[int, int, int]]],
        blend_t: float,
        year_label: str,
        unit: str = "",
    ):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="left", accent_bgr=ctx.theme.primary)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)
        ctx.fonts.draw_text(ctx.draw, (x + w - 22, y + 10), year_label, "BebasNeue", 28, bgr_to_rgba(ctx.theme.primary, 255), align="right")

        p = ease_in_out_cubic(clamp01(blend_t))
        ranked0 = [r[0] for r in sorted(items_t0, key=lambda r: r[1], reverse=True)]
        ranked1 = [r[0] for r in sorted(items_t1, key=lambda r: r[1], reverse=True)]
        map0 = {name: (val, col) for name, val, col in items_t0}

        rows = []
        for name, v1, col in items_t1:
            v0 = map0.get(name, (v1 * 0.5, col))[0]
            val = v0 + (v1 - v0) * p
            r0 = ranked0.index(name) if name in ranked0 else ranked1.index(name)
            r1 = ranked1.index(name)
            rows.append((r0 + (r1 - r0) * p, name, val, col))
        rows.sort(key=lambda r: r[0])

        max_v = max(1e-5, max(r[2] for r in rows))
        n = min(6, len(rows))
        row_h, bar_x0, bar_max_w = (h - 68) / max(1, n), x + 168, max(80, w - 270)
        for rank_y, name, val, col in rows[:n]:
            ry, bh = int(y + 54 + rank_y * row_h), max(16, int(row_h * 0.54))
            ctx.fonts.draw_text(ctx.draw, (x + 22, ry + bh // 2), name, "BarlowCondensed-Bold", 16, bgr_to_rgba(ctx.theme.text, 245), anchor_y="middle", tracking=0.7)
            bw = max(6, int((val / max_v) * bar_max_w))
            cv2.rectangle(ctx.frame, (bar_x0, ry), (bar_x0 + bar_max_w, ry + bh), ctx.theme.grid, -1)
            cv2.rectangle(ctx.frame, (bar_x0, ry), (bar_x0 + bw, ry + bh), col, -1)
            ctx.fonts.draw_text(ctx.draw, (bar_x0 + bw + 10, ry + bh // 2), f"{val:,.0f}{unit}", "JetBrainsMono", 14, bgr_to_rgba(ctx.theme.text, 255), anchor_y="middle", weight=700)


class TimelineScrubberHUD:
    """Component 16: Collision-Free Historical Milestone Scrubber with Dedicated Year Gutter."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, milestones: List[Tuple[str, str]], progress: float, t_s: float):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side=None)
        rx1, rx2, ry = x + 76, x + w - 185, y + int(h * 0.52)
        cv2.line(ctx.frame, (rx1, ry), (rx2, ry), ctx.theme.grid, 4, cv2.LINE_AA)
        p = clamp01(progress)
        px = int(rx1 + (rx2 - rx1) * p)
        cv2.line(ctx.frame, (rx1, ry), (px, ry), ctx.theme.primary, 4, cv2.LINE_AA)

        n = len(milestones)
        active_idx = min(n - 1, int(p * (n - 0.001)))
        for i, (yr, desc) in enumerate(milestones):
            nx = int(rx1 + (rx2 - rx1) * (i / max(1, n - 1)))
            reached = p >= (i / max(1, n - 1)) - 0.01
            col = ctx.theme.primary if reached else ctx.theme.muted
            cv2.circle(ctx.frame, (nx, ry), 7 if i == active_idx else 5, col, -1, cv2.LINE_AA)
            if i == active_idx:
                cv2.circle(ctx.frame, (nx, ry), int(9 + ((t_s * 1.4) % 1.0) * 8), ctx.theme.primary, 1, cv2.LINE_AA)
            desc_col = ctx.theme.text if i == active_idx else ctx.theme.muted
            ctx.fonts.draw_text(ctx.draw, (nx, ry - 34), desc, "BarlowCondensed-Bold", 14, bgr_to_rgba(desc_col, 245), align="center", tracking=0.6)
            ctx.fonts.draw_text(ctx.draw, (nx, ry + 22), yr, "JetBrainsMono", 13, bgr_to_rgba(col, 250), align="center", weight=700)

        cv2.line(ctx.frame, (rx2 + 34, y + 20), (rx2 + 34, y + h - 20), ctx.theme.border, 1)
        ctx.fonts.draw_text(ctx.draw, (x + w - 26, y + h // 2), milestones[active_idx][0], "BebasNeue", 48, bgr_to_rgba(ctx.theme.primary, 255), align="right", anchor_y="middle")


class FactionBalanceHUD:
    """Component 17: Clean Split Mode-Share Comparison Bar."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, title: str, left_label: str, right_label: str, left_pct: float, delta_txt: str):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side=None)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 14), title, "SpaceGrotesk", 15, bgr_to_rgba(ctx.theme.muted, 245), weight=700, tracking=1.0)
        ctx.fonts.draw_text(ctx.draw, (x + w - 22, y + 14), delta_txt, "JetBrainsMono", 14, bgr_to_rgba(ctx.theme.primary, 255), align="right", weight=700)

        lp = clamp01(left_pct)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 48), f"{left_label}  {lp * 100:.0f}%", "BarlowCondensed-Bold", 22, bgr_to_rgba(ctx.theme.tertiary, 255))
        ctx.fonts.draw_text(ctx.draw, (x + w - 22, y + 48), f"{(1.0 - lp) * 100:.0f}%  {right_label}", "BarlowCondensed-Bold", 22, bgr_to_rgba(ctx.theme.primary, 255), align="right")

        bx1, by1, bx2, by2 = x + 22, y + h - 42, x + w - 22, y + h - 20
        split_x = int(bx1 + (bx2 - bx1) * lp)
        cv2.rectangle(ctx.frame, (bx1, by1), (split_x - 2, by2), ctx.theme.tertiary, -1)
        cv2.rectangle(ctx.frame, (split_x + 2, by1), (bx2, by2), ctx.theme.primary, -1)
        cv2.line(ctx.frame, (split_x, by1 - 6), (split_x, by2 + 6), ctx.theme.text, 3)


class MaritimeAISScope:
    """Component 18: Clean Nautical AIS Transponder Tracking Scope."""

    def __init__(self, cx: int, cy: int, radius: int):
        self.cx, self.cy, self.radius = cx, cy, radius
        sz = radius * 2 + 4
        yy, xx = np.mgrid[0:sz, 0:sz]
        dx, dy = xx - (sz * 0.5), yy - (sz * 0.5)
        self._ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
        self._in_disc = np.hypot(dx, dy) <= radius

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, t_s: float, blips: List[dict], title: str = "AIS MARITIME TRANSPONDER SCOPE"):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="top", accent_bgr=ctx.theme.tertiary)
        ctx.fonts.draw_text(ctx.draw, (x + 20, y + 14), title, "SpaceGrotesk", 15, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        r, cx, cy = self.radius, self.cx, self.cy
        x1, y1, x2, y2 = max(0, cx - r - 2), max(0, cy - r - 2), min(ctx.w, cx + r + 2), min(ctx.h, cy + r + 2)
        cv2.circle(ctx.frame, (cx, cy), r, ctx.theme.ocean, -1, cv2.LINE_AA)
        for frac in (0.33, 0.66, 1.0):
            cv2.circle(ctx.frame, (cx, cy), int(r * frac), ctx.theme.border, 1, cv2.LINE_AA)
        cv2.line(ctx.frame, (cx - r, cy), (cx + r, cy), ctx.theme.border, 1)
        cv2.line(ctx.frame, (cx, cy - r), (cx, cy + r), ctx.theme.border, 1)

        sweep_deg = (t_s * 78.0) % 360.0
        diff = (sweep_deg - self._ang) % 360.0
        intensity = np.where((diff < 58.0) & self._in_disc, np.maximum(0.0, 1.0 - diff / 58.0) ** 2.2, 0.0).astype(np.float32)
        roi = ctx.frame[y1:y2, x1:x2]
        ih, iw = roi.shape[:2]
        ctx.frame[y1:y2, x1:x2] = np.clip(roi.astype(np.float32) + np.array(ctx.theme.tertiary, dtype=np.float32)[None, None, :] * (intensity[:ih, :iw, None] * 0.35), 0, 255).astype(np.uint8)

        sx = int(cx + r * math.cos(math.radians(sweep_deg)))
        sy = int(cy + r * math.sin(math.radians(sweep_deg)))
        cv2.line(ctx.frame, (cx, cy), (sx, sy), ctx.theme.tertiary, 2, cv2.LINE_AA)

        for b in blips:
            ba = b["angle"] % 360.0
            br = b["dist"] * (r - 18)
            bx = int(cx + br * math.cos(math.radians(ba)))
            by = int(cy + br * math.sin(math.radians(ba)))
            flare = math.exp(-((sweep_deg - ba) % 360.0) / 70.0)
            bcol = b.get("color", ctx.theme.secondary)
            cv2.circle(ctx.frame, (bx, by), 5, bcol, -1, cv2.LINE_AA)
            if flare > 0.35:
                cv2.circle(ctx.frame, (bx, by), 11, bcol, 1, cv2.LINE_AA)
            ctx.fonts.draw_text(ctx.draw, (bx + 13, by), b["label"], "JetBrainsMono", 12, (245, 240, 232, int(255 * min(1.0, 0.62 + 0.38 * flare))), anchor_y="middle", weight=700)
        cv2.circle(ctx.frame, (cx, cy), r, ctx.theme.border, 2, cv2.LINE_AA)


class ProfileFactCard:
    """Component 19: Documentary Subject Profile + Redaction Strip + Metric Meters."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, classification: str, name: str, alias: str, summary: str, metrics: List[Tuple[str, float]], progress: float, accent_bgr: Optional[Tuple[int, int, int]] = None):
        accent = accent_bgr if accent_bgr is not None else ctx.theme.secondary
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="left", accent_bgr=accent, crop_marks=True)

        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 18), classification, "JetBrainsMono", 12, bgr_to_rgba(accent, 255), weight=700, tracking=1.2)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 40), name, "SpaceGrotesk", 22, bgr_to_rgba(ctx.theme.text, 255), weight=700)
        ctx.fonts.draw_text(ctx.draw, (x + 22, y + 70), alias, "InstrumentSerif-Italic", 20, bgr_to_rgba(ctx.theme.primary, 255))

        redact_p = 1.0 - ease_out_expo(stagger(progress, 0.25, 0.45))
        if redact_p > 0.02:
            rw = int(310 * redact_p)
            cv2.rectangle(ctx.frame, (x + 22 + (310 - rw), y + 71), (x + 332, y + 95), (26, 28, 32), -1)

        ctx.fonts.draw_wrapped(ctx.draw, (x + 22, y + 106), summary, "PlusJakartaSans", 15, w - 44, bgr_to_rgba(ctx.theme.muted, 245), line_height=1.36, max_lines=3)

        bar_w = w - 44
        base_y = y + h - 148
        for idx, (lbl, val) in enumerate(metrics[:3]):
            ry = base_y + idx * 44
            fill_p = ease_out_expo(stagger(progress, 0.25 + idx * 0.1, 0.5)) * val
            ctx.fonts.draw_text(ctx.draw, (x + 22, ry), lbl, "BarlowCondensed-Bold", 14, bgr_to_rgba(ctx.theme.text, 235), tracking=0.9)
            ctx.fonts.draw_text(ctx.draw, (x + 22 + bar_w, ry), f"{int(fill_p * 100)}%", "JetBrainsMono", 14, bgr_to_rgba(ctx.theme.text, 255), align="right", weight=700)
            cv2.rectangle(ctx.frame, (x + 22, ry + 22), (x + 22 + bar_w, ry + 30), ctx.theme.grid, -1)
            fw = int(bar_w * clamp01(fill_p))
            if fw > 2:
                cv2.rectangle(ctx.frame, (x + 22, ry + 22), (x + 22 + fw, ry + 30), accent if val > 0.8 else ctx.theme.tertiary, -1)


class SankeyFlowCard:
    """Component 20: Curved Multi-Branch Sankey Flow Ribbon Diagram."""

    def render(self, ctx: RenderContext, x: int, y: int, w: int, h: int, title: str, left_nodes: List[Tuple[str, float, Tuple[int, int, int]]], right_nodes: List[Tuple[str, float, Tuple[int, int, int]]], links: List[Tuple[int, int, float]], progress: float):
        draw_editorial_card(ctx, x, y, w, h, radius=10, alpha=0.96, accent_side="top", accent_bgr=ctx.theme.secondary)
        ctx.fonts.draw_text(ctx.draw, (x + 20, y + 14), title, "SpaceGrotesk", 16, bgr_to_rgba(ctx.theme.text, 255), weight=700, tracking=1.0)

        p = ease_out_expo(clamp01(progress))
        lx, rx = x + 150, x + w - 150
        y_top, y_bot = y + 54, y + h - 22
        avail_h = y_bot - y_top

        def _layout(nodes):
            tot = max(1e-5, sum(v for _, v, _ in nodes))
            gap = 10
            usable = avail_h - gap * max(0, len(nodes) - 1)
            pos = []
            cy = y_top
            for nm, val, col in nodes:
                nh = max(14, int(usable * (val / tot)))
                pos.append((nm, val, col, cy, cy + nh))
                cy += nh + gap
            return pos

        L_pos = _layout(left_nodes)
        R_pos = _layout(right_nodes)
        l_off = [p0[3] for p0 in L_pos]
        r_off = [p0[3] for p0 in R_pos]
        l_tot = [max(1e-5, p0[1]) for p0 in L_pos]
        r_tot = [max(1e-5, p0[1]) for p0 in R_pos]

        for li, ri, flow_v in links:
            lh = (L_pos[li][4] - L_pos[li][3]) * (flow_v / l_tot[li])
            rh = (R_pos[ri][4] - R_pos[ri][3]) * (flow_v / r_tot[ri])
            sy0, sy1 = l_off[li], l_off[li] + lh
            ty0, ty1 = r_off[ri], r_off[ri] + rh
            l_off[li] += lh
            r_off[ri] += rh
            col = L_pos[li][2]
            top_pts, bot_pts = [], []
            steps = max(4, int(28 * p))
            for s in range(steps + 1):
                u = (s / 28.0)
                t_e = u * u * (3 - 2 * u)
                px = lx + (rx - lx) * u
                top_pts.append((px, sy0 + (ty0 - sy0) * t_e))
                bot_pts.append((px, sy1 + (ty1 - sy1) * t_e))
            poly = np.array(top_pts + bot_pts[::-1], dtype=np.int32)
            ribbon_col = mix_bgr(ctx.theme.bg_elevated, col, 0.55)
            cv2.fillPoly(ctx.frame, [poly], ribbon_col, cv2.LINE_AA)
            cv2.polylines(ctx.frame, [np.array(top_pts, dtype=np.int32)], False, col, 1, cv2.LINE_AA)

        for nm, val, col, y0, y1 in L_pos:
            cv2.rectangle(ctx.frame, (lx - 12, int(y0)), (lx, int(y1)), col, -1)
            ctx.fonts.draw_text(ctx.draw, (lx - 18, (y0 + y1) * 0.5), f"{nm} ({int(val)}%)", "BarlowCondensed-Bold", 14, bgr_to_rgba(ctx.theme.text, 245), align="right", anchor_y="middle")
        for nm, val, col, y0, y1 in R_pos:
            cv2.rectangle(ctx.frame, (rx, int(y0)), (rx + 12, int(y1)), col, -1)
            ctx.fonts.draw_text(ctx.draw, (rx + 18, (y0 + y1) * 0.5), f"{nm} ({int(val)}%)", "BarlowCondensed-Bold", 14, bgr_to_rgba(ctx.theme.text, 245), align="left", anchor_y="middle")


class HandwrittenNoteAnnotation:
    """Component 21: Cartographer Hand-Drawn Annotation (Caveat Font + Bezier Ink Arrow)."""

    def render(
        self,
        ctx: RenderContext,
        text_xy: Tuple[int, int],
        target_xy: Tuple[int, int],
        text: str,
        progress: float,
        color_bgr: Optional[Tuple[int, int, int]] = None,
        curve_bend: float = -36.0,
    ):
        p = ease_out_expo(clamp01(progress))
        if p <= 0.05:
            return
        col = color_bgr if color_bgr is not None else ctx.theme.primary
        sh = (248, 244, 236, 210) if ctx.theme.is_light else (14, 18, 24, 210)
        ctx.fonts.draw_text(
            ctx.draw, text_xy, text, "Caveat", 28,
            bgr_to_rgba(col, int(255 * min(1.0, p * 1.4))),
            weight=700, anchor_y="middle", shadow_rgba=sh, shadow_offset=(1, 2),
        )

        tw, _ = ctx.fonts.measure(text, "Caveat", 28, weight=700)
        sx = text_xy[0] + (tw + 10 if target_xy[0] > text_xy[0] else -10)
        sy = text_xy[1] + 2
        mid = ((sx + target_xy[0]) * 0.5, (sy + target_xy[1]) * 0.5 + curve_bend)
        pts = [
            ((1 - u) ** 2 * sx + 2 * (1 - u) * u * mid[0] + u ** 2 * target_xy[0],
             (1 - u) ** 2 * sy + 2 * (1 - u) * u * mid[1] + u ** 2 * target_xy[1])
            for u in (s / 28.0 for s in range(max(2, int(28 * p)) + 1))
        ]
        cv2.polylines(ctx.frame, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
        if p > 0.82 and len(pts) >= 2:
            ang = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
            p1 = (int(pts[-1][0] - 11 * math.cos(ang - 0.5)), int(pts[-1][1] - 11 * math.sin(ang - 0.5)))
            p2 = (int(pts[-1][0] - 11 * math.cos(ang + 0.5)), int(pts[-1][1] - 11 * math.sin(ang + 0.5)))
            cv2.polylines(ctx.frame, [np.array([p1, (int(pts[-1][0]), int(pts[-1][1])), p2], dtype=np.int32)], False, col, 2, cv2.LINE_AA)


class DocumentaryHeaderHUD:
    """Component 22: Masked Title + Kicker Pill + Chapter Progress and Source Footer."""

    def render_header(self, ctx: RenderContext, kicker: str, headline: str, accent_word: str, progress: float, y_top: int = 38):
        p_k = ease_out_expo(stagger(progress, 0.0, 0.45))
        p_h = ease_out_expo(stagger(progress, 0.08, 0.55))

        kw, _ = ctx.fonts.measure(kicker, "JetBrainsMono", 12, weight=700, tracking=1.3)
        if p_k > 0.05:
            ctx.draw.rounded_rectangle([64, y_top, 88 + kw, y_top + 26], radius=4, fill=bgr_to_rgba(ctx.theme.primary, 220))
            ctx.fonts.draw_text(ctx.draw, (76, y_top + 13), kicker, "JetBrainsMono", 12, (255, 252, 246, 255), weight=700, tracking=1.3, anchor_y="middle")

        if p_h > 0.02:
            w1, _ = ctx.fonts.draw_masked_reveal(ctx.txt_img, (64, y_top + 36), headline + " ", "PlayfairDisplay", 46, bgr_to_rgba(ctx.theme.text, 255), p_h, weight=700)
            ctx.fonts.draw_masked_reveal(ctx.txt_img, (64 + w1, y_top + 34), accent_word, "InstrumentSerif-Italic", 50, bgr_to_rgba(ctx.theme.primary, 255), stagger(progress, 0.14, 0.55))

        rule_w = int((ctx.w - 128) * ease_out_expo(stagger(progress, 0.1, 0.5)))
        cv2.line(ctx.frame, (64, y_top + 102), (64 + rule_w, y_top + 102), ctx.theme.border, 1)

    def render_footer(self, ctx: RenderContext, scene_idx: int, total_scenes: int, chapter_name: str, source_note: str):
        fy = ctx.h - 32
        cv2.line(ctx.frame, (64, fy - 14), (ctx.w - 64, fy - 14), ctx.theme.border, 1)
        for i in range(total_scenes):
            dx = 72 + i * 22
            if i == scene_idx:
                cv2.rectangle(ctx.frame, (dx - 6, fy - 4), (dx + 8, fy + 4), ctx.theme.primary, -1)
            else:
                cv2.circle(ctx.frame, (dx, fy), 4, ctx.theme.border if i > scene_idx else ctx.theme.muted, -1, cv2.LINE_AA)
        ctx.fonts.draw_text(ctx.draw, (72 + total_scenes * 22 + 10, fy), f"0{scene_idx + 1} / 0{total_scenes}   •   {chapter_name}", "JetBrainsMono", 12, bgr_to_rgba(ctx.theme.text, 225), anchor_y="middle", weight=700, tracking=1.0)
        ctx.fonts.draw_text(ctx.draw, (ctx.w - 64, fy), source_note, "IBMPlexMono", 11, bgr_to_rgba(ctx.theme.muted, 225), align="right", anchor_y="middle", tracking=0.8)


# ==============================================================================
# 8. SCENE DIRECTOR + KEYFRAME / STORYBOARD / VIDEO EXPORTER
# ==============================================================================
SCENE_DEFS = [
    ("VOX_ATLAS", 0, "TRANSATLANTIC SHADOW ARTERIES", "SOURCES: UNODC, MARINE TRAFFIC, EUROPOL"),
    ("HARRIS_CARTOGRAPHY", 1, "THE CARIBBEAN BOTTLENECK", "SOURCES: DEA MARITIME, USGS SRTM"),
    ("ECONOMIST_DATA", 2, "SHIFTING BORDER TELEMETRY", "SOURCES: UNHCR, FRONTEX, IOM PORTWATCH"),
    ("NYT_INVESTIGATION", 3, "THE RED SEA DETOUR", "SOURCES: IMF PORTWATCH, SUEZ CANAL AUTHORITY"),
    ("VOX_ATLAS", 4, "PORT HUB NETWORK TOPOLOGY", "SOURCES: LLOYD'S LIST, EUROSTAT MARITIME"),
    ("HARRIS_CARTOGRAPHY", 5, "GLOBAL CHOKEPOINT CONVERGENCE", "SOURCES: EIA MARITIME CHOKEPOINTS, AIS"),
]


class DocumentaryStudio:
    """Documentary Motion Asset Studio supporting keyframes, storyboards, BGRA overlays & MP4."""

    def __init__(self, width: int = 1920, height: int = 1080, auto_download: bool = True):
        self.W, self.H = width, height
        self.fonts = FontEngine(font_dir="./assets/fonts", auto_download=auto_download)
        get_world_countries(geo_dir="./assets/geo", auto_download=auto_download)

        self.globe_atlantic = Globe3DNavigator(cx=585, cy=565, radius=335, theme=THEMES["VOX_ATLAS"])
        self.globe_choke = Globe3DNavigator(cx=535, cy=570, radius=340, theme=THEMES["HARRIS_CARTOGRAPHY"])
        self.carib_map = TopographicZoomMap(
            64, 165, 1140, 610, lon_bounds=(-95, -58), lat_bounds=(2, 30),
            theme=THEMES["HARRIS_CARTOGRAPHY"],
            highlight_isos={
                "COL": THEMES["HARRIS_CARTOGRAPHY"].secondary,
                "MEX": THEMES["HARRIS_CARTOGRAPHY"].primary,
                "PAN": THEMES["HARRIS_CARTOGRAPHY"].tertiary,
            },
            sea_labels=[(-75.5, 15.8, "CARIBBEAN SEA"), (-89.5, 25.0, "GULF OF MEXICO")],
        )
        self.choropleth = ChoroplethHeatmapMap(64, 165, 886, 410, lon_bounds=(-18, 48), lat_bounds=(14, 58), theme=THEMES["ECONOMIST_DATA"])
        self.split_map = SplitComparisonMap(64, 165, 1040, 640, lon_bounds=(-22, 62), lat_bounds=(-36, 52), theme=THEMES["NYT_INVESTIGATION"])
        self.bubble_map = GeoBubbleFlowMap(64, 165, 1140, 838, lon_bounds=(-24, 36), lat_bounds=(10, 56), theme=THEMES["VOX_ATLAS"])
        self.inset_atl = InsetLocatorMinimap(64, 845, 224, 130, THEMES["VOX_ATLAS"])
        self.inset_carib = InsetLocatorMinimap(82, 622, 210, 132, THEMES["HARRIS_CARTOGRAPHY"])
        self.ais_scope = MaritimeAISScope(cx=1544, cy=382, radius=146)

        self.pin = CalloutPinHUD()
        self.hero_stat = KineticHeroStat()
        self.news = NewspaperHighlightCard()
        self.quote = QuotePullCard()
        self.donut = DonutBreakdownRing()
        self.waffle = WaffleGridMatrix()
        self.area = KineticAreaChart()
        self.bars = AnimatedBarRaceHUD()
        self.timeline = TimelineScrubberHUD()
        self.faction = FactionBalanceHUD()
        self.profile = ProfileFactCard()
        self.elev = ElevationTerrainProfile()
        self.sankey = SankeyFlowCard()
        self.hand = HandwrittenNoteAnnotation()
        self.doc_hdr = DocumentaryHeaderHUD()

        self.bgs = {k: EditorialPaperBG(width, height, THEMES[k]) for k in set(s[0] for s in SCENE_DEFS)}
        self.ctxs = {k: RenderContext(width, height, THEMES[k], self.fonts, alpha_mode=False) for k in set(s[0] for s in SCENE_DEFS)}

    def render_scene_frame(self, scene_idx: int, t_s: float, sec_per_scene: float = 4.0) -> np.ndarray:
        theme_name, sc_id, ch_title, src_note = SCENE_DEFS[scene_idx]
        th, ctx, bg = THEMES[theme_name], self.ctxs[theme_name], self.bgs[theme_name]
        prog = clamp01(t_s / max(0.5, sec_per_scene * 0.72))

        bg.render(ctx, t_s)  # Completely resets ctx.frame & ctx.txt_img, preventing any ghosting

        if sc_id == 0:
            self.doc_hdr.render_header(ctx, "CHAPTER 01  •  MARITIME LOGISTICS", "The Shadow Arteries of", "Global Trade", min(1.0, t_s * 1.4))
            nodes = self.globe_atlantic.render(
                ctx, yaw_deg=-42.0 + t_s * 8.5, pitch_deg=18.0,
                arcs=[
                    {"from": (3.88, -77.07), "to": (14.71, -17.46), "from_name": "BUENAVENTURA", "to_name": "DAKAR", "progress": prog, "color": th.primary, "alt": 0.24},
                    {"from": (14.71, -17.46), "to": (36.14, -5.45), "from_name": "DAKAR", "to_name": "ALGECIRAS", "progress": stagger(prog, 0.18, 0.82), "color": th.tertiary, "alt": 0.18},
                    {"from": (24.8, -107.4), "to": (25.76, -80.19), "from_name": "SINALOA", "to_name": "MIAMI", "progress": prog, "color": th.secondary, "alt": 0.15},
                ],
                t_s=t_s, appear=min(1.0, t_s * 1.6), zoom=1.0 + 0.04 * ease_out_cubic(prog),
            )
            for nm, d, met, bdg, col, edx, edy in [
                ("BUENAVENTURA", "SW", "64.2 TONS / YR", "ORIGIN HUB", th.primary, 48, 34),
                ("DAKAR", "SE", "STAGING BRIDGE", "WEST AFRICA", th.tertiary, 56, 44),
                ("ALGECIRAS", "NE", "€2.9B VALUATION", "PORT ENTRY", th.primary, 52, 48),
                ("SINALOA", "NW", "PACIFIC CORRIDOR", "ORIGIN", th.secondary, 44, 42),
            ]:
                if nm in nodes and nodes[nm][2] > 0.08:
                    self.pin.render(ctx, nodes[nm][0], nodes[nm][1], nm, met, bdg, d, prog, accent_bgr=col, t_s=t_s, elbow_dx=edx, elbow_dy=edy)
            self.inset_atl.render(ctx, (-110, 10), (-15, 50), "ATLANTIC CORRIDOR", t_s)
            if "BUENAVENTURA" in nodes and "DAKAR" in nodes and nodes["DAKAR"][2] > 0.1:
                self.hand.render(
                    ctx, (810, 918),
                    (int((nodes["BUENAVENTURA"][0] + nodes["DAKAR"][0]) * 0.50), int((nodes["BUENAVENTURA"][1] + nodes["DAKAR"][1]) * 0.50) + 12),
                    "Transatlantic shadow bridge", stagger(prog, 0.35, 0.5), color_bgr=th.primary, curve_bend=-28.0,
                )

            self.hero_stat.render(
                ctx, 1180, 165, 676, 232, "ILLICIT & SHADOW FREIGHT", 2.4, "$", "T", 1,
                "Estimated annual cargo value moving through layered container and semi-submersible hubs.",
                "+34% SINCE 2020", prog,
            )
            self.news.render(
                ctx, 1180, 421, 676, 305, "DISPATCH // MARITIME INTELLIGENCE DIGEST",
                "Atlantic transshipment bypassed traditional ports",
                [
                    "01. Deep-water motherships transfer cargo 400nm offshore.",
                    "02. West African staging depots feed European rail corridors.",
                    "03. Containerized clones exploit 2% customs inspection rates.",
                ], 1, prog,
            )
            self.donut.render(
                ctx, 1180, 750, 676, 250, "ROUTE SHARE BY MARITIME CORRIDOR",
                [("ATLANTIC BRIDGE", 46, th.primary), ("PACIFIC LPV", 31, th.secondary), ("MEDITERRANEAN", 15, th.tertiary), ("OVERLAND", 8, th.emerald)],
                "100%", "VOLUME", prog,
            )

        elif sc_id == 1:
            self.doc_hdr.render_header(ctx, "CHAPTER 02  •  CARTOGRAPHIC SECTOR", "Inside the Caribbean", "Bottleneck", min(1.0, t_s * 1.4))
            self.carib_map.render(
                ctx,
                hazard_zones=[{"poly": [(-79.0, 8.2), (-75.5, 10.8), (-71.8, 10.2), (-74.2, 6.2)], "color": th.secondary}],
                flow_routes=[
                    {"coords": [(-77.1, 3.9), (-80.2, 10.5), (-87.0, 21.2), (-90.5, 26.0)], "progress": prog, "color": th.primary, "width": 5},
                    {"coords": [(-75.5, 10.4), (-71.0, 18.5), (-66.1, 18.5)], "progress": prog, "color": th.tertiary, "width": 4},
                ],
                hotspots=[
                    {"lon": -77.1, "lat": 3.9, "label": "BUENAVENTURA", "phase": 0.1},
                    {"lon": -77.3, "lat": 8.5, "label": "DARIEN CHOKEPOINT", "phase": 0.5},
                    {"lon": -87.0, "lat": 21.2, "label": "YUCATÁN CHANNEL", "phase": 0.8},
                ],
                t_s=t_s, title="CARIBBEAN & DARIEN INTERDICTION SECTOR",
                cam_zoom=1.0 + 0.16 * ease_out_cubic(prog), focus_lonlat=(-79.5, 15.0), scale_km_label="400 KM",
            )
            self.inset_carib.render(ctx, (-95, -58), (2, 30), "REGIONAL FOCUS", t_s)
            dx_d, dy_d = self.carib_map.project_view(-77.3, 8.5, 1.0 + 0.16 * ease_out_cubic(prog), (-79.5, 15.0))
            self.hand.render(ctx, (130, 520), (int(dx_d) - 14, int(dy_d) + 4), "90km roadless jungle gap", stagger(prog, 0.35, 0.5), color_bgr=th.primary, curve_bend=28.0)

            self.elev.render(
                ctx, 64, 798, 1140, 205, "TOPOGRAPHIC CROSS-SECTION // PANAMA – COLOMBIA RIDGE",
                [20, 120, 480, 1120, 1875, 1460, 890, 420, 110, 35],
                [(0.45, "1,875m SERRANÍA RIDGE"), (0.78, "ATRATO SWAMP BASIN")], prog,
            )
            self.ais_scope.render(
                ctx, 1232, 165, 624, 382, t_s,
                [
                    {"angle": 42, "dist": 0.58, "label": "LPV-SUB", "color": th.secondary},
                    {"angle": 195, "dist": 0.74, "label": "GHOST-AIS", "color": th.primary},
                    {"angle": 308, "dist": 0.44, "label": "PATROL-04", "color": th.tertiary},
                ],
            )
            self.profile.render(
                ctx, 1232, 570, 624, 433, "SECTOR 04  •  LOGISTICS PROFILE",
                "PACIFIC LPV SYNDICATE", "Autonomous & Semi-Submersible Fleet",
                "Mangrove shipyards fabricate 20-meter fiberglass vessels carrying 4-ton payloads below radar horizons.",
                [("MARITIME LOGISTICS", 0.92), ("FLEET RANGE", 0.78), ("INTERDICTION EVASION", 0.96)], prog,
            )

        elif sc_id == 2:
            self.doc_hdr.render_header(ctx, "CHAPTER 03  •  EMPIRICAL TELEMETRY", "Following the Surge", "Across Borders", min(1.0, t_s * 1.4))
            self.choropleth.render(
                ctx, "CORRIDOR PRESSURE INDEX (2020 -> 2026)",
                iso_values_t0={"ESP": 38, "ITA": 72, "GRC": 68, "TUR": 54, "MAR": 35, "LBY": 62, "TUN": 30, "FRA": 22, "DEU": 28, "GBR": 20},
                iso_values_t1={"ESP": 74, "ITA": 86, "GRC": 58, "TUR": 64, "MAR": 78, "LBY": 66, "TUN": 82, "FRA": 48, "DEU": 54, "GBR": 44},
                progress=prog, max_val=100, unit_label=" IDX",
                callout_isos=[("ESP", -4.0, 40.2, "ESP"), ("ITA", 12.6, 42.6, "ITA"), ("TUN", 9.6, 34.0, "TUN"), ("TUR", 35.0, 39.0, "TUR")],
            )
            self.area.render(
                ctx, 64, 598, 886, 405, "MONTHLY IRREGULAR CORRIDOR CROSSINGS",
                ["2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"],
                [42000, 28000, 65000, 118000, 194000, 248000, 215000, 289000],
                prog, threshold=180000,
            )

            self.bars.render(
                ctx, 978, 165, 878, 325, "FLOW VOLUME BY CORRIDOR (THOUSANDS)",
                [("MED CENTRAL", 195, th.secondary), ("DARIEN GAP", 140, th.primary), ("BALKAN ROUTE", 88, th.tertiary), ("ATLANTIC CANARY", 45, th.emerald)],
                [("MED CENTRAL", 168, th.secondary), ("DARIEN GAP", 312, th.primary), ("BALKAN ROUTE", 114, th.tertiary), ("ATLANTIC CANARY", 92, th.emerald)],
                prog, "2026", "K",
            )
            self.waffle.render(
                ctx, 978, 514, 878, 240, "DIRECT PORT INSPECTION GAP", 0.68,
                "Share of transshipped container volume passing major regional ports without physical customs scan.", prog,
            )
            self.timeline.render(
                ctx, 978, 778, 878, 225,
                [("2020", "BORDER CLOSURES"), ("2022", "DARIEN SURGE"), ("2024", "AIR BRIDGE"), ("2026", "BIOMETRIC GATES")],
                prog, t_s,
            )

        elif sc_id == 3:
            self.doc_hdr.render_header(ctx, "CHAPTER 04  •  MARITIME CHOKEPOINTS", "Before & After: Rerouting", "Around Africa", min(1.0, t_s * 1.4))
            split_pos = 0.25 + 0.52 * ease_in_out_cubic(clamp01(t_s / max(0.5, sec_per_scene * 0.8)))
            self.split_map.render(
                ctx, "2022  //  SUEZ DIRECT (22 DAYS)", "2025  //  CAPE DETOUR (36 DAYS)",
                left_routes=[{"coords": [(56.0, 22.0), (43.4, 12.6), (32.5, 30.0), (14.5, 36.0), (-5.5, 36.0), (-9.5, 44.0)], "progress": 1.0, "color": th.tertiary, "width": 5}],
                right_routes=[{"coords": [(56.0, 22.0), (50.0, 2.0), (42.0, -24.0), (22.0, -37.0), (13.0, -35.0), (2.0, -14.0), (-14.0, 3.0), (-20.0, 16.0), (-14.0, 36.0), (-9.5, 44.0)], "progress": 1.0, "color": th.primary, "width": 5}],
                split_pos01=split_pos, t_s=t_s,
                hazard_right=[(41.0, 16.0), (45.5, 13.5), (44.0, 11.5), (39.5, 14.5)],
            )
            self.faction.render(
                ctx, 64, 828, 1040, 175, "RED SEA TRANSIT SHARE SHIFT (2022 -> 2025)",
                "SUEZ CANAL DIRECT", "CAPE OF GOOD HOPE DETOUR",
                0.84 - 0.45 * ease_out_cubic(prog), "-45 PTS TO CAPE",
            )

            self.hero_stat.render(
                ctx, 1132, 165, 724, 255, "VOYAGE PENALTY PER VESSEL", 14, "+", " DAYS", 0,
                "Added round-trip transit time forcing carriers to absorb $1.2M extra fuel and war-risk insurance per voyage.",
                "+64% FREIGHT COST", prog, accent_bgr=th.primary,
            )
            self.quote.render(
                ctx, 1132, 442, 724, 275,
                "When a 20-mile maritime strait closes, global supply chains absorb the shock across entire oceans.",
                "MARITIME LOGISTICS REVIEW, 2025", prog,
            )
            self.news.render(
                ctx, 1132, 740, 724, 263, "SIGINT BRIEF  //  BAB EL-MANDEB SECTOR",
                "Autonomous surface drones force escort dispersion",
                [
                    "01. Container throughput at Suez fell 58% year-over-year.",
                    "02. Cape bunkering demand surged across Walvis Bay & Durban.",
                ], 0, prog, accent_bgr=th.secondary,
            )

        elif sc_id == 4:
            self.doc_hdr.render_header(ctx, "CHAPTER 05  •  NETWORK TOPOLOGY", "How Port Hubs Absorbed", "the Shock", min(1.0, t_s * 1.4))
            self.bubble_map.render(
                ctx, "EUROPEAN & WEST MEDITERRANEAN TRANSSHIPMENT FLOW",
                flows=[
                    {"from": (-5.4, 38.4), "to": (4.4, 51.9), "color": th.secondary, "width": 5, "bend": 0.24},
                    {"from": (-2.2, 33.4), "to": (-5.4, 38.4), "color": th.primary, "width": 6, "bend": 0.16},
                    {"from": (-17.4, 14.7), "to": (-2.2, 33.4), "color": th.tertiary, "width": 5, "bend": 0.22},
                    {"from": (23.6, 37.9), "to": (4.4, 51.9), "color": th.emerald, "width": 4, "bend": -0.18},
                ],
                bubbles=[
                    {"lon": 4.4, "lat": 51.9, "radius": 44, "metric": "+18%", "label": "ROTTERDAM", "color": th.secondary},
                    {"lon": -5.4, "lat": 38.4, "radius": 38, "metric": "+41%", "label": "ALGECIRAS", "color": th.primary},
                    {"lon": -2.2, "lat": 33.4, "radius": 42, "metric": "+68%", "label": "TANGER MED", "color": th.tertiary},
                    {"lon": 23.6, "lat": 37.9, "radius": 32, "metric": "-24%", "label": "PIRAEUS", "color": th.emerald},
                    {"lon": -17.4, "lat": 14.7, "radius": 34, "metric": "+52%", "label": "DAKAR", "color": th.primary},
                ],
                progress=prog, t_s=t_s,
            )
            tx_t, ty_t = self.bubble_map.project(-2.2, 33.4)
            self.hand.render(ctx, (92, 675), (int(tx_t) - 48, int(ty_t) + 4), "Fastest-growing hub", stagger(prog, 0.35, 0.5), color_bgr=th.primary, curve_bend=20.0)

            self.sankey.render(
                ctx, 1232, 165, 624, 315, "CARGO REROUTING SANKEY FLOW",
                [("WEST AFRICA", 48, th.primary), ("MED HUBS", 32, th.secondary), ("BALKAN RAIL", 20, th.tertiary)],
                [("NORTH SEA", 54, th.secondary), ("IBERIA", 30, th.primary), ("INLAND", 16, th.emerald)],
                [(0, 1, 22), (0, 0, 26), (1, 0, 22), (1, 1, 8), (1, 2, 2), (2, 0, 6), (2, 2, 14)],
                prog,
            )
            self.area.render(
                ctx, 1232, 502, 624, 268, "SUEZ DAILY CONTAINER TRANSITS",
                ["Q1'23", "Q3'23", "Q1'24", "Q3'24", "Q1'25", "Q3'25"],
                [100, 96, 52, 43, 39, 41], prog, unit_suffix="%", threshold=60, threshold_label="DISRUPTION LINE",
            )
            self.timeline.render(
                ctx, 1232, 792, 624, 211,
                [("2021", "SUEZ BLOCK"), ("2023", "RED SEA CRISIS"), ("2024", "CAPE SHIFT"), ("2026", "HUB REBALANCE")],
                prog, t_s,
            )

        else:
            self.doc_hdr.render_header(ctx, "CHAPTER 06  •  GLOBAL OUTLOOK", "Chokepoint Convergence", "& Outlook", min(1.0, t_s * 1.4))
            nodes = self.globe_choke.render(
                ctx, yaw_deg=44.0 + t_s * 7.5, pitch_deg=22.0,
                arcs=[
                    {"from": (12.6, 43.4), "to": (30.0, 32.5), "from_name": "BAB EL-MANDEB", "to_name": "SUEZ", "progress": prog, "color": th.secondary, "alt": 0.14},
                    {"from": (26.5, 56.3), "to": (12.6, 43.4), "from_name": "HORMUZ", "to_name": "BAB EL-MANDEB", "progress": prog, "color": th.primary, "alt": 0.18},
                    {"from": (2.5, 101.2), "to": (26.5, 56.3), "from_name": "MALACCA", "to_name": "HORMUZ", "progress": prog, "color": th.tertiary, "alt": 0.22},
                ],
                t_s=t_s, appear=1.0, zoom=1.0 + 0.06 * ease_out_cubic(prog),
            )
            for nm, d, met, bdg, col, edx, edy in [
                ("SUEZ", "NW", "12% WORLD TRADE", "CHOKEPOINT", th.tertiary, 44, 42),
                ("HORMUZ", "NE", "21M BBL / DAY", "ENERGY ARTERY", th.primary, 52, 48),
                ("BAB EL-MANDEB", "SW", "-58% VOLUME", "CONTESTED", th.secondary, 48, 36),
            ]:
                if nm in nodes and nodes[nm][2] > 0.08:
                    self.pin.render(ctx, nodes[nm][0], nodes[nm][1], nm, met, bdg, d, prog, accent_bgr=col, t_s=t_s, elbow_dx=edx, elbow_dy=edy)

            self.hero_stat.render(
                ctx, 1040, 165, 816, 232, "CRITICAL MARITIME STRAITS", 42, "", "%", 0,
                "Share of global seaborne petroleum and LNG passing through Hormuz, Malacca, and Bab el-Mandeb.",
                "HIGH CONCENTRATION", prog,
            )
            self.bars.render(
                ctx, 1040, 421, 816, 305, "CHOKEPOINT VULNERABILITY INDEX (0–100)",
                [("HORMUZ", 84, th.primary), ("BAB EL-MANDEB", 78, th.secondary), ("MALACCA", 66, th.tertiary), ("PANAMA CANAL", 62, th.emerald)],
                [("BAB EL-MANDEB", 94, th.secondary), ("HORMUZ", 88, th.primary), ("PANAMA CANAL", 74, th.emerald), ("MALACCA", 71, th.tertiary)],
                prog, "2026", " PTS",
            )
            self.waffle.render(
                ctx, 1040, 750, 816, 253, "GLOBAL TRADE DEPENDENT ON CHOKEPOINTS", 0.61,
                "Proportion of intercontinental seaborne freight traversing at least one vulnerable strait.",
                prog, accent_bgr=th.tertiary,
            )

        self.doc_hdr.render_footer(ctx, scene_idx, len(SCENE_DEFS), ch_title, src_note)
        return ctx.composite(cinema_fx=True, time_s=t_s)

    def export_transparent_overlays(self, out_dir: str = "./assets/exports"):
        os.makedirs(out_dir, exist_ok=True)
        c1 = RenderContext(640, 320, THEMES["VOX_ATLAS"], self.fonts, alpha_mode=True)
        c1.clear()
        self.hero_stat.render(
            c1, 20, 20, 600, 280, "ANNUAL MARITIME VOLUME", 2.4, "$", "T", 1,
            "Estimated illicit and shadow-fleet cargo routed across deep-water transshipment nodes.",
            "+34% SINCE 2020", 1.0,
        )
        cv2.imwrite(os.path.join(out_dir, "hero_stat_bgra.png"), c1.composite_bgra())

        c2 = RenderContext(740, 270, THEMES["NYT_INVESTIGATION"], self.fonts, alpha_mode=True)
        c2.clear()
        self.quote.render(
            c2, 20, 20, 700, 230,
            "When a 20-mile maritime strait closes, global supply chains absorb the shock across entire oceans.",
            "MARITIME LOGISTICS REVIEW, 2025", 1.0,
        )
        cv2.imwrite(os.path.join(out_dir, "pull_quote_bgra.png"), c2.composite_bgra())

        c3 = RenderContext(660, 350, THEMES["VOX_ATLAS"], self.fonts, alpha_mode=True)
        c3.clear()
        self.sankey.render(
            c3, 15, 15, 630, 320, "CARGO REROUTING SANKEY FLOW",
            [("WEST AFRICA", 48, THEMES["VOX_ATLAS"].primary), ("MED HUBS", 32, THEMES["VOX_ATLAS"].secondary), ("BALKAN RAIL", 20, THEMES["VOX_ATLAS"].tertiary)],
            [("NORTH SEA", 54, THEMES["VOX_ATLAS"].secondary), ("IBERIA", 30, THEMES["VOX_ATLAS"].primary), ("INLAND", 16, THEMES["VOX_ATLAS"].emerald)],
            [(0, 1, 22), (0, 0, 26), (1, 0, 22), (1, 1, 8), (1, 2, 2), (2, 0, 6), (2, 2, 14)], 1.0,
        )
        cv2.imwrite(os.path.join(out_dir, "sankey_flow_bgra.png"), c3.composite_bgra())
        print(f"[Exports] Saved transparent BGRA PNG overlays -> {out_dir}")

    def export_keyframes_and_storyboard(
        self,
        out_dir: str = "./assets/storyboard",
        sec_per_scene: float = 4.0,
    ) -> List[np.ndarray]:
        os.makedirs(out_dir, exist_ok=True)
        storyboard_frames = []
        for s_idx in range(len(SCENE_DEFS)):
            for tag, t_frac in [("early", 0.25), ("mid", 0.55), ("end", 0.88)]:
                frm = self.render_scene_frame(s_idx, sec_per_scene * t_frac, sec_per_scene)
                if tag == "end":
                    storyboard_frames.append(frm)
                    cv2.imwrite(os.path.join(out_dir, f"scene_{s_idx + 1}.png"), frm)
                elif s_idx == 0 and tag == "early":
                    cv2.imwrite(os.path.join(out_dir, "scene_1_early.png"), frm)

        cols, rows = 3, 2
        tw, th_p = 640, 360
        sheet = np.full((rows * th_p + 60, cols * tw + 40, 3), 24, dtype=np.uint8)
        for idx, frm in enumerate(storyboard_frames[:6]):
            r, c = idx // cols, idx % cols
            thumb = cv2.resize(frm, (tw - 16, th_p - 16), interpolation=cv2.INTER_AREA)
            y0, x0 = 28 + r * th_p, 28 + c * tw
            sheet[y0:y0 + th_p - 16, x0:x0 + tw - 16] = thumb
        cv2.imwrite(os.path.join(out_dir, "storyboard_contact_sheet.png"), sheet)
        print(f"[Storyboard] Saved 6 keyframes + contact sheet -> {out_dir}")
        return storyboard_frames

    def render_mp4(
        self,
        out_mp4: str = "youtube_doc_showcase.mp4",
        fps: int = 30,
        sec_per_scene: float = 4.0,
    ):
        vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (self.W, self.H))
        frames_per_scene = int(fps * sec_per_scene)
        prev_last_frame = None
        for s_idx in range(len(SCENE_DEFS)):
            for fi in range(frames_per_scene):
                final = self.render_scene_frame(s_idx, fi / fps, sec_per_scene)
                if prev_last_frame is not None and fi < 8:
                    final = cv2.addWeighted(prev_last_frame, 1.0 - (fi + 1) / 8.0, final, (fi + 1) / 8.0, 0)
                vw.write(final)
                if fi == frames_per_scene - 1:
                    prev_last_frame = final.copy()
        vw.release()
        print(f"[Done] Rendered MP4 -> {out_mp4}")


if __name__ == "__main__":
    studio = DocumentaryStudio(auto_download=True)
    studio.export_transparent_overlays()
    studio.export_keyframes_and_storyboard()
    if "--mp4" in sys.argv:
        studio.render_mp4()

