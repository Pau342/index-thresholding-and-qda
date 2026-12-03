# %% [markdown]
# # Supraglacial lake mapping (30540 project): index threshold vs QDA
#
# Run the cells top to bottom (each "# %%" is one cell).
#
#   0. Setup            imports, folder path, classes, which scenes you draw polygons on
#   1. Helpers          load a scene, NDWI, thresholds, metrics
#   2. Find the files   scene index -> year/month (CHECK the printout)
#   3. Polygon tools    draw / redraw ONE class / add / remove polygons (saved in .json)
#   4. Polygons         training + validation polygons; summary table
#   5. Pixel tables     polygons -> pixels
#   6. Look at classes  NDWI + band histograms, choose the lake threshold
#   7. Train QDA
#   8. Validate         both methods on independent validation polygons
#   9. Area per scene   ALL scenes (cloudy ones too), both methods, uncertainty, cloud fraction
#  10. Class maps       QDA map of ALL scenes
#
# Needs matplotlib >= 3.5 and an interactive backend for the drawing:
#   Jupyter / VS Code interactive:  run  %matplotlib qt  first
#   Plain script:                   python lake_mapping.py

# %% 0. Setup
import os, glob, re, json, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector
from matplotlib.path import Path
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.colors import ListedColormap
import rioxarray
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.metrics import classification_report, confusion_matrix
from scipy.ndimage import label
from scipy.ndimage import label, find_objects, center_of_mass   # `label` is already imported
from rasterio.features import shapes
from rasterio.warp import transform as warp_transform, transform_geom
# Minimum contiguous pixels to count as a discrete lake (at 10 m res: 10 px = 1,000 m² = 0.001 km²)
DATA_DIR = r"C:\Users\Pau\Documents\DTU\Semester2\30540_Mapping\Week11\Project\Greenland_Sentinel2_With_SWIR"
OUT_DIR = os.path.join(DATA_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
TRAIN_JSON = os.path.join(OUT_DIR, "polygons_train.json")
VAL_JSON = os.path.join(OUT_DIR, "polygons_val.json")

# Classes.  NOTE: with SWIR (B11, B12) snow and cloud separate much better than with visible/NIR
# only: snow is dark in SWIR, cloud is not. Still draw cloud polygons only where unambiguous.
CLASSES = {0: "snow_ice", 1: "slush", 2: "lake", 3: "cloud"}
# Old class 4 ("dark_surface") was dropped. Saved polygons with that id are folded into slush
# when the pixel tables are built. Set CLASS_MERGE = {} and re-add class 4 to CLASSES to undo.
CLASS_MERGE = {4: 1}
COLORS = {0: "yellow", 1: "cyan", 2: "blue", 3: "red", 4: "magenta"}      # polygon outlines
MAP_COLORS = ["lightgray", "cyan", "blue", "red"]               # class maps
HIST_COLORS = ["gray", "cyan", "blue", "red"]                  # histograms
LAKE, CLOUD = 2, 3
MIN_LAKE_PIXELS = 100

# Band order inside the 7-band GeoTIFFs (uint16 reflectance x 10000), and the features QDA uses.
# NDSI = (B3 - B11) / (B3 + B11): high for snow/ice, low for cloud.
# B8A is left out by default (almost a copy of B8); add it to USE_FEATURES to try it.
BAND_NAMES = ["B2", "B3", "B4", "B8", "B8A", "B11", "B12"]
USE_FEATURES = ["B2", "B3", "B4", "B8", "B11", "B12", "NDWI_ice", "NDSI"]
FI = {n: k for k, n in enumerate(USE_FEATURES)}   # feature name -> column in the pixel tables
assert "NDWI_ice" in USE_FEATURES and "B4" in USE_FEATURES, "threshold method needs NDWI_ice and B4"

# (scene, class) pairs to draw. Close a window without drawing to skip it.
# Scene numbers = positions printed in cell 2.  Season 1 (first year) trains, season 2 validates.
# IMPORTANT: draw snow_ice on EVERY date incl. May/June, otherwise bright May snow gets called cloud.
TRAIN_PLAN = [
    (0, 0), (1, 0), (2, 0), (3, 0),                 # snow_ice: May, Jun, Jul, Aug
    (2, 1), (3, 1),                                 # slush
    (1, 2), (2, 2), (3, 2),                         # lake
    (4, 3),                                         # cloud: only where it is clearly cloud
]
# Lakes recur in the same places each year, so a different year is date-independent but not
# place-independent: also draw validation lakes you did NOT draw for training.
VAL_PLAN = [
    (5, 0), (6, 0), (7, 0), (8, 0),
    (7, 1), (8, 1),
    (6, 2), (7, 2), (8, 2),
    (9, 3),
]

# Threshold method (lake vs not-lake). Choose from the histograms in cell 6.
T_LAKE, RED_MAX, T_DELTA = 0.20, 0.65, 0.05   # T_DELTA: +/- shift used as uncertainty
SWIR_MAX = None   # optional extra rule: lake needs B11 < SWIR_MAX (water is ~0 in SWIR). Pick it
                  # from the B11 histogram in cell 6, e.g. 0.05; None = not used
CLOUD_FLAG = 0.30   # scenes with more than this estimated cloud fraction are marked as lower bounds


# %% 1. Helpers
def get_ym(path):
    """'Sentinel2_2020_05_30km.tif' -> (2020, 5)."""
    m = re.search(r"_(\d{4})_(\d{2})_", os.path.basename(path))
    return int(m.group(1)), int(m.group(2))

def get_geo(path):
    """Georeferencing of a scene: affine transform (pixel -> map coordinates) and CRS."""
    da = rioxarray.open_rasterio(path)
    geo = {"transform": da.rio.transform(), "crs": da.rio.crs}
    da.close()
    if geo["crs"] is None:
        raise ValueError(f"{os.path.basename(path)} has no CRS, cannot export coordinates.")
    return geo


def lake_records(mask_2d, geo, scene, year, month, method, px_km2, min_pixels=MIN_LAKE_PIXELS):
    """One dict per lake (8-connected, >= min_pixels): area, centroid, bounding box in the
    scene's CRS and in lon/lat, and the outline as a lon/lat GeoJSON geometry.
    Sorted largest first; lake_rank matches individual_lakes.csv."""
    T, crs = geo["transform"], geo["crs"]
    lab, n = label(mask_2d, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.flatnonzero(sizes >= min_pixels) + 1
    if len(keep) == 0:
        return []
    keep = keep[np.argsort(-sizes[keep - 1], kind="stable")]         # largest first

    slices = find_objects(lab)                                        # bounding box per label
    cents = center_of_mass(mask_2d.astype(np.uint8), lab, keep)       # (row, col) per lake

    # outlines of the kept lakes (vector polygons from the labelled raster), in the scene CRS
    flags = np.zeros(n + 1, bool)
    flags[keep] = True
    lab_keep = np.where(flags[lab], lab, 0).astype(np.int32)
    parts = {}
    for geom, val in shapes(lab_keep, mask=lab_keep > 0, transform=T, connectivity=8):
        parts.setdefault(int(val), []).append(geom)

    recs, xs_all, ys_all = [], [], []
    for rank, (lid, (cy, cx)) in enumerate(zip(keep, cents), start=1):
        sl = slices[lid - 1]
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        corners = [T * (c, r) for c in (c0, c1) for r in (r0, r1)]    # pixel CORNERS -> x, y
        cxm, cym = T * (cx + 0.5, cy + 0.5)                           # pixel CENTRE -> x, y
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        recs.append(dict(scene=scene, year=year, month=month, method=method, lake_rank=rank,
                         n_pixels=int(sizes[lid - 1]), area_km2=float(sizes[lid - 1] * px_km2),
                         x=cxm, y=cym,
                         xmin=min(xs), ymin=min(ys), xmax=max(xs), ymax=max(ys),
                         crs=crs.to_string()))
        xs_all += xs + [cxm]
        ys_all += ys + [cym]
        g = parts[int(lid)]
        geom = g[0] if len(g) == 1 else {"type": "MultiPolygon",
                                          "coordinates": [p["coordinates"] for p in g]}
        recs[-1]["geometry"] = transform_geom(crs, "EPSG:4326", geom, precision=6)

    # lon/lat of centroid and bounding box (one batched call for all lakes)
    lons, lats = warp_transform(crs, "EPSG:4326", xs_all, ys_all)
    for k, rec in enumerate(recs):
        lo, la = lons[5 * k:5 * k + 5], lats[5 * k:5 * k + 5]
        rec.update(lon=lo[4], lat=la[4],
                   lon_min=min(lo[:4]), lat_min=min(la[:4]),
                   lon_max=max(lo[:4]), lat_max=max(la[:4]))
    return recs
def load(path):
    """GeoTIFF -> reflectance (7, H, W) in 0..1 (order = BAND_NAMES) and pixel size in metres."""
    da = rioxarray.open_rasterio(path)
    sr = da.values.astype(np.float32) / 10000.0
    res = abs(da.rio.resolution()[0])
    da.close()
    if sr.shape[0] != len(BAND_NAMES):
        raise ValueError(f"{os.path.basename(path)} has {sr.shape[0]} bands, expected "
                         f"{len(BAND_NAMES)} ({BAND_NAMES}). Check DATA_DIR / BAND_NAMES.")
    return sr, res


def feature_stack(b):
    """Bands (7, ...) -> features (len(USE_FEATURES), ...). Works for images and pixel lists."""
    d = {n: b[k] for k, n in enumerate(BAND_NAMES)}
    d["NDWI_ice"] = (d["B2"] - d["B4"]) / (d["B2"] + d["B4"] + 1e-8)
    d["NDSI"] = (d["B3"] - d["B11"]) / (d["B3"] + d["B11"] + 1e-8)
    return np.stack([d[n] for n in USE_FEATURES], axis=0)


def features(sr):
    """(7,H,W) -> (H*W, n_features) table. One row per pixel."""
    f = feature_stack(sr)
    return f.reshape(f.shape[0], -1).T


def rgb_for_display(sr):
    rgb = np.stack([sr[2], sr[1], sr[0]], axis=-1)
    return np.clip((rgb - 0.35) / 0.70, 0, 1)


def lake_mask_threshold(F, t_lake=None, red_max=None, swir_max=None):
    """Index-threshold method on a feature table: True where NDWI_ice >= T and red is dark
    (and, if SWIR_MAX is set, B11 is dark too)."""
    t_lake = T_LAKE if t_lake is None else t_lake
    red_max = RED_MAX if red_max is None else red_max
    swir_max = SWIR_MAX if swir_max is None else swir_max
    m = (F[:, FI["NDWI_ice"]] >= t_lake) & (F[:, FI["B4"]] < red_max)
    if swir_max is not None:
        m &= F[:, FI["B11"]] < swir_max
    return m


def binary_metrics(truth, pred):
    tp = np.sum(truth & pred)
    fp = np.sum(~truth & pred)
    fn = np.sum(truth & ~pred)
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return dict(precision=prec, recall=rec, F1=f1, IoU=iou)


def proba_chunked(model, F, chunk=1_000_000):
    """predict_proba in chunks (full scenes are ~9 million pixels)."""
    out = np.empty((len(F), len(model.classes_)), np.float32)
    for s in range(0, len(F), chunk):
        out[s:s + chunk] = model.predict_proba(F[s:s + chunk])
    return out

def measure_individual_lakes(mask_2d, px_km2, min_pixels=MIN_LAKE_PIXELS):
    """Label contiguous lake objects in a 2D boolean mask and return sorted areas (km^2)."""
    structure = np.ones((3, 3), dtype=int)  # 8-connectivity (includes diagonal neighbors)
    labeled, num_raw = label(mask_2d, structure=structure)
    if num_raw == 0:
        return np.array([], dtype=np.float32)

    pixel_counts = np.bincount(labeled.ravel())[1:]  # skip background (label 0)
    valid_counts = pixel_counts[pixel_counts >= min_pixels]
    areas_km2 = np.sort(valid_counts * px_km2)[::-1]  # largest lake first
    return areas_km2

# %% 2. Find the files
tif_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.tif")))
meta = [get_ym(p) for p in tif_files]  # (year, month) per scene
print("CHECK THIS: scene index -> year, month, shape (bands, rows, cols)")
for i, (y, m) in enumerate(meta):
    _da = rioxarray.open_rasterio(tif_files[i])
    print(f"  [{i}] {y}-{m:02d}  {os.path.basename(tif_files[i])}  shape={_da.shape}")
    if _da.shape[0] != len(BAND_NAMES):
        print(f"      !! expected {len(BAND_NAMES)} bands {BAND_NAMES}, found {_da.shape[0]}")
    _da.close()
# Saved polygons are stored in pixel coordinates: they are only valid if rows/cols are the same
# as in the images you drew them on. If the grid changed, delete the .json files and redraw.


# %% 2b. Quick look: snow vs cloud in SWIR (snow is dark in B11, cloud stays bright)
# %% 2b. Quick look: snow vs cloud (B11, NDSI) and lakes (NDWI_ice)  (REPLACES your old cell 2b)
# Needs cells 0-2 to have run (load, rgb_for_display, tif_files, meta, BAND_NAMES, OUT_DIR).
#
# Every row uses ONE fixed colour range for all scenes, so grey levels / colours are comparable.
#   B11      : snow/ice dark, thick cloud bright           (snow vs cloud)
#   NDSI     : snow/ice high (> 0.75), thick cloud lower   (snow vs cloud)
#   NDWI_ice : water high (>= 0.20 = lake threshold)       (lakes)
# In July everything is dark in B11 (wet snow / bare ice), so B11 and NDSI do NOT show the lakes;
# NDWI_ice does.

LOOK = [0, 4, 2, 7]          # [0] 2020-05 snow | [4] 2020-09 cloud | [2] 2020-07 lakes | [7] 2025-07 lakes
STEP = 2                     # display downsample factor
B11_MAX = 0.30               # B11 display range 0..B11_MAX
NDSI_RANGE = (0.3, 1.0)
NDWI_RANGE = (-0.1, 0.6)

b2i, b3i, b4i, b11i = (BAND_NAMES.index(n) for n in ("B2", "B3", "B4", "B11"))
fig, axes = plt.subplots(4, len(LOOK), figsize=(4.5 * len(LOOK), 17), constrained_layout=True)
axes = np.atleast_2d(axes).reshape(4, -1)

for j, i in enumerate(LOOK):
    sr, _ = load(tif_files[i])
    sr = sr[:, ::STEP, ::STEP]
    ndsi = (sr[b3i] - sr[b11i]) / (sr[b3i] + sr[b11i] + 1e-8)
    ndwi_ice = (sr[b2i] - sr[b4i]) / (sr[b2i] + sr[b4i] + 1e-8)

    axes[0, j].imshow(rgb_for_display(sr))
    axes[0, j].set_title(f"[{i}] {meta[i][0]}-{meta[i][1]:02d} RGB")
    im_b11 = axes[1, j].imshow(sr[b11i], cmap="gray", vmin=0, vmax=B11_MAX)
    axes[1, j].set_title("B11 (SWIR)")
    im_ndsi = axes[2, j].imshow(ndsi, cmap="RdYlBu", vmin=NDSI_RANGE[0], vmax=NDSI_RANGE[1])
    axes[2, j].set_title("NDSI")
    im_ndwi = axes[3, j].imshow(ndwi_ice, cmap="viridis", vmin=NDWI_RANGE[0], vmax=NDWI_RANGE[1])
    axes[3, j].set_title("NDWI_ice (lakes bright)")

for ax in axes.ravel():
    ax.axis("off")

fig.colorbar(im_b11, ax=axes[1, :], fraction=0.015, pad=0.01, label="B11 reflectance")
fig.colorbar(im_ndsi, ax=axes[2, :], fraction=0.015, pad=0.01, label="NDSI")
fig.colorbar(im_ndwi, ax=axes[3, :], fraction=0.015, pad=0.01, label="NDWI_ice")

fig.savefig(os.path.join(OUT_DIR, "swir_ndsi_check.png"), dpi=200, bbox_inches="tight")
plt.show()

# Numbers to quote on the slide (run after cell 5, from the training pixels):
#   for c in CLASSES:
#       print(CLASSES[c], "median B11 =", np.median(X_tr[y_tr == c, FI["B11"]]).round(3),
#             " median NDSI =", np.median(X_tr[y_tr == c, FI["NDSI"]]).round(3))

# %% 3. Polygon tools
class PolyCollector:
    """Click vertices, close the polygon on its first vertex, press ENTER to save it
    (a closed polygon is also kept if you just close the window)."""

    def __init__(self, ax, cls, title):
        self.ax, self.cls, self.polys, self.cur = ax, cls, [], None
        self.sel = PolygonSelector(ax, self._on_select, useblit=True,
                                   props=dict(color=COLORS[cls], lw=1.5))
        ax.figure.canvas.mpl_connect("key_press_event", self._on_key)
        ax.figure.canvas.mpl_connect("close_event", self._on_close)
        ax.set_title(f"{title}\nDraw '{CLASSES[cls]}' ({COLORS[cls]}) | ENTER = save | "
                     f"close window = done | thin outlines = polygons already saved", fontsize=9)

    def _on_select(self, verts):
        self.cur = verts

    def _save_current(self):
        if self.cur and len(self.cur) >= 3:
            self.polys.append(list(self.cur))
            self.ax.add_patch(MplPolygon(self.cur, closed=True, fill=False,
                                         ec=COLORS[self.cls], lw=1.5))
            self.cur = None
            return True
        return False

    def _on_key(self, e):
        if e.key == "enter" and self._save_current():
            self.sel.clear()
            self.ax.figure.canvas.draw_idle()

    def _on_close(self, e):
        self._save_current()


def load_polygons(json_path):
    return json.load(open(json_path)) if os.path.exists(json_path) else []


def save_polygons(records, json_path):
    json.dump(records, open(json_path, "w"))


def draw_pairs(pairs, existing):
    """One window per (scene, class). Existing polygons are shown as thin outlines.
    Returns the NEW polygons only."""
    new = []
    for scene, cls in pairs:
        sr, _ = load(tif_files[scene])
        y, m = meta[scene]
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.imshow(rgb_for_display(sr))
        ax.axis("off")
        for rec in existing + new:
            if rec["scene"] == scene:
                ax.add_patch(MplPolygon(rec["verts"], closed=True, fill=False,
                                        ec=COLORS[rec["cls"]], lw=0.8, alpha=0.8))
        pc = PolyCollector(ax, cls, f"scene [{scene}] {y}-{m:02d}")
        plt.show(block=True)
        for v in pc.polys:
            new.append({"scene": scene, "cls": cls,
                        "verts": [[float(x), float(yy)] for x, yy in v]})
        print(f"  scene {scene} / {CLASSES[cls]}: {len(pc.polys)} new polygons")
    return new


def get_polygons(plan, json_path):
    """Load the saved polygons. If there are none yet, draw the whole plan and save it."""
    recs = load_polygons(json_path)
    if recs:
        print(f"Loaded {len(recs)} saved polygons from {os.path.basename(json_path)}")
        return recs
    recs = draw_pairs(plan, [])
    save_polygons(recs, json_path)
    return recs


def redraw_class(cls, plan, json_path):
    """Delete ONLY the polygons of class `cls`, draw that class again (for every scene in
    `plan` that lists it) and keep all other classes untouched."""
    recs = [r for r in load_polygons(json_path) if r["cls"] != cls]
    pairs = [(s, c) for s, c in plan if c == cls]
    recs += draw_pairs(pairs, recs)
    save_polygons(recs, json_path)
    return recs


def add_polygons(pairs, json_path):
    """Draw extra polygons for the given (scene, class) pairs; nothing is deleted."""
    recs = load_polygons(json_path)
    recs += draw_pairs(pairs, recs)
    save_polygons(recs, json_path)
    return recs


def remove_polygons(json_path, scene=None, cls=None):
    """Delete polygons without redrawing: all of class `cls`, and/or all in `scene`
    (give both to delete only that class in that scene)."""
    recs = load_polygons(json_path)
    keep = [r for r in recs if not ((scene is None or r["scene"] == scene)
                                    and (cls is None or r["cls"] == cls))]
    save_polygons(keep, json_path)
    print(f"Removed {len(recs) - len(keep)} polygons, {len(keep)} left")
    return keep


def polygon_summary(records):
    """Table: number of polygons per scene and class."""
    print("polygons per scene (rows) and class (cols):")
    print("scene  " + "  ".join(f"{CLASSES[c][:8]:>8s}" for c in CLASSES))
    for s in sorted({r["scene"] for r in records}):
        counts = [sum(1 for r in records if r["scene"] == s and CLASS_MERGE.get(r["cls"], r["cls"]) == c) for c in CLASSES]
        print(f"[{s}] {meta[s][0]}-{meta[s][1]:02d}  " + "  ".join(f"{n:8d}" for n in counts))


def polygon_pixels(verts, shape):
    """Row/col indices of all pixels inside one polygon."""
    v = np.asarray(verts)
    H, W = shape
    r0, r1 = max(int(np.floor(v[:, 1].min())), 0), min(int(np.ceil(v[:, 1].max())) + 1, H)
    c0, c1 = max(int(np.floor(v[:, 0].min())), 0), min(int(np.ceil(v[:, 0].max())) + 1, W)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    inside = Path(v).contains_points(np.c_[cc.ravel(), rr.ravel()]).reshape(rr.shape)
    return rr[inside], cc[inside]


def build_dataset(records):
    """Polygons -> X (pixels x 5 features), y (class), g (polygon id)."""
    if not records:
        raise ValueError("No polygons found. Run cell 4 and draw (close each polygon, press ENTER).")
    X, y, g = [], [], []
    cur_scene, sr = None, None
    for gid, rec in enumerate(sorted(records, key=lambda r: r["scene"])):
        if rec["scene"] != cur_scene:
            cur_scene = rec["scene"]
            sr, _ = load(tif_files[cur_scene])
        v = np.asarray(rec["verts"])
        if v[:, 0].max() > sr.shape[2] or v[:, 1].max() > sr.shape[1]:
            print(f"WARNING: a polygon in scene {cur_scene} lies outside the image "
                  f"{sr.shape[1:]}: the image grid changed since you drew it. Redraw.")
        rr, cc = polygon_pixels(rec["verts"], sr.shape[1:])
        b = sr[:, rr, cc]                      # (7, n_pixels)
        X.append(feature_stack(b).T)           # (n_pixels, n_features)
        y += [CLASS_MERGE.get(rec["cls"], rec["cls"])] * len(rr)
        g += [gid] * len(rr)
    return np.vstack(X), np.array(y), np.array(g)


# %% 4. Polygons: draw once, they are saved and reloaded afterwards
train_records = get_polygons(TRAIN_PLAN, TRAIN_JSON)
polygon_summary(train_records)

# %% 4b. Validation polygons
val_records = get_polygons(VAL_PLAN, VAL_JSON)
polygon_summary(val_records)

# %% 4c. FIXING POLYGONS LATER (uncomment the line you need, run this cell, then re-run from cell 5)
# Redraw only ONE class everywhere (everything else stays):
# train_records = redraw_class(3, TRAIN_PLAN, TRAIN_JSON)       # redo the cloud polygons
# val_records   = redraw_class(3, VAL_PLAN, VAL_JSON)
# val_records = redraw_class(3, VAL_PLAN, VAL_JSON)
# add_polygons([(8, 2)], VAL_JSON)
# Add polygons without deleting anything, e.g. snow on May/June scenes:
# train_records = add_polygons([(0, 0), (1, 0)], TRAIN_JSON)
#
# Delete without redrawing, e.g. the cloud polygons in scene 4 only:
# train_records = remove_polygons(TRAIN_JSON, scene=4, cls=3)
# %% 4d. Plot saved training & validation polygons overlaid on the scenes
from matplotlib.patches import Patch

def plot_polygon_set(records, title, out_name):
    """Plot all scenes that contain polygons in `records`, colored by class."""
    scenes = sorted({r["scene"] for r in records})
    if not scenes:
        print(f"No polygons to plot for {out_name}")
        return

    ncol = min(5, len(scenes))
    nrow = int(np.ceil(len(scenes) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for ax, s in zip(axes, scenes):
        sr, _ = load(tif_files[s])
        ax.imshow(rgb_for_display(sr))
        for r in records:
            if r["scene"] == s:
                cls = CLASS_MERGE.get(r["cls"], r["cls"])
                ax.add_patch(MplPolygon(
                    r["verts"], closed=True, facecolor=COLORS[cls],
                    edgecolor=COLORS[cls], fill=True, alpha=0.25, lw=1.5
                ))
                ax.add_patch(MplPolygon(
                    r["verts"], closed=True, fill=False,
                    edgecolor=COLORS[cls], lw=1.5
                ))
        ax.set_title(f"[{s}] {meta[s][0]}-{meta[s][1]:02d}", fontsize=10)

    legend_handles = [
        Patch(facecolor=COLORS[c], edgecolor=COLORS[c], alpha=0.5, label=CLASSES[c])
        for c in CLASSES
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=len(CLASSES),
               frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, y=1.06, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, out_name), dpi=200, bbox_inches="tight")
    plt.show()


plot_polygon_set(train_records, "Training Polygons (Season 1)", "polygons_train.png")
plot_polygon_set(val_records, "Validation Polygons (Season 2)", "polygons_val.png")
# %% 5. Pixel tables
X_tr, y_tr, g_tr = build_dataset(train_records)
X_va, y_va, g_va = build_dataset(val_records)
for name, y in [("train", y_tr), ("val", y_va)]:
    print(name, {CLASSES[c]: int((y == c).sum()) for c in CLASSES})

# %% 6. Look at the classes: NDWI and each band
fig, ax = plt.subplots(figsize=(8, 4))
for c in CLASSES:
    if (y_tr == c).any():
        ax.hist(X_tr[y_tr == c, FI["NDWI_ice"]], bins=150, range=(-0.1, 0.5), histtype="step",
                density=True, color=HIST_COLORS[c], label=CLASSES[c])
ax.axvline(T_LAKE, ls="--", c="k")
ax.set_xlabel("NDWI_ice"); ax.set_ylabel("density"); ax.legend()
ax.set_title("Training pixels (dashed = T_LAKE)")
plt.show()

# Every feature per class: look for features where the class curves do NOT overlap.
# B11 / B12 / NDSI are the ones that should pull snow, cloud and lake apart.
ncols = 3
nrows = int(np.ceil(len(USE_FEATURES) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows))
axes = np.atleast_1d(axes).ravel()
for ax in axes:
    ax.axis("off")
for k, name in enumerate(USE_FEATURES):
    ax = axes[k]
    ax.axis("on")
    lo, hi = np.percentile(X_tr[:, k], [0.5, 99.5])
    bins = np.linspace(lo, hi, 120)              # SAME bin edges for every class
    for c in CLASSES:
        if (y_tr == c).any():
            ax.hist(X_tr[y_tr == c, k], bins=bins, histtype="step", density=True,
                    color=HIST_COLORS[c], label=CLASSES[c])
    ax.set_yscale("log")                          # narrow classes (lake in SWIR) no longer hide the rest
    ax.set_title(name + " (log y)")
axes[0].legend(fontsize=7)
fig.tight_layout(); plt.show()

# Scan T_LAKE on TRAINING pixels only (never tune on validation pixels)
is_lake = y_tr == LAKE
for t in np.arange(0.06, 0.20, 0.01):
    m = binary_metrics(is_lake, lake_mask_threshold(X_tr, t_lake=t))
    print(f"T={t:.2f}  precision={m['precision']:.3f}  recall={m['recall']:.3f}  IoU={m['IoU']:.3f}")
# Set T_LAKE / RED_MAX in cell 0 and re-run from here.

# --- 1) NDWI_ice histogram (before first plt.show()) ---
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "ndwi_ice_histogram.png"), dpi=200, bbox_inches="tight")
plt.show()

# --- 2) All 8 features log-histograms (before second plt.show()) ---
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "feature_histograms.png"), dpi=200, bbox_inches="tight")
plt.show()

# --- 3) Threshold tuning curve (add right after the T_LAKE print loop) ---
is_lake = y_tr == LAKE
ts = np.arange(0.06, 0.25, 0.01)
metrics_scan = [binary_metrics(is_lake, lake_mask_threshold(X_tr, t_lake=t)) for t in ts]

fig, ax = plt.subplots(figsize=(7, 4))
for key, color in [("precision", "tab:blue"), ("recall", "tab:orange"), ("F1", "tab:green"), ("IoU", "tab:red")]:
    ax.plot(ts, [m[key] for m in metrics_scan], marker="o", label=key, color=color)
ax.axvline(T_LAKE, ls="--", c="k", label=f"Chosen T={T_LAKE:.2f}")
ax.set_xlabel("NDWI_ice threshold (T)")
ax.set_ylabel("Score on training pixels")
ax.set_title("Index Threshold Sensitivity (Training Set)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "threshold_tuning_curve.png"), dpi=200, bbox_inches="tight")
plt.show()
# %% 7. Train QDA
# reg_param stabilises the covariances (bands are strongly correlated).
# Uniform priors: lakes are rare, so pixel-count priors would make QDA avoid "lake".
n_cls = len(np.unique(y_tr))
qda = QDA(reg_param=0.05, priors=np.ones(n_cls) / n_cls).fit(X_tr, y_tr)
print("QDA classes:", [CLASSES[c] for c in qda.classes_])

# %% 8. Validate both methods on independent validation pixels
pred_qda = qda.predict(X_va)
labels = [c for c in CLASSES if c in np.unique(np.r_[y_va, pred_qda])]

print("=== QDA, all classes (validation) ===")
print(classification_report(y_va, pred_qda, labels=labels,
                            target_names=[CLASSES[c] for c in labels], zero_division=0))
print("confusion matrix (rows = reference, cols = QDA), order:", [CLASSES[c] for c in labels])
print(confusion_matrix(y_va, pred_qda, labels=labels))

print("=== Lake class only: both methods, training vs validation ===")
for tag, X, y in [("train", X_tr, y_tr), ("val  ", X_va, y_va)]:
    truth = y == LAKE
    for name, pred in [("threshold", lake_mask_threshold(X)), ("QDA", qda.predict(X) == LAKE)]:
        r = binary_metrics(truth, pred)
        print(f"{tag} {name:10s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items()))
# A big drop from train to val = the method does not transfer well to the other year.
# --- Validation Confusion Matrix & Method Comparison Plot ---
cm = confusion_matrix(y_va, pred_qda, labels=labels, normalize="true")
class_names = [CLASSES[c] for c in labels]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: Normalized Confusion Matrix
im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=1)
axes[0].set_xticks(range(len(labels))); axes[0].set_xticklabels(class_names, rotation=20)
axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(class_names)
axes[0].set_xlabel("Predicted class"); axes[0].set_ylabel("Reference class")
axes[0].set_title("QDA Normalized Confusion Matrix (Validation)")
for r_idx in range(len(labels)):
    for c_idx in range(len(labels)):
        val = cm[r_idx, c_idx]
        axes[0].text(c_idx, r_idx, f"{val:.2f}", ha="center", va="center",
                     color="white" if val > 0.5 else "black", fontsize=9)
fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

# Right: Threshold vs. QDA Lake Validation Metrics
truth_va = y_va == LAKE
m_thr = binary_metrics(truth_va, lake_mask_threshold(X_va))
m_qda = binary_metrics(truth_va, pred_qda == LAKE)

metric_keys = ["precision", "recall", "F1", "IoU"]
x = np.arange(len(metric_keys))
w = 0.35
axes[1].bar(x - w/2, [m_thr[k] for k in metric_keys], width=w, label="Index Threshold", color="#4ea8de")
axes[1].bar(x + w/2, [m_qda[k] for k in metric_keys], width=w, label="QDA", color="#0077b6")
axes[1].set_xticks(x); axes[1].set_xticklabels(metric_keys)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("Score")
axes[1].set_title("Lake Detection: Threshold vs. QDA (Validation)")
axes[1].grid(axis="y", alpha=0.3)
axes[1].legend()

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "validation_comparison.png"), dpi=200, bbox_inches="tight")
plt.show()
# %% 9. Lake area for ALL scenes (cloudy ones included: 0 km2 is still a result)
# %% 9. Lake area & individual lake counts for ALL scenes
results = {}
individual_rows = []
lake_col = list(qda.classes_).index(LAKE)
lake_records_all = []

for i, path in enumerate(tif_files):
    sr, res = load(path)
    H, W = sr.shape[1:]
    valid_2d = sr[0] > 0
    valid = valid_2d.ravel()
    F = features(sr)
    px = res ** 2 / 1e6

    P = proba_chunked(qda, F)
    hard = qda.classes_[P.argmax(1)]
    p_lake = P[:, lake_col]

    area = lambda mask: float((mask & valid).sum() * px)
    cloud_frac = float(((hard == CLOUD) & valid).sum() / max(valid.sum(), 1))

    # 2D masks for connected-component lake counting
    thr_mask_2d = (lake_mask_threshold(F) & valid).reshape(H, W)
    qda_mask_2d = ((p_lake > 0.5) & valid).reshape(H, W)
    geo = get_geo(path)
    for _name, _m in [("threshold", thr_mask_2d), ("QDA", qda_mask_2d)]:
        lake_records_all += lake_records(_m, geo, i, meta[i][0], meta[i][1], _name, px)

    thr_lakes = measure_individual_lakes(thr_mask_2d, px)
    qda_lakes = measure_individual_lakes(qda_mask_2d, px)

    # Save every individual lake's area
    for method_name, lake_areas in [("threshold", thr_lakes), ("QDA", qda_lakes)]:
        for rank, a_km2 in enumerate(lake_areas, start=1):
            individual_rows.append([i, meta[i][0], meta[i][1], method_name, rank, round(float(a_km2), 6)])

    r = dict(
        year=meta[i][0], month=meta[i][1], cloud_frac=cloud_frac,
        thr=area(lake_mask_threshold(F)),
        thr_lo=area(lake_mask_threshold(F, t_lake=T_LAKE + T_DELTA)),
        thr_hi=area(lake_mask_threshold(F, t_lake=T_LAKE - T_DELTA)),
        thr_count=len(thr_lakes),
        qda=area(p_lake > 0.5),
        qda_lo=area(p_lake > 0.8),
        qda_hi=area(p_lake > 0.2),
        qda_count=len(qda_lakes),
        qda_max=float(qda_lakes[0]) if len(qda_lakes) else 0.0,
        qda_med=float(np.median(qda_lakes)) if len(qda_lakes) else 0.0,
    )
    results[i] = r
    flag = "  <-- lower bound (cloudy)" if cloud_frac > CLOUD_FLAG else ""
    print(f"[{i}] {r['year']}-{r['month']:02d}  "
          f"thr: {r['thr']:.2f} km2 ({r['thr_count']} lakes) | "
          f"QDA: {r['qda']:.2f} km2 ({r['qda_count']} lakes, max={r['qda_max']:.2f} km2) | "
          f"cloud {100 * cloud_frac:.0f}%{flag}")

# Save scene-level summary CSV
with open(os.path.join(OUT_DIR, "lake_area.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scene", "year", "month", "thr_km2", "thr_lo", "thr_hi", "thr_count",
                "qda_km2", "qda_lo", "qda_hi", "qda_count", "qda_max_km2", "qda_med_km2",
                "est_cloud_fraction"])
    for i, r in results.items():
        w.writerow([i, r["year"], r["month"],
                    round(r["thr"], 4), round(r["thr_lo"], 4), round(r["thr_hi"], 4), r["thr_count"],
                    round(r["qda"], 4), round(r["qda_lo"], 4), round(r["qda_hi"], 4), r["qda_count"],
                    round(r["qda_max"], 4), round(r["qda_med"], 4), round(r["cloud_frac"], 4)])

# Save per-lake table (one row per detected lake)
with open(os.path.join(OUT_DIR, "individual_lakes.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scene", "year", "month", "method", "lake_rank", "area_km2"])
    w.writerows(individual_rows)

# Melt-season curves: Area (Threshold & QDA), Lake Count (QDA), and Cloud Fraction
fig, axes = plt.subplots(1, 4, figsize=(19, 4))
for ax, key, title in [(axes[0], "thr", "Index threshold area"), (axes[1], "qda", "QDA area")]:
    for year in sorted({r["year"] for r in results.values()}):
        rows = sorted([r for r in results.values() if r["year"] == year], key=lambda r: r["month"])
        mo = np.array([r["month"] for r in rows])
        a = np.array([r[key] for r in rows])
        lo = np.array([r[key + "_lo"] for r in rows])
        hi = np.array([r[key + "_hi"] for r in rows])
        eb = ax.errorbar(mo, a, yerr=[np.clip(a - lo, 0, None), np.clip(hi - a, 0, None)],
                         marker="o", capsize=3, label=str(year))
        flagged = np.array([r["cloud_frac"] > CLOUD_FLAG for r in rows])
        ax.plot(mo[flagged], a[flagged], "o", ms=10, mfc="white", mec=eb[0].get_color())
    ax.set_title(title); ax.set_xlabel("month"); ax.set_ylabel("lake area (km$^2$)")
    ax.legend()

for year in sorted({r["year"] for r in results.values()}):
    rows = sorted([r for r in results.values() if r["year"] == year], key=lambda r: r["month"])
    mo = np.array([r["month"] for r in rows])
    cnt = np.array([r["qda_count"] for r in rows])
    flagged = np.array([r["cloud_frac"] > CLOUD_FLAG for r in rows])
    line = axes[2].plot(mo, cnt, marker="o", label=str(year))
    axes[2].plot(mo[flagged], cnt[flagged], "o", ms=10, mfc="white", mec=line[0].get_color())
axes[2].set_title(f"Lake count (QDA, >= {MIN_LAKE_PIXELS} px)"); axes[2].set_xlabel("month")
axes[2].set_ylabel("number of lakes"); axes[2].legend()

for year in sorted({r["year"] for r in results.values()}):
    rows = sorted([r for r in results.values() if r["year"] == year], key=lambda r: r["month"])
    axes[3].plot([r["month"] for r in rows], [100 * r["cloud_frac"] for r in rows],
                 marker="s", label=str(year))
axes[3].set_title("Estimated cloud fraction (QDA)"); axes[3].set_xlabel("month")
axes[3].set_ylabel("%"); axes[3].legend()

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "lake_area_curves.png"), dpi=200)
plt.show()
# %% 9b. Export lake coordinates (CSV) and lake outlines (GeoJSON)
CSV_COLS = ["scene", "year", "month", "method", "lake_rank", "n_pixels", "area_km2",
            "x", "y", "xmin", "ymin", "xmax", "ymax",          # in the scene's own CRS (metres)
            "lon", "lat", "lon_min", "lat_min", "lon_max", "lat_max",   # WGS84 degrees
            "crs"]
NATIVE = ("x", "y", "xmin", "ymin", "xmax", "ymax")
DEGREES = ("lon", "lat", "lon_min", "lat_min", "lon_max", "lat_max")


def fmt(rec, col):
    v = rec[col]
    if col in NATIVE:
        return round(v, 1)
    if col in DEGREES:
        return round(v, 6)
    if col == "area_km2":
        return round(v, 6)
    return v


for method in ("QDA", "threshold"):
    rows = [r for r in lake_records_all if r["method"] == method]
    tag = method.lower()

    with open(os.path.join(OUT_DIR, f"lake_coordinates_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in rows:
            w.writerow([fmt(r, c) for c in CSV_COLS])

    features_gj = [{"type": "Feature",
                    "properties": {c: fmt(r, c) for c in CSV_COLS},
                    "geometry": r["geometry"]} for r in rows]
    with open(os.path.join(OUT_DIR, f"lakes_{tag}.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "name": f"lakes_{tag}",
                   "features": features_gj}, f)
    print(f"{method}: {len(rows)} lakes -> lake_coordinates_{tag}.csv, lakes_{tag}.geojson")

# %% 10. QDA class maps for ALL scenes (downsampled x4, display only)
cmap = ListedColormap(MAP_COLORS)
ncol = 5
nrow = int(np.ceil(len(tif_files) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
axes = np.atleast_1d(axes).ravel()
for ax in axes:
    ax.axis("off")
for ax, i in zip(axes, range(len(tif_files))):
    sr, _ = load(tif_files[i])
    sr = sr[:, ::4, ::4]
    pred = qda.predict(features(sr)).reshape(sr.shape[1:])
    ax.imshow(pred, cmap=cmap, vmin=0, vmax=len(MAP_COLORS) - 1, interpolation="nearest")
    ax.set_title(f"[{i}] {meta[i][0]}-{meta[i][1]:02d}", fontsize=9)
fig.suptitle("QDA: gray = snow/ice, cyan = slush, blue = lake, red = cloud")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "qda_class_maps.png"), dpi=200)
plt.show()

# %% 10b. Side-by-side comparison: RGB vs Threshold vs QDA on peak-melt scenes
COMPARE_SCENES = [2, 7]  # Peak summer in Year 1 and Year 2
fig, axes = plt.subplots(len(COMPARE_SCENES), 3, figsize=(13, 4.5 * len(COMPARE_SCENES)))
axes = np.atleast_2d(axes)

for row, idx in enumerate(COMPARE_SCENES):
    sr, _ = load(tif_files[idx])
    sr_sub = sr[:, ::2, ::2]  # x2 downsample for fast plotting
    H_s, W_s = sr_sub.shape[1:]
    F_s = features(sr_sub)

    thr_map = lake_mask_threshold(F_s).reshape(H_s, W_s)
    qda_map = (qda.predict(F_s) == LAKE).reshape(H_s, W_s)

    axes[row, 0].imshow(rgb_for_display(sr_sub))
    axes[row, 0].set_title(f"[{idx}] {meta[idx][0]}-{meta[idx][1]:02d} RGB")

    axes[row, 1].imshow(thr_map, cmap="Blues", vmin=0, vmax=1)
    axes[row, 1].set_title("Index Threshold Lake Mask")

    axes[row, 2].imshow(qda_map, cmap="Blues", vmin=0, vmax=1)
    axes[row, 2].set_title("QDA Lake Mask")

for ax in axes.ravel():
    ax.axis("off")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "method_comparison_maps.png"), dpi=200, bbox_inches="tight")
plt.show()

#%%
# %% Quick SWIR verification of scene [9] 2025-09 and its validation polygons
idx = 9
sr, _ = load(tif_files[idx])
b2, b3, b4, b8, b8a, b11, b12 = sr
ndsi = (b3 - b11) / (b3 + b11 + 1e-8)

# False-color SWIR composite: R=B11, G=B8, B=B4 (snow/ice = cyan, water clouds = white/pink, lakes = black)
swir_rgb = np.clip(np.stack([b11 / 0.50, b8 / 0.95, b4 / 0.95], axis=-1), 0, 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 11), sharex=True, sharey=True)

axes[0, 0].imshow(rgb_for_display(sr))
axes[0, 0].set_title(f"[{idx}] {meta[idx][0]}-{meta[idx][1]:02d} True-Color RGB")

axes[0, 1].imshow(swir_rgb)
axes[0, 1].set_title("SWIR False Color (R=B11, G=B8, B=B4)\nCyan = snow/ice | White/pink = water cloud")

im1 = axes[1, 0].imshow(b11, cmap="magma", vmin=0, vmax=0.45)
axes[1, 0].set_title("B11 (SWIR reflectance)\n(Train clouds > 0.15, snow/ice < 0.13)")
fig.colorbar(im1, ax=axes[1, 0], fraction=0.046, pad=0.04)

im2 = axes[1, 1].imshow(ndsi, cmap="RdYlBu", vmin=0.3, vmax=1.0)
axes[1, 1].set_title("NDSI = (B3 - B11) / (B3 + B11)\n(Train clouds < 0.70, snow/ice > 0.75)")
fig.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.04)

# Overlay existing validation polygons on all 4 panels
val_9 = [r for r in val_records if r["scene"] == idx]
for ax in axes.ravel():
    for r in val_9:
        ax.add_patch(MplPolygon(r["verts"], closed=True, fill=False,
                                ec=COLORS[r["cls"]], lw=2))
    ax.axis("off")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "scene9_swir_verify.png"), dpi=200, bbox_inches="tight")
plt.show()

# Print mean B11 and NDSI inside each validation polygon in scene [9]
for k, r in enumerate(val_9):
    rr, cc = polygon_pixels(r["verts"], sr.shape[1:])
    print(f"Polygon {k} ({CLASSES[r['cls']]}): n_px={len(rr)}, "
          f"mean B11={b11[rr, cc].mean():.3f}, mean NDSI={ndsi[rr, cc].mean():.3f}")