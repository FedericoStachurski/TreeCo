#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import branca.colormap as cm
from branca.element import Element
import folium
import numpy as np
import pandas as pd
from html import escape
import hashlib
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.parse import parse_qs, quote, urlsplit
from PIL import Image
from matplotlib import colormaps

from treeco.utils.allometry import TreeAllometry
from treeco.utils.dimensions import TreeDimensions, positive_float
from treeco.utils.growth import UrbanGrowth, calculate_sequestration
from treeco.utils.carbon_uncertainty import propagate_carbon_uncertainty
# Reuse the selectors from the validated M1–M4 comparison for numerical parity.
from treeco.utils.compare_allometry import select_dbh, select_height

# =========================================================
# Assumptions
# =========================================================

KG_CO2E_PER_KETTLE_BOIL = 0.018

HEIGHT_CLASS_MAP = {
    "<5": (2.5, 2.5),
    "0-5": (2.5, 2.5),
    "5-10": (7.5, 2.5),
    "10-15": (12.5, 2.5),
    "15-20": (17.5, 2.5),
    "20+": (22.5, 2.5),
    "15+": (17.5, 2.5),
}


# =========================================================
# Helpers
# =========================================================

def parse_original_height(value):
    """
    Interpret original CommuniMap height values.

    Examples:
        2-5       -> 3.5
        5-10      -> 7.5
        10-15     -> 12.5
        12        -> 12.0
    """
    if pd.isna(value):
        return np.nan

    s = str(value).strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    s = s.replace(",", ".")

    # Match the original dataset's open-ended categories
    if s == "10+ metres":
        return 12.5

    if s in HEIGHT_CLASS_MAP:
        return HEIGHT_CLASS_MAP[s][0]

    # Handle numerical ranges
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)",
        s
    )

    if match:
        lo = float(match.group(1))
        hi = float(match.group(2))
        return (lo + hi) / 2

    # Single numerical value
    match = re.search(r"\d+(?:\.\d+)?", s)

    return float(match.group()) if match else np.nan

def clean_species_name(x):
    if pd.isna(x):
        return "unknown"

    x = str(x).strip().lower()
    x = x.encode("ascii", "ignore").decode("ascii")
    x = re.sub(r"\(.*?\)", "", x)
    x = re.sub(r"\s+", " ", x).strip()

    if x in {"", "nan", "none", "unknown"}:
        return "unknown"

    return x


def canonical_species_group(x):
    x = clean_species_name(x)

    if "beech" in x:
        return "beech"
    if "oak" in x:
        return "oak"
    if "ash" in x:
        return "ash"
    if "lime" in x:
        return "lime"
    if "sycamore" in x:
        return "sycamore"
    if "maple" in x:
        return "maple"
    if "birch" in x:
        return "birch"
    if "pine" in x:
        return "pine"
    if any(k in x for k in ["spruce", "fir", "cedar", "cypress", "yew"]):
        return "conifer_other"

    return "unknown"


def first_non_null(series):
    s = series.dropna()
    if len(s) == 0:
        return np.nan
    return s.iloc[0]


def list_non_null(series):
    return [
        v for v in series.dropna().astype(str).tolist()
        if v.strip() and v.strip().lower() not in {"nan", "none", "null"}
    ]


def height_class_to_midpoint(label):
    if pd.isna(label):
        return np.nan, np.nan

    label = str(label).strip()

    if label in HEIGHT_CLASS_MAP:
        return HEIGHT_CLASS_MAP[label]

    return np.nan, np.nan


# =========================================================
# Core pipeline
# =========================================================

def aggregate_measurement_sources(series):
    sources = set(series.dropna().astype(str))

    # Remove missing values
    sources -= {"missing", "nan", "None", ""}

    if not sources:
        return "missing"

    if len(sources) == 1:
        return next(iter(sources))

    # Multiple sources contributed to the aggregated measurement
    return "mixed: " + ", ".join(sorted(sources))

def existing_file(value: object, dataset_dir: Path) -> Path | None:
    """Resolve only files already saved in the chosen TreeCo dataset."""
    if not isinstance(value, str) or not value.strip() or value.strip().lower() in {"nan", "none", "null"}:
        return None
    path = Path(value.strip()).expanduser()
    candidates = [path] if path.is_absolute() else [dataset_dir / path, path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def match_saved_image_outputs(df: pd.DataFrame, dataset_dir: Path) -> pd.DataFrame:
    """Match existing RGB/SAM3/depth paths to the combined manifest by IMAGE_ID.

    No inference, mask conversion, or image writing is performed here.
    """
    df = df.copy()
    if "IMAGE_ID" not in df.columns:
        raise ValueError("Combined manifest lacks IMAGE_ID; saved images cannot be matched.")
    keys = df["IMAGE_ID"].astype("string").str.strip()
    reference_path = dataset_dir / "manifests" / "tree_dataset_manifest.csv"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Original dataset manifest not found: {reference_path}")

    ref = pd.read_csv(reference_path, dtype={"IMAGE_ID": "string"}, low_memory=False)
    if "IMAGE_ID" not in ref:
        raise ValueError(f"Reference dataset manifest lacks IMAGE_ID: {reference_path}")
    ref["IMAGE_ID"] = ref["IMAGE_ID"].astype("string").str.strip()
    duplicate_count = int(ref["IMAGE_ID"].duplicated().sum())
    if duplicate_count:
        print(f"[POPUP] {duplicate_count} duplicate IMAGE_ID rows; using first matching entry")
    ref = ref.drop_duplicates("IMAGE_ID").set_index("IMAGE_ID")
    print(f"[POPUP] Matching saved images by IMAGE_ID from: {reference_path}")

    for column in ("MEDIA_SRC", "ORIGINAL_RGB_PATH", "SAM3_MASK_PATH", "DEPTH_PATH"):
        if column not in df:
            df[column] = pd.NA
        for suffix in ("_x", "_y", "__height", "__width"):
            alt = f"{column}{suffix}"
            if alt in df:
                blank = df[column].isna() | df[column].astype("string").str.strip().isin(["", "nan", "None", "null"])
                df[column] = df[column].where(~blank.fillna(True), df[alt])

        if column in ref:
            matched = keys.map(ref[column])
            if column == "MEDIA_SRC":
                blank = df[column].isna() | df[column].astype("string").str.strip().isin(["", "nan", "None", "null"])
            else:
                # Stale absolute paths are replaced with the dataset reference path.
                blank = ~df[column].map(lambda v: existing_file(v, dataset_dir) is not None)
            df[column] = df[column].where(~blank.fillna(True), matched)

    for column in ("ORIGINAL_RGB_PATH", "SAM3_MASK_PATH", "DEPTH_PATH"):
        df[column] = df[column].map(lambda v: str(path) if (path := existing_file(v, dataset_dir)) else None)
        print(f"[POPUP] {column}: {df[column].notna().sum():,}/{len(df):,} image rows with saved files")
    return df


def read_splitcp_half_width(path: Path) -> float:
    """Recover the calibrated, tree-level SplitCP radius from saved test intervals.

    Use CP_UPPER_CM - PUNCC_PRED_DBH_CM because some lower bounds are
    truncated at zero. These held-out predictions are NOT merged by ID.
    """
    results = pd.read_csv(path)
    required = {"PUNCC_PRED_DBH_CM", "CP_UPPER_CM"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"SplitCP file is missing columns: {sorted(missing)}")

    predicted = pd.to_numeric(results["PUNCC_PRED_DBH_CM"], errors="coerce")
    upper = pd.to_numeric(results["CP_UPPER_CM"], errors="coerce")
    radii = (upper - predicted).replace([np.inf, -np.inf], np.nan).dropna()
    if radii.empty or (radii <= 0).any():
        raise ValueError("SplitCP file contains no valid positive interval half-widths")

    half_width = float(radii.median())
    largest_difference = float((radii - half_width).abs().max())
    if largest_difference > 0.05:
        raise ValueError(
            "SplitCP half-width varies between rows; this is not a fixed-width "
            "SplitCP result. Do not reuse these intervals as a single calibrated radius."
        )
    print(f"[DBH SplitCP] Calibrated half-width: {half_width:.4f} cm "
          f"(from {len(radii)} saved predictions; nominal coverage 90%)")
    return half_width


def attach_dbh_conformal_intervals(agg: pd.DataFrame, half_width: float | None) -> pd.DataFrame:
    """Apply tree-level intervals only to DBH from the matching trained regressor."""
    agg = agg.copy()
    agg["DBH_CP_LOWER_CM"] = np.nan
    agg["DBH_CP_UPPER_CM"] = np.nan
    agg["DBH_CP_HALF_WIDTH_CM"] = np.nan
    agg["DBH_CP_TARGET_COVERAGE"] = np.nan

    if half_width is None:
        return agg

    # Avoid applying model residual calibration to citizen-derived DBH or
    # mixed-source tree groups, where its coverage meaning would be invalid.
    use = (
        agg["DIAMETER_SOURCE"].eq("model_inferred_dbh_final")
        & pd.to_numeric(agg["DIAMETER_CM"], errors="coerce").gt(0)
    )
    agg.loc[use, "DBH_CP_LOWER_CM"] = (
        agg.loc[use, "DIAMETER_CM"] - half_width
    ).clip(lower=0)
    agg.loc[use, "DBH_CP_UPPER_CM"] = agg.loc[use, "DIAMETER_CM"] + half_width
    agg.loc[use, "DBH_CP_HALF_WIDTH_CM"] = half_width
    agg.loc[use, "DBH_CP_TARGET_COVERAGE"] = 0.90
    print(f"[DBH SplitCP] Intervals added to {int(use.sum())} model-inferred trees "
          "(citizen-derived/mixed-source DBH excluded).")
    return agg


def estimate_m4_image(row, dimensions, allometry, growth_model):
    D_original, _ = select_dbh(row)
    H_original, _ = select_height(row)
    improved = dimensions.estimate(row, D_original, H_original)
    D = improved["dbh_cm_m4"]
    H = improved["height_m_m4"]
    result = {
        "HEIGHT_M_IMAGE": np.nan,
        "DIAMETER_CM_IMAGE": np.nan,
        "HEIGHT_SOURCE_FINAL_IMAGE": "missing",
        "DIAMETER_SOURCE_FINAL_IMAGE": "missing",
        "CARBON_STOCK_KG_IMAGE": np.nan,
        "CARBON_SEQUESTERED_KG_YR_IMAGE": np.nan,
        "SCIENTIFIC_NAME_IMAGE": None,
        "GENUS_IMAGE": None,
        "TREE_GROUP_IMAGE": None,
        "WOOD_DENSITY_KG_M3_IMAGE": np.nan,
        "ALLOMETRY_MATCH_TYPE_IMAGE": None,
        "EXPONENT_B_IMAGE": np.nan,
        "EXPONENT_C_IMAGE": np.nan,
        "OUTSIDE_DBH_RANGE_IMAGE": False,
        "GROWTH_MATCH_TYPE_IMAGE": None,
        "GROWTH_REFERENCE_IMAGE": None,
        "DIAMETER_GROWTH_CM_YR_IMAGE": np.nan,
        "HEIGHT_GROWTH_M_YR_IMAGE": np.nan,
        "QUALITY_FLAGS_IMAGE": improved["quality_flags"],
        "M4_STATUS_IMAGE": "invalid_dimensions",
    }
    if not improved["dimensions_valid"]:
        return result

    estimate = allometry.estimate(
        diameter_cm=D, height_m=H,
        tree_type=row.get("TREE_TYPE"), other_tree=row.get("OTHER_TREE"),
    )
    result["M4_STATUS_IMAGE"] = estimate["status"]
    if estimate["status"] != "ok":
        return result

    # Classify the actual source of the selected M4 dimensions, not merely
    # whether a prediction happens to exist in the manifest.
    hs = improved["height_source_m4"]
    if hs == "original_fallback":
        if np.isfinite(positive_float(row.get("ESTIMATED_TREE_HEIGHT_CLEAN"))):
            hs = "citizen_estimated"
        else:
            hs = "model_inferred_height"

    ds = improved["dbh_source_m4"]
    if ds == "original_fallback":
        observed = positive_float(row.get("DBH_CM_OBSERVED"))
        legacy = positive_float(row.get("DBH_CM"))
        final = positive_float(row.get("DBH_CM_FINAL"))
        tree_pred = positive_float(row.get("DBH_CM_TREE_PRED"))
        if np.isfinite(observed) or np.isfinite(legacy):
            ds = "observed_dbh"
        elif (np.isfinite(final) and np.isfinite(tree_pred)
              and np.isclose(D, final) and np.isclose(D, tree_pred)):
            ds = "model_inferred_dbh_final"
        else:
            ds = "model_inferred_dbh_unverified"

    carbon = float(estimate["carbon_stock_kg"])
    b = float(estimate["exponent_b"])
    c = float(estimate["exponent_c"])
    result.update({
        "HEIGHT_M_IMAGE": H,
        "DIAMETER_CM_IMAGE": D,
        "HEIGHT_SOURCE_FINAL_IMAGE": hs,
        "DIAMETER_SOURCE_FINAL_IMAGE": ds,
        "CARBON_STOCK_KG_IMAGE": carbon,
        "SCIENTIFIC_NAME_IMAGE": estimate.get("scientific_name"),
        "GENUS_IMAGE": estimate.get("genus"),
        "TREE_GROUP_IMAGE": estimate.get("tree_group"),
        "WOOD_DENSITY_KG_M3_IMAGE": estimate.get("wood_density_kg_m3", np.nan),
        "ALLOMETRY_MATCH_TYPE_IMAGE": estimate.get("allometry_match_type"),
        "EXPONENT_B_IMAGE": b,
        "EXPONENT_C_IMAGE": c,
        "OUTSIDE_DBH_RANGE_IMAGE": not estimate["within_dbh_range"],
    })
    growth, match = growth_model.lookup(
        estimate["scientific_name"], estimate["genus"], estimate["tree_group"]
    )
    result["GROWTH_MATCH_TYPE_IMAGE"] = match
    if growth is not None:
        g_D = float(growth["diameter_growth_cm_yr"])
        g_H = float(growth["height_growth_m_yr"])
        sequestration, _ = calculate_sequestration(carbon, D, H, b, c, g_D, g_H)
        result.update({
            "CARBON_SEQUESTERED_KG_YR_IMAGE": sequestration,
            "GROWTH_REFERENCE_IMAGE": growth["reference"],
            "DIAMETER_GROWTH_CM_YR_IMAGE": g_D,
            "HEIGHT_GROWTH_M_YR_IMAGE": g_H,
        })
    return result


def build_carbon_table(
    manifest_path: Path,
    pred_is_circumference: bool = False,
    dataset_dir: Path | None = None,
    image_registry: dict | None = None,
    dbh_cp_half_width: float | None = None,
    mc_samples: int = 0,
    mc_confidence: float = 0.90,
    mc_seed: int = 42,
) -> pd.DataFrame:
    if pred_is_circumference:
        raise ValueError("V2 requires DBH columns in cm, as in the M4 comparison. "
                         "Do not use --pred-is-circumference.")
    if dataset_dir is None:
        dataset_dir = Path(manifest_path).resolve().parent.parent
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    df = pd.read_csv(manifest_path, dtype={"IMAGE_ID": "string"}, low_memory=False)
    df = match_saved_image_outputs(df, dataset_dir)

    # The HTTP endpoint uses only these vetted, IMAGE_ID-indexed saved paths.
    # Keep the registry in memory. Nothing is written to a preview folder.
    if image_registry is not None:
        for image_id, rgb, sam3, depth in zip(
            df["IMAGE_ID"], df["ORIGINAL_RGB_PATH"],
            df["SAM3_MASK_PATH"], df["DEPTH_PATH"]
        ):
            if pd.notna(image_id):
                image_registry[str(image_id).strip()] = {
                    "rgb": rgb, "sam3": sam3, "depth": depth,
                }

    print(f"Loaded manifest: {manifest_path}")
    print(f"Image-level rows: {len(df)}")
    print(f"Unique tree IDs / entries: {df['ID'].nunique()}")

    dimensions = TreeDimensions(df)
    dimensions.print_calibration()
    allometry = TreeAllometry()
    growth_model = UrbanGrowth()

    results = pd.DataFrame([
        estimate_m4_image(row, dimensions, allometry, growth_model)
        for _, row in df.iterrows()
    ], index=df.index)
    for column in results.columns:
        df[column] = results[column]

    print("\n[M4] Image-level status:")
    print(df["M4_STATUS_IMAGE"].value_counts().to_string())

    df["HEIGHT_MODEL_INFERRED_IMAGE"] = df["HEIGHT_SOURCE_FINAL_IMAGE"].str.startswith("model_inferred")
    df["DIAMETER_MODEL_INFERRED_IMAGE"] = df["DIAMETER_SOURCE_FINAL_IMAGE"].str.startswith("model_inferred")
    df["CO2_SEQUESTERED_KG_YR_IMAGE"] = df["CARBON_SEQUESTERED_KG_YR_IMAGE"] * (44.0 / 12.0)
    df["KETTLE_BOILS_PER_YEAR_IMAGE"] = df["CO2_SEQUESTERED_KG_YR_IMAGE"] / KG_CO2E_PER_KETTLE_BOIL

    # =========================================================
    # Preserve image-level information for popup visualisations
    # =========================================================

    # Each dict carries an original IMAGE_ID and its saved model outputs;
    # aggregation keeps images paired with the correct masks/depth maps.
    df["POPUP_IMAGE"] = [
        {
            "image_id": str(image_id),
            "url": url if isinstance(url, str) else None,
            "has_rgb": isinstance(rgb, str),
            "has_sam3": isinstance(sam3, str) and isinstance(rgb, str),
            "has_depth": isinstance(depth, str),
        }
        for image_id, url, rgb, sam3, depth in zip(
            df["IMAGE_ID"], df["MEDIA_SRC"],
            df["ORIGINAL_RGB_PATH"], df["SAM3_MASK_PATH"], df["DEPTH_PATH"]
        )
    ]

    agg = (
        df.groupby("ID", dropna=False)
        .agg(
            LATITUDE=("LATITUDE", "first"),
            LONGITUDE=("LONGITUDE", "first"),
            TREE_TYPE=("TREE_TYPE", first_non_null),
            TREE_SPECIES_LABEL=("TREE_SPECIES_LABEL", first_non_null),

            HEIGHT_M=("HEIGHT_M_IMAGE", "mean"),
            DIAMETER_CM=("DIAMETER_CM_IMAGE", "mean"),

            CARBON_STOCK_KG=("CARBON_STOCK_KG_IMAGE", "mean"),

            CARBON_SEQUESTERED_KG_YR=("CARBON_SEQUESTERED_KG_YR_IMAGE", "mean"),

            CO2_SEQUESTERED_KG_YR=("CO2_SEQUESTERED_KG_YR_IMAGE", "mean"),

            KETTLE_BOILS_PER_YEAR=("KETTLE_BOILS_PER_YEAR_IMAGE", "mean"),
            N_CARBON_IMAGES=("CARBON_STOCK_KG_IMAGE", "count"),
            N_SEQUESTRATION_IMAGES=("CARBON_SEQUESTERED_KG_YR_IMAGE", "count"),
            SCIENTIFIC_NAME=("SCIENTIFIC_NAME_IMAGE", aggregate_measurement_sources),
            GENUS=("GENUS_IMAGE", aggregate_measurement_sources),
            TREE_GROUP=("TREE_GROUP_IMAGE", aggregate_measurement_sources),
            WOOD_DENSITY_KG_M3=("WOOD_DENSITY_KG_M3_IMAGE", "mean"),
            ALLOMETRY_MATCH_TYPE=("ALLOMETRY_MATCH_TYPE_IMAGE", aggregate_measurement_sources),
            EXPONENT_B=("EXPONENT_B_IMAGE", "mean"),
            EXPONENT_C=("EXPONENT_C_IMAGE", "mean"),
            OUTSIDE_DBH_RANGE=("OUTSIDE_DBH_RANGE_IMAGE", "any"),
            GROWTH_MATCH_TYPE=("GROWTH_MATCH_TYPE_IMAGE", aggregate_measurement_sources),
            GROWTH_REFERENCE=("GROWTH_REFERENCE_IMAGE", aggregate_measurement_sources),
            DIAMETER_GROWTH_CM_YR=("DIAMETER_GROWTH_CM_YR_IMAGE", "mean"),
            HEIGHT_GROWTH_M_YR=("HEIGHT_GROWTH_M_YR_IMAGE", "mean"),
            QUALITY_FLAGS=("QUALITY_FLAGS_IMAGE", aggregate_measurement_sources),
            M4_STATUS=("M4_STATUS_IMAGE", aggregate_measurement_sources),
            N_IMAGES=("IMAGE_ID", "nunique"),
            IMAGE_IDS=("IMAGE_ID", list_non_null),
            IMAGE_URLS=("MEDIA_SRC", list_non_null),
            POPUP_IMAGES=("POPUP_IMAGE", list),

            HEIGHT_SOURCE=(
                "HEIGHT_SOURCE_FINAL_IMAGE",
                aggregate_measurement_sources
            ),

            DIAMETER_SOURCE=(
                "DIAMETER_SOURCE_FINAL_IMAGE",
                aggregate_measurement_sources
            ),

            HEIGHT_MODEL_INFERRED=("HEIGHT_MODEL_INFERRED_IMAGE", "any"),
            DIAMETER_MODEL_INFERRED=("DIAMETER_MODEL_INFERRED_IMAGE", "any"),
        )
        .reset_index()
    )

    agg["SEQ_RATE_YR"] = agg["CARBON_SEQUESTERED_KG_YR"] / agg["CARBON_STOCK_KG"].where(agg["CARBON_STOCK_KG"].gt(0))
    agg["CARBON_MODEL"] = "M4"
    agg["SEQUESTRATION_MODEL"] = "differential_growth"

    agg["SPECIES_CLEAN"] = agg["TREE_SPECIES_LABEL"].apply(clean_species_name)
    agg["SPECIES_GROUP"] = agg["SPECIES_CLEAN"].apply(canonical_species_group)

    agg["HAS_MODEL_INFERENCE"] = (agg["HEIGHT_MODEL_INFERRED"]
                                   |agg["DIAMETER_MODEL_INFERRED"])

    # SplitCP is calibrated at tree level, AFTER aggregation across images.
    # Neither saved .npy files nor the popup image server are changed.
    agg = attach_dbh_conformal_intervals(agg, dbh_cp_half_width)

    # Retain DBH SplitCP intervals only. Old carbon bounds assumed a
    # linear DBH dependence and fixed sequestration rate; they are invalid
    # for M4. Monte Carlo uncertainty will be integrated separately.
    agg["CARBON_UNCERTAINTY_METHOD"] = "not yet propagated"
    if mc_samples:
        print(f"[MC] Running {mc_samples:,} conditional draws per tree")
        agg = propagate_carbon_uncertainty(
            df, agg, dimensions, cp_radius=dbh_cp_half_width,
            n_samples=mc_samples, confidence=mc_confidence, seed=mc_seed,
        )
        for item in agg.attrs['mc_summary']:
            if item['scope'] == 'all_valid':
                print(f"[MC] {item['metric']}: central={item['central']/1000:,.3f}; "
                      f"{100*mc_confidence:g}% scenario interval "
                      f"{item['lower']/1000:,.3f}–{item['upper']/1000:,.3f} (tonnes or tonnes/year)")

    print(f"[M4] Total carbon stock: {agg['CARBON_STOCK_KG'].sum()/1000:,.3f} t C")
    print(f"[M4] Total sequestration: {agg['CARBON_SEQUESTERED_KG_YR'].sum()/1000:,.3f} t C/year")
    print(f"[M4] Total CO2 sequestration: {agg['CO2_SEQUESTERED_KG_YR'].sum()/1000:,.3f} t CO2/year")

    print("\n" + "=" * 60)
    print("TREE MEASUREMENT SOURCES")
    print("=" * 60)

    valid = agg[
        agg["CARBON_SEQUESTERED_KG_YR"].notna()
    ]

    print("\nHeight sources:")
    print(valid["HEIGHT_SOURCE"].value_counts())

    print("\nDiameter sources:")
    print(valid["DIAMETER_SOURCE"].value_counts())

    print("\nSource combinations:")
    print(
        valid.groupby(
            ["HEIGHT_SOURCE", "DIAMETER_SOURCE"]
        ).size().sort_values(ascending=False)
    )

    print("\nTotal valid trees:", len(valid))
    print(
        "Trees with AI inference:",
        valid["HAS_MODEL_INFERENCE"].sum()
    )

    print(f"Entry-level rows: {len(agg)}")
    print("Valid carbon rows:", int(agg["CARBON_STOCK_KG"].notna().sum()))
    print("Valid sequestration rows:", int(agg["CARBON_SEQUESTERED_KG_YR"].notna().sum()))

    return agg

def render_saved_image(image_id: str, kind: str, registry: dict) -> tuple[bytes, str] | None:
    """Render ONE selected photograph/mask/depth into RAM on HTTP request.

    This function never writes files and never executes an ML model.
    """
    item = registry.get(image_id)
    if item is None or kind not in {"original", "sam3", "depth"}:
        return None
    rgb_file = item.get("rgb")

    if kind == "original":
        if not rgb_file:
            return None
        path = Path(rgb_file)
        # The original JPG or PNG can be streamed directly, without conversions.
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return path.read_bytes(), mime
        with Image.open(path) as src:
            with BytesIO() as result:
                src.convert("RGB").save(result, "JPEG", quality=85)
                return result.getvalue(), "image/jpeg"

    source = item.get(kind)
    if not source:
        return None
    values = np.squeeze(np.load(source, allow_pickle=False))
    if values.ndim != 2:
        raise ValueError(f"Expected 2D saved {kind} map, got shape {values.shape}")

    if kind == "sam3":
        if not rgb_file:
            return None
        with Image.open(rgb_file) as rgb:
            image = rgb.convert("RGB")
        image.thumbnail((840, 840), Image.Resampling.LANCZOS)
        mask = Image.fromarray((np.nan_to_num(values) > 0).astype("uint8") * 255)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        green = Image.new("RGB", image.size, (0, 255, 100))
        result_image = Image.composite(Image.blend(image, green, 0.5), image, mask)
    else:
        # Resize the 2D float field BEFORE applying a colourmap, for speed.
        depth_float = np.asarray(values, dtype=np.float32)
        finite = depth_float[np.isfinite(depth_float)]
        if finite.size == 0:
            return None
        low, high = np.percentile(finite, (2, 98))
        depth_float = np.nan_to_num(depth_float, nan=low, posinf=high, neginf=low)
        depth_image = Image.fromarray(depth_float, mode="F")
        depth_image.thumbnail((840, 840), Image.Resampling.BILINEAR)
        depth_small = np.asarray(depth_image, dtype=np.float32)
        depth_small = np.clip((depth_small - low) / max(high - low, 1e-6), 0, 1)
        colours = (colormaps["turbo"](depth_small)[..., :3] * 255).astype(np.uint8)
        result_image = Image.fromarray(colours, mode="RGB")

    with BytesIO() as out:
        result_image.save(out, format="JPEG", quality=80)
        return out.getvalue(), "image/jpeg"


def serve_map(out_map: Path, registry: dict, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve saved map and on-demand layers via localhost; no preview files."""
    @lru_cache(maxsize=64)
    def get_cached_image(image_id: str, kind: str):
        return render_saved_image(image_id, kind, registry)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            if parsed.path in {"/", "/map", f"/{out_map.name}"}:
                contents = out_map.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            elif parsed.path == "/image":
                query = parse_qs(parsed.query)
                image_id = query.get("image_id", [""])[0]
                kind = query.get("kind", [""])[0]
                if image_id not in registry or kind not in {"original", "sam3", "depth"}:
                    self.send_error(404, "Image not found in current dataset")
                    return
                try:
                    rendered = (
                        render_saved_image(image_id, kind, registry)
                        if kind == "original" else get_cached_image(image_id, kind)
                    )
                except Exception as exc:
                    print(f"[POPUP] Failed to render {kind} for {image_id}: {exc}")
                    self.send_error(500, "Could not read saved image")
                    return
                if rendered is None:
                    self.send_error(404, f"No saved {kind} result for {image_id}")
                    return
                contents, mime = rendered
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "private, max-age=3600")
            else:
                self.send_error(404)
                return
            self.send_header("Content-Length", str(len(contents)))
            self.end_headers()
            try:
                self.wfile.write(contents)
            except (BrokenPipeError, ConnectionResetError):
                pass

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        raise RuntimeError(f"Cannot start localhost image server on {host}:{port}: {exc}") from exc
    print(f"\n[MAP] Open in your browser: http://{host}:{port}/", flush=True)
    print("[MAP] SAM3 overlays / depth maps are loaded ONLY when clicked.", flush=True)
    print("[MAP] No preview folders or extra image files. Press Ctrl+C to stop the server.", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[MAP] Server stopped.")
    finally:
        server.server_close()


def make_image_scroller(image_items, color, server_base_url):

    # =========================================================
    # Prepare images and associated SAM3 / Depth outputs
    # =========================================================

    if not isinstance(image_items, list):
        return ""

    images = [
        item for item in image_items
        if isinstance(item, dict)
        and item.get("image_id") not in {None, "", "<NA>"}
        and (item.get("has_rgb") or isinstance(item.get("url"), str))
    ]

    if not images:
        return ""

    uid = hashlib.md5(
        "|".join(item["image_id"] for item in images).encode()
    ).hexdigest()[:10]

    slides = []
    n = len(images)

    for i, item in enumerate(images):

        image_id = quote(item["image_id"], safe="")
        original_url = (
            f"{server_base_url}/image?image_id={image_id}&kind=original"
            if item.get("has_rgb") else item.get("url", "")
        )
        url_html = escape(original_url, quote=True)

        # Only store URLs in the HTML: .npy arrays are never loaded at map-build time.
        sources = [("Original", original_url)]
        if item.get("has_sam3"):
            sources.append(("SAM3", f"{server_base_url}/image?image_id={image_id}&kind=sam3"))
        if item.get("has_depth"):
            sources.append(("Depth Anything", f"{server_base_url}/image?image_id={image_id}&kind=depth"))

        # =====================================================
        # Buttons to switch between visualisations
        # =====================================================

        buttons_html = "".join(
            f'<button type="button" '
            f'data-src="{escape(src, quote=True)}" '
            'onclick="var slide=this.closest(\'.tree-slide\');'
            'slide.querySelector(\'.tree-photo\').src=this.dataset.src;'
            'slide.querySelector(\'.tree-photo-link\').href=this.dataset.src;" '
            'style="'
            'padding:8px 12px;'
            'border:1px solid #555;'
            'border-radius:7px;'
            'background:#f0f0f0;'
            'font-weight:bold;'
            'cursor:pointer;'
            '">'
            f'{escape(label)}</button>'
            for label, src in sources
        )

        prev_i = (i - 1) % n
        next_i = (i + 1) % n

        slide_id = f"tree-slider-{uid}-{i}"
        slide = f"""
        <div
            id="{slide_id}"
            class="tree-slide"
            style="
                min-width:100%;
                width:100%;
                flex:0 0 100%;
                scroll-snap-align:start;
                position:relative;
                box-sizing:border-box;
            "
        >

            <a
                class="tree-photo-link"
                href="{url_html}"
                target="_blank"
                style="display:block;"
            >
                <img
                    class="tree-photo"
                    loading="lazy"
                    src="{url_html}"
                    style="
                        width:100%;
                        height:470px;
                        object-fit:cover;
                        display:block;
                        border-radius:12px;
                        border:3px solid {color};
                        box-sizing:border-box;
                    "
                >
            </a>

            <div
                style="
                    position:absolute;
                    top:12px;
                    right:12px;
                    background:rgba(0,0,0,0.65);
                    color:white;
                    border-radius:14px;
                    padding:4px 9px;
                    font-size:12px;
                    font-weight:700;
                "
            >
                {i + 1} / {n}
            </div>

            <a
                href="#tree-slider-{uid}-{prev_i}"
                style="
                    position:absolute;
                    left:10px;
                    top:50%;
                    transform:translateY(-50%);
                    width:34px;
                    height:34px;
                    line-height:31px;
                    border-radius:50%;
                    background:rgba(0,0,0,0.55);
                    color:white;
                    font-size:25px;
                    font-weight:bold;
                    text-decoration:none;
                    text-align:center;
                "
            >
                &#8249;
            </a>

            <a
                href="#tree-slider-{uid}-{next_i}"
                style="
                    position:absolute;
                    right:10px;
                    top:50%;
                    transform:translateY(-50%);
                    width:34px;
                    height:34px;
                    line-height:31px;
                    border-radius:50%;
                    background:rgba(0,0,0,0.55);
                    color:white;
                    font-size:25px;
                    font-weight:bold;
                    text-decoration:none;
                    text-align:center;
                "
            >
                &#8250;
            </a>

            <!-- ===================================== -->
            <!-- SAM3 / DEPTH VISUALISATION BUTTONS   -->
            <!-- ===================================== -->

            <div style="
                display:flex;
                justify-content:center;
                gap:8px;
                margin-top:12px;
                margin-bottom:12px;
                flex-wrap:wrap;
            ">
                {buttons_html}
            </div>

        </div>
        """

        slides.append(slide)

    return f"""
    <div
        style="
            margin-top:12px;
            width:100%;
        "
    >

        <div
            style="
                width:100%;
                display:flex;
                overflow-x:auto;
                scroll-snap-type:x mandatory;
                scroll-behavior:smooth;
                border-radius:12px;
            "
        >
            {''.join(slides)}
        </div>

        <div
            style="
                text-align:center;
                margin-top:6px;
                font-size:12px;
                color:#666;
            "
        >
            Scroll / swipe to view images
        </div>

    </div>
    """

def make_popup_html(row, colormap, server_base_url):
    c_seq = row["CARBON_SEQUESTERED_KG_YR"]

    color = colormap(c_seq)

    img_html = make_image_scroller(
        row.get("POPUP_IMAGES", []),
        color,
        server_base_url,
    )

    # Display the calibrated interval where DBH comes from the model.
    cp_lower = row.get("DBH_CP_LOWER_CM", np.nan)
    cp_upper = row.get("DBH_CP_UPPER_CM", np.nan)
    dbh = row.get("DIAMETER_CM", np.nan)
    if pd.notna(cp_lower) and pd.notna(cp_upper):
        diameter_html = f'<div><b>Model DBH:</b> {dbh:.1f} cm</div>'
        dbh_cp_html = (
            f'<div style="margin:7px 0;padding:9px;background:#edf7ed;'
            f'border-left:4px solid #389b59;border-radius:4px;">'
            f'<b>DBH SplitCP interval (90% target):</b><br>'
            f'{cp_lower:.1f}–{cp_upper:.1f} cm</div>'
        )
    else:
        diameter_html = f'<div><b>Diameter:</b> {dbh:.1f} cm</div>'
        dbh_cp_html = ""

    carbon_display = f"{c_seq:,.2f} kg C / yr"
    carbon_label = "Differential growth model · uncertainty not yet propagated"
    def mc_interval_html(metric, unit):
        lo = row.get(f"{metric}_MC_LOWER", np.nan)
        hi = row.get(f"{metric}_MC_UPPER", np.nan)
        if pd.notna(lo) and pd.notna(hi):
            return (f'<div style="font-size:13px;color:#666;">'
                    f'{100*row["MC_CONFIDENCE"]:g}% scenario interval: '
                    f'{lo:,.2f}–{hi:,.2f} {unit}</div>')
        return ""
    seq_lower = row.get("CARBON_SEQUESTERED_KG_YR_MC_LOWER", np.nan)
    seq_upper = row.get("CARBON_SEQUESTERED_KG_YR_MC_UPPER", np.nan)
    confidence = row.get("MC_CONFIDENCE", np.nan)
    seq_mc_html = ""
    if all(pd.notna(v) and np.isfinite(v) for v in (c_seq, seq_lower, seq_upper, confidence)) and seq_lower <= seq_upper:
        carbon_label = f"{100*confidence:g}% Monte Carlo sensitivity interval (not calibrated coverage)"
        if seq_lower <= c_seq <= seq_upper:
            plus = f"{seq_upper - c_seq:,.2f}"
            minus = f"{c_seq - seq_lower:,.2f}"
            if plus == minus:
                carbon_display = f"{c_seq:,.2f} ± {plus} kg C / yr"
            else:
                carbon_display = (
                    f'<span style="display:inline-flex;align-items:center;gap:5px;white-space:nowrap;">'
                    f'<span>{c_seq:,.2f}</span>'
                    f'<span style="display:inline-flex;flex-direction:column;font-size:0.65em;'
                    f'line-height:1.1;text-align:left;color:{color};">'
                    f'<span>+{plus}</span><span>−{minus}</span></span></span>'
                    f' <span style="white-space:nowrap;font-size:0.75em;">kg C / yr</span>'
                )
        else:
            # A deterministic estimate need not lie inside a simulated quantile interval.
            # Preserve the actual interval rather than inventing positive error bars.
            seq_mc_html = (
                f'<div style="font-size:19px;font-weight:800;color:#333;margin-top:3px;">'
                f'[{seq_lower:,.2f}, {seq_upper:,.2f}] kg C / yr</div>'
            )
    stock_mc_html = mc_interval_html("CARBON_STOCK_KG", "kg C")
    co2_mc_html = mc_interval_html("CO2_SEQUESTERED_KG_YR", "kg CO₂ / yr")
    stock = row.get("CARBON_STOCK_KG", np.nan)
    co2 = row.get("CO2_SEQUESTERED_KG_YR", np.nan)
    scientific_name = escape(str(row.get("SCIENTIFIC_NAME", "unknown")))
    genus = escape(str(row.get("GENUS", "unknown")))
    density = row.get("WOOD_DENSITY_KG_M3", np.nan)
    density_html = (f'<div><b>Wood density:</b> {density:.0f} kg/m³</div>'
                    if pd.notna(density) else "")
    growth_match = escape(str(row.get("GROWTH_MATCH_TYPE", "unavailable")))
    allometry_match = escape(str(row.get("ALLOMETRY_MATCH_TYPE", "unavailable")))
    range_html = ('<div style="color:#995500;"><b>DBH outside equation calibration range</b></div>'
                  if row.get("OUTSIDE_DBH_RANGE", False) else "")
    quality = str(row.get("QUALITY_FLAGS", "missing"))
    quality_html = (f'<div style="color:#995500;"><b>Quality flags:</b> {escape(quality)}</div>'
                    if quality not in {"missing", "", "nan", "None"} else "")

    carbon_cp_html = f"""
    <div style="text-align:center; margin-bottom:12px;">
        <div style="font-size:26px; font-weight:900; color:{color};">
            {carbon_display}
        </div>
        {seq_mc_html}
        <div style="font-size:13px; color:#666; margin-top:4px;">
            {carbon_label}
        </div>
    </div>
    """

    return f"""
    <div style="width:375px; font-family:Arial, sans-serif;">

        {carbon_cp_html}


        <div style="font-size:14px; text-align:center; margin-bottom:10px;">
            Estimates from {int(row.get("N_CARBON_IMAGES", 1))} valid image row(s)
        </div>


        <div><b>ID:</b> {row.get("ID")}</div>
        <div><b>Species:</b> {escape(str(row.get("TREE_TYPE", "unknown")))}</div>
        <div><b>Scientific name:</b> {scientific_name}</div>
        <div><b>Genus:</b> {genus}</div>
        <div><b>Height:</b> {row.get("HEIGHT_M", np.nan):.1f} m</div>
        {diameter_html}
        {dbh_cp_html}
        <div><b>Height source:</b> {row.get("HEIGHT_SOURCE")}</div>
        <div><b>Diameter source:</b> {row.get("DIAMETER_SOURCE")}</div>

        <hr>
        <div><b>Carbon stock:</b> {stock:.2f} kg C</div>
        {stock_mc_html}
        <div><b>Annual CO₂ sequestration:</b> {co2:.2f} kg CO₂ / yr</div>
        {co2_mc_html}
        {density_html}
        <div><b>Allometry match:</b> {allometry_match}</div>
        <div><b>Growth match:</b> {growth_match}</div>
        <div><b>DBH growth:</b> {row.get("DIAMETER_GROWTH_CM_YR", np.nan):.3f} cm / yr</div>
        <div><b>Height growth:</b> {row.get("HEIGHT_GROWTH_M_YR", np.nan):.3f} m / yr</div>
        {range_html}
        {quality_html}
        {img_html}
    </div>
    """

def marker_radius(value, vmin, vmax):
    if pd.isna(value):
        return 5.0

    return max(
        5.0,
        min(
            14.0,
            5.0 + 9.0 * ((value - vmin) / (vmax - vmin + 1e-9)),
        ),
    )


def build_map(df: pd.DataFrame, out_html: Path, server_base_url: str):
    df_map = df[
        df["LATITUDE"].notna()
        & df["LONGITUDE"].notna()
        & df["CARBON_SEQUESTERED_KG_YR"].notna()
    ].copy()

    print(f"Entry-level rows going into map: {len(df_map)}")

    if df_map.empty:
        print("No valid rows for map.")
        return

    m = folium.Map(
        location=[55.8642, -4.2518],
        zoom_start=11,
        tiles="Esri.WorldGrayCanvas",
    )

    # Make only the basemap grayscale
    gray_map_css = """
    <style>
    .leaflet-tile-pane {
        filter: grayscale(100%) brightness(105%) contrast(90%);
    }
    </style>
    """

    m.get_root().header.add_child(
        Element(gray_map_css)
)

    vmin = float(df_map["CARBON_SEQUESTERED_KG_YR"].min())
    vmax = float(df_map["CARBON_SEQUESTERED_KG_YR"].max())

    if vmin == vmax:
        vmax = vmin + 1e-6

    colormap = cm.LinearColormap(
        colors=["green", "yellow", "orange", "red"],
        vmin=vmin,
        vmax=vmax,
    )

    # colormap.caption = "Carbon sequestered (kg C / year)"
    # colormap.add_to(m)



    # =========================================================
    # CUSTOM MAP LEGEND — Carbon + AI inference
    # =========================================================

    n_inferred = int(df_map["HAS_MODEL_INFERENCE"].sum())
    n_not_inferred = len(df_map) - n_inferred

    midpoint = (vmin + vmax) / 2

    map_legend_html = f"""
    <div style="
        position:fixed;
        top:20px;
        right:20px;
        width:450px;
        max-width:calc(100vw - 40px);
        box-sizing:border-box;
        z-index:99999;
        background:rgba(255,255,255,0.97);
        padding:20px;
        border-radius:14px;
        border-right: 6px solid green;
        border:2px solid #333;
        box-shadow:0 4px 18px rgba(0,0,0,0.3);
        font-family:Arial,sans-serif;
    ">

        <!-- CARBON COLOUR BAR -->

        <div style="
            font-size:22px;
            font-weight:900;
            margin-bottom:5px;
        ">
            Estimated Carbon Sequestration
        </div>

        <div style="
            font-size:17px;
            font-weight:bold;
            margin-bottom:12px;
        ">
            kg C / year
        </div>

        <div style="
            width:100%;
            height:30px;
            border-radius:5px;
            border:2px solid #333;
            box-sizing:border-box;
            background:linear-gradient(
                to right,
                green 0%,
                yellow 33.33%,
                orange 66.67%,
                red 100%
            );
        "></div>

        <div style="
            display:flex;
            justify-content:space-between;
            font-size:18px;
            font-weight:900;
            margin-top:7px;
        ">
            <span>{vmin:.1f}</span>
            <span>{midpoint:.1f}</span>
            <span>{vmax:.1f}</span>
        </div>

        <!-- SEPARATOR -->

        <hr style="
            border:0;
            border-top:2px solid #ddd;
            margin:16px 0;
        ">

        <!-- AI INFERENCE LEGEND -->

        <div style="
            font-size:20px;
            font-weight:900;
            margin-bottom:14px;
        ">
            Tree Measurement Sources
        </div>

        <div style="
            display:flex;
            align-items:center;
            gap:12px;
            margin-bottom:12px;
            font-size:17px;
            font-weight:bold;
        ">
            <span style="
                display:inline-block;
                width:19px;
                height:19px;
                flex-shrink:0;
                border-radius:50%;
                background:#61b84b;
                border:4px solid black;
            "></span>

            Inferred height and/or DBH ({n_inferred})
        </div>

        <div style="
            display:flex;
            align-items:center;
            gap:12px;
            font-size:17px;
            font-weight:bold;
        ">
            <span style="
                display:inline-block;
                width:19px;
                height:19px;
                flex-shrink:0;
                border-radius:50%;
                background:#61b84b;
                border:2px solid white;
                outline:1px solid #aaa;
            "></span>

            Observed (est./mea.) dimensions ({n_not_inferred})
        </div>

        <div style="
            font-size:14px;
            margin-top:15px;
            color:#555;
        ">
            Circle colour and size indicate estimated carbon sequestration.
        </div>

    </div>
    """

    m.get_root().html.add_child(Element(map_legend_html))

    for _, row in df_map.iterrows():
        seq = float(row["CARBON_SEQUESTERED_KG_YR"])
        color = colormap(seq)
        inferred = bool(row["HAS_MODEL_INFERENCE"])

        folium.CircleMarker(
            location=[row["LATITUDE"], row["LONGITUDE"]],
            radius=marker_radius(seq, vmin, vmax),
            # Highlight model-inferred measurements
            color="#000000" if inferred else "#ffffff",
            weight=3.5 if inferred else 1.0,
            fill=True,
            fill_color=color,
            fill_opacity=0.85 if inferred else 0.55,
            popup=folium.Popup(
            make_popup_html(row, colormap, server_base_url),
            max_width=420,
        ),
        ).add_to(m)

    # Summary covers only the entries actually displayed on the map.
    total_stock = df_map["CARBON_STOCK_KG"].sum()
    total_c = df_map["CARBON_SEQUESTERED_KG_YR"].sum()
    total_co2 = total_c * (44.0 / 12.0)
    total_kettles = total_co2 / KG_CO2E_PER_KETTLE_BOIL
    print(f"[MAP] Mapped stock: {total_stock/1000:,.3f} t C; "
          f"mapped sequestration: {total_co2/1000:,.3f} t CO2/year")

    mc_totals = {item['metric']: item for item in df.attrs.get('mc_summary', [])
                 if item['scope'] == 'mapped'}
    def total_mc_html(metric, unit):
        item = mc_totals.get(metric)
        if item is None:
            return ""
        return (f'<span style="font-size:13px;color:#278b46;">'
                f'{100*item["confidence"]:g}% scenario interval: '
                f'{item["lower"]/1000:,.3f}–{item["upper"]/1000:,.3f} {unit}</span><br>')
    mc_note = ("Conditional Monte Carlo sensitivity intervals; not calibrated carbon coverage."
               if mc_totals else "Carbon uncertainty not yet propagated.")
    stock_total_mc = total_mc_html("CARBON_STOCK_KG", "t C")
    seq_total_mc = total_mc_html("CARBON_SEQUESTERED_KG_YR", "t C/yr")
    co2_total_mc = total_mc_html("CO2_SEQUESTERED_KG_YR", "t CO₂/yr")
    summary_html = f"""
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        width: 330px;
        z-index: 9999;
        font-size: 15px;
        background-color: white;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 0 15px rgba(0,0,0,0.25);
        border: 2px solid #333;
        border-left: 6px solid green;
        font-family: Arial, sans-serif;
    ">
        <div style="font-size:18px; font-weight:800; margin-bottom:10px;">
            Carbon estimates from {len(df_map)} tree entries
        </div>
        <div style="font-size:12px;color:#666;margin-bottom:8px;">
            M4 urban allometry and differential growth. {mc_note}
        </div>

        <b>Total carbon stock:</b><br>
        {total_stock/1000:,.3f} tonnes C<br>{stock_total_mc}<br>

        <b>Total C sequestration:</b><br>
        {total_c/1000:,.3f} tonnes C / year<br>{seq_total_mc}<br>

        <b>Total CO₂ sequestration:</b><br>
        {total_co2/1000:,.3f} tonnes CO₂ / year<br>{co2_total_mc}<br>

        <b>Kettle boils equivalent (illustrative):</b><br>
        {total_kettles:,.0f} kettle boils / year
    </div>
    """

    m.get_root().html.add_child(Element(summary_html))
    m.save(str(out_html))

    print(f"Saved map to: {out_html}")


# =========================================================
# CLI
# =========================================================

def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Compute TreeCo M4 carbon stock and differential sequestration from a combined "
            "image-level inferred height + width manifest, aggregated to entry/tree level."
        )
    )

    ap.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Combined manifest with inferred heights and widths.",
    )

    ap.add_argument(
        "--dataset-dir", "--dataset_dir",
        dest="dataset_dir",
        required=True,
        type=Path,
        help="Built TreeCo dataset folder containing manifests/, original_rgb/, sam3_largest_tree_masks/, depth_maps/.",
    )

    ap.add_argument(
        "--serve",
        action="store_true",
        help="After building the map, run a localhost server for on-demand SAM3/depth layers.",
    )

    ap.add_argument("--port", type=int, default=8765, help="Localhost map port (default: 8765).")

    ap.add_argument(
        "--dbh-conformal-csv", "--dbh_conformal_csv",
        dest="dbh_conformal_csv", type=Path, default=None,
        help="Saved tree-level puncc_split_tree_predictions.csv for the SAME "
             "DBH model used in width inference. Apply fixed-width 90%% SplitCP "
             "intervals to model-inferred DBH only.",
    )

    ap.add_argument(
        "--outdir",
        default=None,
        type=Path,
        help="Output directory. Default: manifest parent.",
    )

    ap.add_argument(
        "--csv-name",
        default="tree_carbon_estimates_entry_level_v2.csv",
    )

    ap.add_argument(
        "--map-name",
        default="tree_carbon_sequestration_map_v2.html",
    )

    ap.add_argument(
        "--pred-is-circumference",
        action="store_true",
        help=(
            "Legacy option; not supported in V2 because the M4 selectors require DBH in cm."
        ),
    )

    ap.add_argument("--mc-samples", type=int, default=0,
                    help="Number of conditional Monte Carlo samples per tree (0 disables).")
    ap.add_argument("--mc-confidence", type=float, default=0.90,
                    help="Central interval probability for the assumed simulation distributions.")
    ap.add_argument("--mc-seed", type=int, default=42)
    args = ap.parse_args()
    if args.mc_samples < 0 or args.mc_samples == 1 or not 0 < args.mc_confidence < 1:
        ap.error("--mc-samples must be 0 or >=2, and 0 < --mc-confidence < 1")
    if args.mc_samples and args.dbh_conformal_csv is None:
        ap.error("--mc-samples requires --dbh-conformal-csv for model DBH scenario bounds")
    return args


def main():
    args = parse_args()

    outdir = args.outdir if args.outdir is not None else args.manifest.parent
    outdir.mkdir(parents=True, exist_ok=True)

    dbh_cp_half_width = (
        read_splitcp_half_width(args.dbh_conformal_csv)
        if args.dbh_conformal_csv is not None else None
    )

    image_registry = {}
    df = build_carbon_table(
        manifest_path=args.manifest,
        pred_is_circumference=args.pred_is_circumference,
        dataset_dir=args.dataset_dir,
        image_registry=image_registry,
        dbh_cp_half_width=dbh_cp_half_width,
        mc_samples=args.mc_samples,
        mc_confidence=args.mc_confidence,
        mc_seed=args.mc_seed,
    )

    out_csv = outdir / args.csv_name
    out_map = outdir / args.map_name

    df.to_csv(out_csv, index=False)
    print(f"Saved carbon table to: {out_csv}")
    if args.mc_samples:
        pd.DataFrame(df.attrs['mc_summary']).to_csv(outdir / 'carbon_mc_summary.csv', index=False)
        (outdir / 'carbon_mc_assumptions.json').write_text(
            json.dumps(df.attrs['mc_assumptions'], indent=2) + '\n', encoding='utf-8')
        print(f"[MC] Saved summary and assumptions to {outdir}")

    build_map(df, out_map, f"http://127.0.0.1:{args.port}")

    preview_cols = [
        "ID",
        "SPECIES_GROUP",
        "N_IMAGES",
        "HEIGHT_M",
        "DIAMETER_CM",
        "DBH_CP_LOWER_CM",
        "DBH_CP_UPPER_CM",
        "CARBON_STOCK_KG",
        "CARBON_SEQUESTERED_KG_YR",
        "CO2_SEQUESTERED_KG_YR",
        "KETTLE_BOILS_PER_YEAR",
        "HEIGHT_SOURCE",
        "DIAMETER_SOURCE",
    ]

    preview_cols = [c for c in preview_cols if c in df.columns]

    print("\nPreview:")
    print(df[preview_cols].head(10).to_string(index=False))

    if args.serve:
        serve_map(out_map, image_registry, port=args.port)
    else:
        print("\n[MAP] Layer images require the localhost server. Use --serve to enable SAM3/depth buttons.")


if __name__ == "__main__":
    main()
