from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from treeco.utils.allometry import TreeAllometry


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

HEIGHT_CLASS_MIDPOINTS = {
    0: 2.5,
    1: 7.5,
    2: 12.5,
    3: 17.5,
}

SEQ_RATE = 0.02
CO2_FACTOR = 44.0 / 12.0


# =========================================================
# Select valid measurements
# =========================================================

def positive_float(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan

    if not np.isfinite(value) or value <= 0:
        return np.nan

    return value


def select_dbh(row):

    for column in [
        "DBH_CM_OBSERVED",
        "DBH_CM",
    ]:

        value = positive_float(row.get(column))

        if np.isfinite(value):
            return value, "observed"

    value = positive_float(row.get("DBH_CM_FINAL"))

    if np.isfinite(value):
        return value, "model_or_final"

    return np.nan, "missing"


def select_height(row):

    columns = [
        ("TREE_HEIGHT_IN_METERS_CLEAN", "measured"),
        ("ESTIMATED_TREE_HEIGHT_CLEAN", "estimated"),
    ]

    for column, source in columns:

        value = positive_float(row.get(column))

        if np.isfinite(value):
            return value, source

    # Use the ML prediction only if accepted.

    accepted = str(
        row.get("HEIGHT_PRED_ACCEPTED", "")
    ).strip().lower()

    if accepted not in {"true", "1", "1.0", "yes"}:
        return np.nan, "missing"

    height_class = pd.to_numeric(
        row.get("HEIGHT_CLASS_PRED_IDX"),
        errors="coerce",
    )

    if pd.notna(height_class):

        height = HEIGHT_CLASS_MIDPOINTS.get(
            int(height_class),
            np.nan,
        )

        if np.isfinite(height):
            return height, "model"

    return np.nan, "missing"


# =========================================================
# Original TreeCo carbon stock
# =========================================================

def original_treeco_carbon(D, H):

    coefficient = 0.0577 if H < 28 else 0.0346

    return coefficient * H**2 * D * 0.25


# =========================================================
# Corrected NHM carbon stock
# =========================================================

def corrected_nhm_carbon(D, H):

    coefficient = 0.0577 if D < 28 else 0.0346

    return coefficient * D**2 * H * 0.25


# =========================================================
# Compare models for one image
# =========================================================

def compare_row(row, model):

    D, dbh_source = select_dbh(row)
    H, height_source = select_height(row)

    result = {
        "ID": row["ID"],
        "IMAGE_ID": row.get("IMAGE_ID"),
        "TREE_TYPE": row.get("TREE_TYPE"),
        "OTHER_TREE": row.get("OTHER_TREE"),
        "DBH_CM_USED": D,
        "HEIGHT_M_USED": H,
        "DBH_SOURCE": dbh_source,
        "HEIGHT_SOURCE": height_source,
    }

    if not np.isfinite(D) or not np.isfinite(H):

        result["status"] = "missing_dimensions"

        return result

    # Model 1: original implementation

    result["carbon_m1_kg"] = original_treeco_carbon(D, H)

    # Model 2: corrected NHM

    result["carbon_m2_kg"] = corrected_nhm_carbon(D, H)

    # Model 3: new allometry

    estimate = model.estimate(
        diameter_cm=D,
        height_m=H,
        tree_type=row.get("TREE_TYPE"),
        other_tree=row.get("OTHER_TREE"),
    )

    result.update(estimate)

    if estimate["status"] == "ok":

        result["carbon_m3_kg"] = estimate[
            "carbon_stock_kg"
        ]

    return result


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Compare TreeCo allometric models."
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--outdir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    args.outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        args.manifest,
        low_memory=False,
    )

    model = TreeAllometry()

    print(f"\nImage entries: {len(df)}")
    print(f"Unique tree entries: {df['ID'].nunique()}")

    # =====================================================
    # Image-level comparison
    # =====================================================

    results = []

    for _, row in df.iterrows():

        results.append(
            compare_row(row, model)
        )

    image_results = pd.DataFrame(results)

    image_results.to_csv(
        args.outdir / "allometry_comparison_image.csv",
        index=False,
    )

    print("\n=== IMAGE-LEVEL STATUS ===")

    print(
        image_results["status"]
        .value_counts(dropna=False)
    )

    # =====================================================
    # Retain the same images for all three models
    # =====================================================

    valid = image_results[
        (image_results["status"] == "ok")
        & image_results["carbon_m1_kg"].notna()
        & image_results["carbon_m2_kg"].notna()
        & image_results["carbon_m3_kg"].notna()
    ].copy()

    valid["outside_dbh_range"] = (
        ~valid["within_dbh_range"].astype(bool)
    )

    # =====================================================
    # Aggregate to tree level
    # =====================================================

    trees = valid.groupby("ID").agg(

        TREE_TYPE=("TREE_TYPE", "first"),
        OTHER_TREE=("OTHER_TREE", "first"),

        scientific_name=("scientific_name", "first"),
        genus=("genus", "first"),

        dbh_cm=("DBH_CM_USED", "mean"),
        height_m=("HEIGHT_M_USED", "mean"),

        n_images=("ID", "size"),

        wood_density_kg_m3=(
            "wood_density_kg_m3", "first"
        ),

        wood_density_match_type=(
            "wood_density_match_type", "first"
        ),

        allometry_match_type=(
            "allometry_match_type", "first"
        ),

        equation_species=("equation_species", "first"),

        carbon_m1_kg=("carbon_m1_kg", "mean"),
        carbon_m2_kg=("carbon_m2_kg", "mean"),
        carbon_m3_kg=("carbon_m3_kg", "mean"),

        outside_dbh_range=("outside_dbh_range", "any"),

    ).reset_index()

    # =====================================================
    # Compare carbon stock
    # =====================================================

    trees["difference_m3_m1_kg"] = (
        trees["carbon_m3_kg"]
        - trees["carbon_m1_kg"]
    )

    trees["difference_m3_m2_kg"] = (
        trees["carbon_m3_kg"]
        - trees["carbon_m2_kg"]
    )

    trees["ratio_m3_m1"] = (
        trees["carbon_m3_kg"]
        / trees["carbon_m1_kg"]
    )

    trees["ratio_m3_m2"] = (
        trees["carbon_m3_kg"]
        / trees["carbon_m2_kg"]
    )

    # =====================================================
    # Sequestration for each model
    # =====================================================

    for model_id in ["m1", "m2", "m3"]:

        trees[f"sequestration_{model_id}_kg_c_yr"] = (
            trees[f"carbon_{model_id}_kg"] * SEQ_RATE
        )

        trees[f"sequestration_{model_id}_kg_co2_yr"] = (
            trees[f"sequestration_{model_id}_kg_c_yr"]
            * CO2_FACTOR
        )

    trees.to_csv(
        args.outdir / "allometry_comparison_tree.csv",
        index=False,
    )

    # =====================================================
    # Diagnostics
    # =====================================================

    print("\n=== TREE-LEVEL COVERAGE ===")

    print(f"Original trees: {df['ID'].nunique()}")
    print(f"Comparable trees: {len(trees)}")

    coverage = 100 * len(trees) / df["ID"].nunique()

    print(f"Comparable coverage: {coverage:.2f}%")

    print("\n=== ALLOMETRIC MODEL COUNTS ===")

    print(
        trees["allometry_match_type"]
        .value_counts()
    )

    print("\n=== WOOD DENSITY MATCH COUNTS ===")

    print(
        trees["wood_density_match_type"]
        .value_counts()
    )

    print("\n=== DBH CALIBRATION RANGE ===")

    print(
        trees["outside_dbh_range"]
        .value_counts()
    )

    # =====================================================
    # Aggregate carbon totals
    # =====================================================

    summary = []

    for model_id in ["m1", "m2", "m3"]:

        carbon = trees[f"carbon_{model_id}_kg"]

        summary.append({

            "model": model_id.upper(),

            "n_trees": len(trees),

            "total_carbon_tonnes":
                carbon.sum() / 1000,

            "mean_carbon_kg":
                carbon.mean(),

            "median_carbon_kg":
                carbon.median(),

            "total_sequestration_tonnes_c_yr":
                trees[
                    f"sequestration_{model_id}_kg_c_yr"
                ].sum() / 1000,

            "total_sequestration_tonnes_co2_yr":
                trees[
                    f"sequestration_{model_id}_kg_co2_yr"
                ].sum() / 1000,

        })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        args.outdir / "allometry_comparison_summary.csv",
        index=False,
    )

    print("\n=== CARBON STOCK COMPARISON ===")

    print(
        summary.round(3).to_string(index=False)
    )

    print("\n=== RELATIVE CARBON DIFFERENCES ===")

    print(
        trees[
            ["ratio_m3_m1", "ratio_m3_m2"]
        ].describe().round(3)
    )

    print("\n=== OUTPUT DIRECTORY ===")

    print(args.outdir.resolve())


if __name__ == "__main__":
    main()
