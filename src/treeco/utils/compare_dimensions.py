import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from treeco.utils.allometry import TreeAllometry
from treeco.utils.dimensions import TreeDimensions

from treeco.utils.compare_allometry import (
    compare_row,
    select_dbh,
    select_height,
)


def main():

    parser = argparse.ArgumentParser(
        description="Compare original and improved tree dimensions."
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

    args.outdir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        args.manifest,
        low_memory=False,
    )

    allometry = TreeAllometry()

    dimensions = TreeDimensions(manifest)

    dimensions.print_calibration()

    results = []

    # =====================================================
    # Calculate all four models
    # =====================================================

    for _, row in manifest.iterrows():

        # Existing M1, M2 and M3 calculations
        result = compare_row(row, allometry)

        D_original, _ = select_dbh(row)
        H_original, _ = select_height(row)

        # Improved dimensional estimates
        improved = dimensions.estimate(
            row,
            original_dbh=D_original,
            original_height=H_original,
        )

        result.update(improved)

        result["carbon_m4_kg"] = np.nan
        result["within_dbh_range_m4"] = np.nan

        if not improved["dimensions_valid"]:

            result["status_m4"] = "invalid_dimensions"

            results.append(result)
            continue

        estimate = allometry.estimate(
            diameter_cm=improved["dbh_cm_m4"],
            height_m=improved["height_m_m4"],
            tree_type=row.get("TREE_TYPE"),
            other_tree=row.get("OTHER_TREE"),
        )

        result["status_m4"] = estimate["status"]

        if estimate["status"] == "ok":

            result["carbon_m4_kg"] = (
                estimate["carbon_stock_kg"]
            )

            result["within_dbh_range_m4"] = (
                estimate["within_dbh_range"]
            )

        results.append(result)

    images = pd.DataFrame(results)

    images.to_csv(
        args.outdir / "dimensions_comparison_image.csv",
        index=False,
    )

    print("\n=== M4 IMAGE-LEVEL STATUS ===")
    print(images["status_m4"].value_counts())

    # =====================================================
    # Compare models using identical images
    # =====================================================

    carbon_columns = [
        "carbon_m1_kg",
        "carbon_m2_kg",
        "carbon_m3_kg",
        "carbon_m4_kg",
    ]

    common = images.dropna(
        subset=carbon_columns
    ).copy()

    common["outside_dbh_range_m4"] = (
        ~common["within_dbh_range_m4"].astype(bool)
    )

    trees = common.groupby("ID").agg(

        TREE_TYPE=("TREE_TYPE", "first"),
        OTHER_TREE=("OTHER_TREE", "first"),

        dbh_original=("DBH_CM_USED", "mean"),
        height_original=("HEIGHT_M_USED", "mean"),

        dbh_improved=("dbh_cm_m4", "mean"),
        height_improved=("height_m_m4", "mean"),

        carbon_m1_kg=("carbon_m1_kg", "mean"),
        carbon_m2_kg=("carbon_m2_kg", "mean"),
        carbon_m3_kg=("carbon_m3_kg", "mean"),
        carbon_m4_kg=("carbon_m4_kg", "mean"),

        outside_dbh_range_m4=(
            "outside_dbh_range_m4", "any"
        ),

    ).reset_index()

    trees["ratio_m4_m3"] = (
        trees["carbon_m4_kg"]
        / trees["carbon_m3_kg"]
    )

    trees["difference_m4_m3_kg"] = (
        trees["carbon_m4_kg"]
        - trees["carbon_m3_kg"]
    )

    trees.to_csv(
        args.outdir / "dimensions_comparison_tree.csv",
        index=False,
    )

    # =====================================================
    # Carbon stock comparison
    # =====================================================

    summary = []

    for model_id in ["m1", "m2", "m3", "m4"]:

        carbon = trees[f"carbon_{model_id}_kg"]

        summary.append({
            "model": model_id.upper(),
            "n_trees": len(trees),
            "total_carbon_tonnes": carbon.sum() / 1000,
            "mean_carbon_kg": carbon.mean(),
            "median_carbon_kg": carbon.median(),
            "sequestration_tonnes_c_yr":
                carbon.sum() * 0.02 / 1000,
            "sequestration_tonnes_co2_yr":
                carbon.sum() * 0.02 * (44 / 12) / 1000,
        })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        args.outdir / "dimensions_comparison_summary.csv",
        index=False,
    )

    print("\n=== FOUR-MODEL CARBON COMPARISON ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== M4 / M3 RATIOS ===")
    print(trees["ratio_m4_m3"].describe().round(3))

    # =====================================================
    # Quality-control diagnostics
    # =====================================================

    print("\n=== QUALITY CONTROL FLAGS ===")

    flagged = images[
        images["quality_flags"].ne("")
    ]

    print(
        flagged.groupby("quality_flags")["ID"]
        .nunique()
        .sort_values(ascending=False)
    )

    # =====================================================
    # Full M4 dataset, including newly estimable trees
    # =====================================================

    m4_images = images[
        images["status_m4"].eq("ok")
    ].copy()

    m4_trees = (
        m4_images.groupby("ID")["carbon_m4_kg"]
        .mean()
        .reset_index()
    )

    m4_trees.to_csv(
        args.outdir / "dimensions_m4_all_trees.csv",
        index=False,
    )

    print("\n=== FULL M4 DATASET ===")

    print(f"Total entries: {manifest['ID'].nunique()}")
    print(f"M4 estimated trees: {len(m4_trees)}")

    print(
        f"Coverage: "
        f"{100 * len(m4_trees) / manifest['ID'].nunique():.2f}%"
    )

    print(
        f"Total carbon: "
        f"{m4_trees['carbon_m4_kg'].sum()/1000:.3f} tonnes"
    )

    # =====================================================
    # Extrapolation sensitivity
    # =====================================================

    print("\n=== M4 CALIBRATION SENSITIVITY ===")

    for label, subset in [

        ("All comparable trees", trees),

        (
            "Within DBH calibration",
            trees[~trees["outside_dbh_range_m4"]],
        ),

        (
            "Outside DBH calibration",
            trees[trees["outside_dbh_range_m4"]],
        ),

    ]:

        print(
            f"{label}: "
            f"{len(subset)} trees | "
            f"{subset['carbon_m4_kg'].sum()/1000:.3f} tonnes C"
        )

    print(f"\nResults saved to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
