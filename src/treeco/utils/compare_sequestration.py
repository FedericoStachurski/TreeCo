import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from treeco.utils.allometry import TreeAllometry


ROOT = Path(__file__).resolve().parents[3]

RESOURCE_DIR = ROOT / "resources" / "allometry"

BASELINE_RATE = 0.02

CO2_FACTOR = 44 / 12


# =========================================================
# Growth rate lookup
# =========================================================

class UrbanGrowth:

    # Genera provisionally assigned to the
    # smaller/slower-growing broadleaf group.
    SMALL_BROADLEAF_GENERA = {
        "crataegus",
        "ilex",
        "corylus",
        "malus",
        "pyrus",
        "cotoneaster",
        "sambucus",
        "cornus",
        "buxus",
        "euonymus",
        "ligustrum",
        "syringa",
    }

    def __init__(self):

        self.data = pd.read_csv(
            RESOURCE_DIR / "glasgow_urban_growth_rates.csv"
        )

        self.species = {
            row["scientific_name"].lower(): row
            for _, row in self.data.iterrows()
        }

        self.genera = {
            row["genus"].lower(): row
            for _, row in self.data.iterrows()
        }

        # Median growth rates from the four Glasgow species
        self.broadleaf_growth = {
            "diameter_growth_cm_yr": float(
                self.data["diameter_growth_cm_yr"].median()
            ),
            "height_growth_m_yr": float(
                self.data["height_growth_m_yr"].median()
            ),
            "diameter_growth_dbh_cm_yr": float(
                self.data["diameter_growth_dbh_cm_yr"].median()
            ),
            "reference": (
                "Median of Glasgow species growth rates "
                "from Vaz Monteiro et al. 2017"
            ),
        }

        # Provisional assumptions for smaller broadleaf trees
        self.small_broadleaf_growth = {
            "diameter_growth_cm_yr": 0.35,
            "height_growth_m_yr": 0.15,
            "diameter_growth_dbh_cm_yr": 0.35,
            "reference": "TreeCo small broadleaf assumption",
        }

        # Provisional assumptions for conifers
        self.conifer_growth = {
            "diameter_growth_cm_yr": 0.35,
            "height_growth_m_yr": 0.20,
            "diameter_growth_dbh_cm_yr": 0.35,
            "reference": "TreeCo conifer growth assumption",
        }

    @staticmethod
    def normalise(value):

        if pd.isna(value):
            return ""

        return str(value).strip().lower()

    def lookup(
        self,
        scientific_name,
        genus,
        tree_group,
    ):

        species = self.normalise(scientific_name)
        genus = self.normalise(genus)
        tree_group = self.normalise(tree_group)

        # 1. Exact Glasgow species growth rate
        if species in self.species:

            return (
                self.species[species],
                "exact_species",
            )

        # 2. Glasgow genus-level proxy
        if genus in self.genera:

            return (
                self.genera[genus],
                "genus_proxy",
            )

        # 3. Conifer fallback
        if tree_group == "conifer":

            return (
                self.conifer_growth,
                "general_conifer",
            )

        # 4. Small-stature broadleaf fallback
        if (
            tree_group == "broadleaf"
            and genus in self.SMALL_BROADLEAF_GENERA
        ):

            return (
                self.small_broadleaf_growth,
                "small_broadleaf",
            )

        # 5. General Glasgow broadleaf fallback
        if tree_group == "broadleaf":

            return (
                self.broadleaf_growth,
                "general_broadleaf",
            )

        # Unsupported tree forms
        return None, "unavailable"


# =========================================================
# Calculate annual growth-based carbon accumulation
# =========================================================

def calculate_sequestration(
    carbon,
    D,
    H,
    b,
    c,
    growth_D,
    growth_H,
):
    """
    Estimate annual carbon sequestration using the
    time derivative of the allometric carbon stock equation.

    Returns
    -------
    carbon_sequestered : float
        Carbon sequestration in kg C/year.

    relative_rate : float
        Relative carbon accumulation rate in year^-1.
    """

    values = [carbon, D, H, b, c, growth_D, growth_H]

    if not np.all(np.isfinite(values)):
        return np.nan, np.nan

    if D <= 0 or H <= 0 or carbon < 0:
        return np.nan, np.nan

    # Contribution from diameter growth
    r_D = b * growth_D / D

    # Contribution from height growth
    r_H = c * growth_H / H

    # Total relative carbon accumulation rate
    relative_rate = r_D + r_H

    # Annual carbon sequestration
    carbon_sequestered = carbon * relative_rate

    return carbon_sequestered, relative_rate


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Compare fixed and growth-based sequestration."
    )

    parser.add_argument(
        "--comparison",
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

    df = pd.read_csv(
        args.comparison,
        low_memory=False,
    )

    df = df[df["status_m4"].eq("ok")].copy()

    allometry = TreeAllometry()
    growth_model = UrbanGrowth()

    results = []

    # =====================================================
    # Image-level sequestration
    # =====================================================

    for _, row in df.iterrows():

        D = row["dbh_cm_m4"]
        H = row["height_m_m4"]

        carbon = row["carbon_m4_kg"]

        estimate = allometry.estimate(
            diameter_cm=D,
            height_m=H,
            tree_type=row["TREE_TYPE"],
            other_tree=row.get("OTHER_TREE"),
        )

        if estimate["status"] != "ok":

            raise RuntimeError(
                f"Cannot reproduce M4 estimate: {row['ID']}"
            )

        # Check that the current allometry reproduces M4
        if not np.isclose(
            carbon,
            estimate["carbon_stock_kg"],
        ):

            raise RuntimeError(
                f"M4 carbon mismatch: {row['ID']}"
            )

        growth, match_type = growth_model.lookup(
            estimate["scientific_name"],
            estimate["genus"],
            estimate["tree_group"],
        )

        baseline = BASELINE_RATE * carbon

        result = {
            "ID": row["ID"],
            "IMAGE_ID": row.get("IMAGE_ID"),
            "TREE_TYPE": row["TREE_TYPE"],
            "OTHER_TREE": row.get("OTHER_TREE"),

            "scientific_name": estimate["scientific_name"],
            "genus": estimate["genus"],

            "dbh_cm": D,
            "height_m": H,

            "carbon_stock_kg": carbon,

            "sequestration_baseline_kg_c_yr": baseline,

            "growth_match_type": match_type,

            "growth_reference": None,

            "diameter_growth_cm_yr": np.nan,
            "height_growth_m_yr": np.nan,

            "relative_growth_rate": np.nan,

            "sequestration_growth_kg_c_yr": np.nan,

            "sequestration_growth_alternative_kg_c_yr":
                np.nan,

            # Retain the baseline where growth is unavailable
            "sequestration_hybrid_kg_c_yr": baseline,

            "current_outside_dbh_range":
                not estimate["within_dbh_range"],

            "future_outside_dbh_range": np.nan,
        }

        if growth is not None:

            growth_D = growth["diameter_growth_cm_yr"]

            growth_H = growth["height_growth_m_yr"]

            b = estimate["exponent_b"]
            c = estimate["exponent_c"]

            sequestration, rate = calculate_sequestration(
                carbon,
                D,
                H,
                b,
                c,
                growth_D,
                growth_H,
            )

            alternative, _ = calculate_sequestration(
                carbon,
                D,
                H,
                b,
                c,
                growth["diameter_growth_dbh_cm_yr"],
                growth_H,
            )

            future_D = D + growth_D

            result.update({

                "growth_reference":
                    growth["reference"],

                "diameter_growth_cm_yr": growth_D,

                "height_growth_m_yr": growth_H,

                "relative_growth_rate": rate,

                "sequestration_growth_kg_c_yr":
                    sequestration,

                "sequestration_growth_alternative_kg_c_yr":
                    alternative,

                "sequestration_hybrid_kg_c_yr":
                    sequestration,

                "future_outside_dbh_range":
                    not (
                        estimate["dbh_min_cm"]
                        <= future_D
                        <= estimate["dbh_max_cm"]
                    ),
            })

        results.append(result)

    images = pd.DataFrame(results)

    images.to_csv(
        args.outdir / "sequestration_image.csv",
        index=False,
    )

    # =====================================================
    # Aggregate to tree level
    # =====================================================

    trees = images.groupby("ID").agg(

        TREE_TYPE=("TREE_TYPE", "first"),

        scientific_name=("scientific_name", "first"),

        genus=("genus", "first"),

        dbh_cm=("dbh_cm", "mean"),

        height_m=("height_m", "mean"),

        carbon_stock_kg=("carbon_stock_kg", "mean"),

        growth_match_type=("growth_match_type", "first"),

        sequestration_baseline_kg_c_yr=(
            "sequestration_baseline_kg_c_yr", "mean"
        ),

        sequestration_growth_kg_c_yr=(
            "sequestration_growth_kg_c_yr", "mean"
        ),

        sequestration_growth_alternative_kg_c_yr=(
            "sequestration_growth_alternative_kg_c_yr",
            "mean"
        ),

        sequestration_hybrid_kg_c_yr=(
            "sequestration_hybrid_kg_c_yr", "mean"
        ),

    ).reset_index()

    # =====================================================
    # Effective annual sequestration rate
    # =====================================================

    trees["effective_sequestration_rate"] = (

        trees["sequestration_hybrid_kg_c_yr"]
        / trees["carbon_stock_kg"]
    )

    # Convert kg C to kg CO2
    for method in ["baseline", "growth", "hybrid"]:

        trees[f"sequestration_{method}_kg_co2_yr"] = (

            trees[f"sequestration_{method}_kg_c_yr"]
            * CO2_FACTOR
        )

    trees.to_csv(
        args.outdir / "sequestration_tree.csv",
        index=False,
    )

    # =====================================================
    # Diagnostics
    # =====================================================

    matched = trees[
        trees["sequestration_growth_kg_c_yr"].notna()
    ]

    print("\n=== GROWTH MODEL COVERAGE ===")

    print(f"Total trees: {len(trees)}")

    print(f"Growth-matched trees: {len(matched)}")

    print(
        f"Coverage: "
        f"{100 * len(matched) / len(trees):.2f}%"
    )

    print(
        trees["growth_match_type"].value_counts()
    )

    print("\n=== MATCHED TREE COMPARISON ===")

    for column in [

        "sequestration_baseline_kg_c_yr",

        "sequestration_growth_kg_c_yr",

        "sequestration_growth_alternative_kg_c_yr",

    ]:

        total = matched[column].sum()

        print(
            f"{column}: "
            f"{total / 1000:.3f} t C/year | "
            f"{total * CO2_FACTOR / 1000:.3f} t CO2/year"
        )

    print("\n=== FULL DATASET COMPARISON ===")

    print(
        f"Total carbon stock: "
        f"{trees['carbon_stock_kg'].sum()/1000:.3f} t C"
    )

    for method in ["baseline", "hybrid"]:

        total = trees[
            f"sequestration_{method}_kg_c_yr"
        ].sum()

        print(
            f"{method}: "
            f"{total / 1000:.3f} t C/year | "
            f"{total * CO2_FACTOR / 1000:.3f} t CO2/year"
        )

    print("\n=== SEQUESTRATION BY GENUS ===")

    print(
        matched.groupby("genus").agg(

            n_trees=("ID", "size"),

            carbon_stock_kg=("carbon_stock_kg", "sum"),

            baseline_kg_c_yr=(
                "sequestration_baseline_kg_c_yr", "sum"
            ),

            growth_kg_c_yr=(
                "sequestration_growth_kg_c_yr", "sum"
            ),

            mean_effective_rate=(
                "effective_sequestration_rate", "mean"
            ),

        ).round(3).to_string()
    )

    print("\n=== EFFECTIVE ANNUAL RATES (%) ===")

    print(
        (
            100 * matched["effective_sequestration_rate"]
        ).describe().round(3)
    )

    print(f"\nResults saved to: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
