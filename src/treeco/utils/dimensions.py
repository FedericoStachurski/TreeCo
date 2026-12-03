import numpy as np
import pandas as pd


def positive_float(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan

    if not np.isfinite(value) or value <= 0:
        return np.nan

    return value


def normalise_category(value):

    if pd.isna(value):
        return ""

    return (
        str(value)
        .lower()
        .strip()
        .replace("–", "-")
        .replace("—", "-")
    )


class TreeDimensions:

    def __init__(self, manifest):

        trees = manifest.drop_duplicates("ID").copy()

        # Direct citizen height measurements
        heights = pd.to_numeric(
            trees.loc[
                trees["TREE_HEIGHT_METHOD"].eq("Reliable method"),
                "TREE_HEIGHT_IN_METERS_CLEAN",
            ],
            errors="coerce",
        )

        # Direct citizen circumference measurements
        circumferences = pd.to_numeric(
            trees.loc[
                trees["TREE_CIRCUMFERENCE_METHOD"].eq("Tape Measure"),
                "CIRCUMFERENCE_IN_CM",
            ],
            errors="coerce",
        )

        heights = heights[np.isfinite(heights)]
        circumferences = circumferences[
            np.isfinite(circumferences)
        ]

        self.height_distribution = heights[heights >= 10]

        self.circumference_distribution = circumferences[
            circumferences >= 100
        ]

        if self.height_distribution.empty:
            raise ValueError("No measurements for 10+ m category")

        if self.circumference_distribution.empty:
            raise ValueError("No measurements for 100+ cm category")

        self.height_10plus = (
            self.height_distribution.median()
        )

        self.circumference_100plus = (
            self.circumference_distribution.median()
        )

        self.height_categories = {
            "2-5 metres": 3.5,
            "5-10 metres": 7.5,
            "10+ metres": self.height_10plus,
        }

        self.circumference_categories = {
            "0-30 cm": 15.0,
            "30-60 cm": 45.0,
            "60-100 cm": 80.0,
            "100+ cm": self.circumference_100plus,
        }

    def print_calibration(self):

        print("\n=== EMPIRICAL CATEGORY CALIBRATION ===")

        for name, values in [
            ("Height 10+ metres", self.height_distribution),
            (
                "Circumference 100+ cm",
                self.circumference_distribution,
            ),
        ]:

            print(f"\n{name}")
            print(f"Samples: {len(values)}")
            print(f"Median:  {values.median():.3f}")
            print(f"Mean:    {values.mean():.3f}")
            print(f"Q05:     {values.quantile(0.05):.3f}")
            print(f"Q95:     {values.quantile(0.95):.3f}")

    def select_height(self, row, original_height):

        measured = positive_float(
            row.get("TREE_HEIGHT_IN_METERS_CLEAN")
        )

        if np.isfinite(measured):
            return measured, "citizen_measured"

        category = normalise_category(
            row.get("ESTIMATED_TREE_HEIGHT")
        )

        # Standard DBH-based allometry is problematic
        # for trees in this height category.
        if category == "0-2 metres":
            return np.nan, "small_tree_review"

        if category in self.height_categories:

            return (
                self.height_categories[category],
                "citizen_category_improved",
            )

        return positive_float(original_height), "original_fallback"

    def select_dbh(self, row, original_dbh):

        measured = positive_float(
            row.get("CIRCUMFERENCE_IN_CM")
        )

        if np.isfinite(measured):

            return measured / np.pi, "citizen_measured"

        category = normalise_category(
            row.get("TREE_TRUNK_SIZE")
        )

        if category in self.circumference_categories:

            circumference = self.circumference_categories[category]

            return (
                circumference / np.pi,
                "citizen_category_improved",
            )

        return positive_float(original_dbh), "original_fallback"

    def estimate(self, row, original_dbh, original_height):

        D, dbh_source = self.select_dbh(
            row, original_dbh
        )

        H, height_source = self.select_height(
            row, original_height
        )

        flags = []

        if not np.isfinite(D):
            flags.append("missing_dbh")

        if not np.isfinite(H):
            flags.append("missing_height")

        if np.isfinite(H) and H <= 1.3:
            flags.append("height_below_breast_height")

        if np.isfinite(D) and D < 1:
            flags.append("very_small_dbh")

        slenderness = np.nan

        if np.isfinite(D) and np.isfinite(H):

            slenderness = 100 * H / D

            if slenderness < 10:
                flags.append("short_thick_tree")

        invalid_flags = {
            "missing_dbh",
            "missing_height",
            "height_below_breast_height",
            "very_small_dbh",
        }

        valid = not any(
            flag in invalid_flags for flag in flags
        )

        return {
            "dbh_cm_m4": D,
            "height_m_m4": H,
            "dbh_source_m4": dbh_source,
            "height_source_m4": height_source,
            "slenderness_ratio": slenderness,
            "quality_flags": ";".join(flags),
            "dimensions_valid": valid,
        }
