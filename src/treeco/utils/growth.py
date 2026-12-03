import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESOURCE_DIR = ROOT / "resources" / "allometry"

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

