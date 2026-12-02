from pathlib import Path
import re

import numpy as np
import pandas as pd


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

RESOURCE_DIR = ROOT / "resources" / "allometry"

CARBON_FRACTION = 0.47

SEQ_RATE_MEAN = 0.02
SEQ_RATE_UNC = 0.01

CO2_FACTOR = 44.0 / 12.0


# =========================================================
# Species label normalisation
# =========================================================

def normalise(value):

    if pd.isna(value):
        return ""

    value = str(value).lower().strip()
    value = value.replace("×", "x")
    value = value.replace("’", "'")

    return re.sub(r"\s+", " ", value)


def get_raw_species(tree_type, other_tree=None):

    tree_type = normalise(tree_type)
    other_tree = normalise(other_tree)

    if tree_type in {"", "other", "unknown"}:
        return other_tree or "unknown"

    return tree_type


# =========================================================
# Parse urban allometric equations
# =========================================================

def parse_volume_equation(equation):
    """
    Parse equations of the form:

        V = a * D**b * H**c

    or:

        V = a * D**b

    D: cm
    H: m
    V: m3
    """

    expression = str(equation).strip().lower()

    expression = expression.replace(" ", "")
    expression = expression.lstrip("=")
    expression = expression.replace("htmet", "htm")

    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"

    pattern = (
        rf"({number})"
        rf"\*dbhcm\^({number})"
        rf"(?:\*htm\^({number}))?"
    )

    match = re.fullmatch(pattern, expression)

    if match is None:
        raise ValueError(
            f"Unsupported allometric equation: {equation}"
        )

    a = float(match.group(1))
    b = float(match.group(2))

    c = (
        float(match.group(3))
        if match.group(3) is not None
        else 0.0
    )

    return a, b, c


# =========================================================
# Allometry model
# =========================================================

class TreeAllometry:

    def __init__(
        self,
        resource_dir=RESOURCE_DIR,
        carbon_fraction=CARBON_FRACTION,
    ):

        self.resource_dir = Path(resource_dir)
        self.carbon_fraction = carbon_fraction

        self.mapping = pd.read_csv(
            self.resource_dir
            / "treeco_species_mapping_resolved.csv"
        )

        self.urban = pd.read_csv(
            self.resource_dir
            / "TS7_Volume_eqns_from_urban.csv",
            encoding="latin1",
        )

        self.species_lookup = {
            normalise(row["raw_species_label"]): row
            for _, row in self.mapping.iterrows()
        }

        self.equation_lookup = self._build_equation_lookup()


    # =====================================================
    # Build equation lookup
    # =====================================================

    def _build_equation_lookup(self):

        lookup = {}

        for _, row in self.urban.iterrows():

            if normalise(row["Predicts"]) != "volume":
                continue

            species = row["Equation Species"]

            a, b, c = parse_volume_equation(
                row["Equation"]
            )

            record = {

                "equation_species": species,

                "equation": row["Equation"],

                "a": a,
                "b": b,
                "c": c,

                "dbh_min": float(row["DBH lower (cm)"]),
                "dbh_max": float(row["DBH upper (cm)"]),

                "reference": row["Equation Source"],
            }

            lookup.setdefault(
                normalise(species),
                []
            ).append(record)

        return lookup


    # =====================================================
    # Retrieve species mapping
    # =====================================================

    def resolve_species(self, tree_type, other_tree=None):

        raw_label = get_raw_species(
            tree_type,
            other_tree,
        )

        return self.species_lookup.get(raw_label)


    # =====================================================
    # Select allometric equation
    # =====================================================

    def select_equation(
        self,
        equation_species,
        height_m,
    ):

        equations = self.equation_lookup.get(
            normalise(equation_species),
            [],
        )

        if not equations:
            return None

        valid_height = (
            pd.notna(height_m)
            and np.isfinite(height_m)
            and height_m > 0
        )

        # Prefer equations using both DBH and height.

        if valid_height:

            for equation in equations:

                if equation["c"] != 0:
                    return equation

        # Otherwise use a DBH-only equation.

        for equation in equations:

            if equation["c"] == 0:
                return equation

        return None


    # =====================================================
    # Calculate woody volume
    # =====================================================

    @staticmethod
    def calculate_volume(
        diameter_cm,
        height_m,
        equation,
    ):

        D = diameter_cm
        H = height_m

        if pd.isna(D) or not np.isfinite(D) or D <= 0:
            return np.nan

        a = equation["a"]
        b = equation["b"]
        c = equation["c"]

        volume = a * D**b

        if c != 0:

            if pd.isna(H) or not np.isfinite(H) or H <= 0:
                return np.nan

            volume *= H**c

        return volume


    # =====================================================
    # Calculate dry woody biomass
    # =====================================================

    @staticmethod
    def calculate_biomass(
        volume_m3,
        wood_density,
    ):

        if (
            pd.isna(volume_m3)
            or pd.isna(wood_density)
            or not np.isfinite(volume_m3)
            or not np.isfinite(wood_density)
            or volume_m3 < 0
            or wood_density <= 0
        ):
            return np.nan

        return volume_m3 * wood_density


    # =====================================================
    # Calculate carbon stock
    # =====================================================

    def calculate_carbon_stock(self, biomass_kg):

        return self.carbon_fraction * biomass_kg


    # =====================================================
    # Annual sequestration
    # =====================================================

    @staticmethod
    def calculate_sequestration(
        carbon_stock,
        rate=SEQ_RATE_MEAN,
    ):

        return carbon_stock * rate


    # =====================================================
    # Convert carbon to CO2
    # =====================================================

    @staticmethod
    def carbon_to_co2(carbon_kg):

        return CO2_FACTOR * carbon_kg


    # =====================================================
    # Complete calculation
    # =====================================================

    def estimate(
        self,
        diameter_cm,
        height_m,
        tree_type,
        other_tree=None,
    ):

        species = self.resolve_species(
            tree_type,
            other_tree,
        )

        if species is None:

            return {
                "status": "species_unresolved"
            }

        density = species["wood_density_kg_m3"]

        if pd.isna(density) or not np.isfinite(density) or density <= 0:

            return {
                "status": "density_unavailable"
            }

        equation = self.select_equation(

            species["matched_equation_species"],

            height_m,
        )

        if equation is None:

            return {
                "status": "equation_unavailable"
            }

        volume = self.calculate_volume(
            diameter_cm,
            height_m,
            equation,
        )

        if not np.isfinite(volume):

            return {
                "status": "invalid_dimensions"
            }

        biomass = self.calculate_biomass(
            volume,
            density,
        )

        carbon = self.calculate_carbon_stock(
            biomass
        )

        sequestration = self.calculate_sequestration(
            carbon
        )

        within_range = (
            equation["dbh_min"]
            <= diameter_cm
            <= equation["dbh_max"]
        )

        return {

            "status": "ok",

            "scientific_name":
                species["scientific_name"],

            "genus":
                species["genus"],

            "tree_group":
                species["tree_group"],

            "equation_species":
                equation["equation_species"],

            "equation_reference":
                equation["reference"],

            "equation":
                equation["equation"],

            "allometry_match_type":
                species["allometry_match_type"],

            "wood_density_kg_m3":
                density,

            "wood_density_reference":
                species["wood_density_reference"],

            "wood_density_match_type":
                species["wood_density_match_type"],

            "coefficient_a":
                equation["a"],

            "exponent_b":
                equation["b"],

            "exponent_c":
                equation["c"],

            "dbh_min_cm":
                equation["dbh_min"],

            "dbh_max_cm":
                equation["dbh_max"],

            "within_dbh_range":
                within_range,

            "volume_m3":
                volume,

            "agb_kg":
                biomass,

            "carbon_stock_kg":
                carbon,

            "sequestration_rate":
                SEQ_RATE_MEAN,

            "carbon_sequestered_kg_yr":
                sequestration,

            "co2_sequestered_kg_yr":
                self.carbon_to_co2(sequestration),
        }
