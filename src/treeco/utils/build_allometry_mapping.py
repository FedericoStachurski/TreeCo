from pathlib import Path
import re

import pandas as pd


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[3]

RESOURCE_DIR = ROOT / "resources" / "allometry"

MAPPING_PATH = RESOURCE_DIR / "treeco_species_mapping.csv"

GWDD_REFERENCE = "Global Wood Density Database v2.2"


# =========================================================
# Common name mappings
# =========================================================

COMMON_NAMES = {
    "sycamore": "Acer pseudoplatanus",
    "purple sycamore": "Acer pseudoplatanus",
    "sycamore maple": "Acer pseudoplatanus",
    "norway maple": "Acer platanoides",
    "silver maple": "Acer saccharinum",
    "field maple": "Acer campestre",
    "japanese maple": "Acer palmatum",
    "sugar maple": "Acer saccharum",
    "maple": "Acer",
    "acer": "Acer",

    "ash": "Fraxinus",
    "common ash": "Fraxinus excelsior",
    "manna ash": "Fraxinus ornus",
    "red ash": "Fraxinus pennsylvanica",
    "white ash": "Fraxinus americana",

    "lime": "Tilia",
    "small-leaved lime": "Tilia cordata",
    "small leafed lime": "Tilia cordata",
    "small leafed lime tree": "Tilia cordata",
    "broad-leaved lime": "Tilia platyphyllos",
    "large leaved lime": "Tilia platyphyllos",
    "american basswood": "Tilia americana",

    "cherry": "Prunus",
    "bird cherry": "Prunus padus",
    "wild cherry": "Prunus avium",
    "cherry plum": "Prunus cerasifera",
    "blackthorn": "Prunus spinosa",
    "plum": "Prunus",
    "plum tree": "Prunus",

    "beech": "Fagus",
    "copper beech": "Fagus sylvatica",
    "european beech": "Fagus sylvatica",

    "oak": "Quercus",
    "pedunculate oak": "Quercus robur",
    "sessile oak": "Quercus petraea",
    "holm oak": "Quercus ilex",
    "turkey oak": "Quercus cerris",
    "hungarian oak": "Quercus frainetto",
    "pin oak": "Quercus palustris",

    "horse chestnut": "Aesculus hippocastanum",
    "sweet chestnut": "Castanea sativa",

    "birch": "Betula",
    "silver birch": "Betula pendula",
    "downy birch": "Betula pubescens",
    "river birch": "Betula nigra",

    "rowan": "Sorbus aucuparia",
    "mountain ash": "Sorbus aucuparia",
    "whitebeam": "Sorbus",
    "swedish whitebeam": "Sorbus intermedia",

    "hawthorn": "Crataegus",
    "common hawthorn": "Crataegus monogyna",
    "midland hawthorn": "Crataegus laevigata",

    "holly": "Ilex",
    "european holly": "Ilex aquifolium",
    "highclere holly": "Ilex",
    "highclear holly": "Ilex",
    "highclare holly": "Ilex",

    "london plane": "Platanus x hispanica",
    "plane": "Platanus",

    "alder": "Alnus",
    "common alder": "Alnus glutinosa",
    "italian alder": "Alnus cordata",

    "hornbeam": "Carpinus",
    "common hornbeam": "Carpinus betulus",

    "willow": "Salix",
    "goat willow": "Salix caprea",
    "white willow": "Salix alba",
    "grey willow": "Salix cinerea",

    "elm": "Ulmus",
    "wych elm": "Ulmus glabra",

    "scots pine": "Pinus sylvestris",
    "pine": "Pinus",
    "black pine": "Pinus nigra",
    "austrian pine": "Pinus nigra",

    "yew": "Taxus baccata",
    "larch": "Larix",
    "european larch": "Larix decidua",
    "japanese larch": "Larix kaempferi",
    "norway spruce": "Picea abies",
    "sitka spruce": "Picea sitchensis",
    "spruce": "Picea",
    "douglas fir": "Pseudotsuga menziesii",
    "noble fir": "Abies procera",
    "silver fir": "Abies alba",
    "korean fir": "Abies koreana",
    "cedar": "Cedrus",
    "juniper": "Juniperus",

    "giant redwood": "Sequoiadendron giganteum",
    "giant sequoia": "Sequoiadendron giganteum",
    "coast redwood": "Sequoia sempervirens",
    "dawn redwood": "Metasequoia glyptostroboides",
    "monkey puzzle": "Araucaria araucana",
    "monkey puzzle tree": "Araucaria araucana",

    "apple": "Malus",
    "apple tree": "Malus",
    "crabapple": "Malus",
    "pear": "Pyrus",
    "hazel": "Corylus",
    "common hazel": "Corylus avellana",

    "poplar": "Populus",
    "white poplar": "Populus alba",
    "black poplar": "Populus nigra",
    "aspen": "Populus tremula",

    "black walnut": "Juglans nigra",
    "walnut tree": "Juglans",
    "elder": "Sambucus",
    "elderberry": "Sambucus",
    "dogwood": "Cornus",

    "ginkgo biloba": "Ginkgo biloba",
    "gingko biloba": "Ginkgo biloba",
    "ginkgo tree": "Ginkgo biloba",

    "tulip tree": "Liriodendron tulipifera",
    "dove tree": "Davidia involucrata",
    "olive": "Olea europaea",
    "olive tree": "Olea europaea",
}

COMMON_NAMES.update({

    # Maple
    "freeman's maple": "Acer x freemanii",
    "cappadocian maple": "Acer cappadocicum",
    "paperback maple": "Acer griseum",
    "paperbark maple": "Acer griseum",
    "type of maple": "Acer",
    "some form of maple": "Acer",
    "silver maple 🍁": "Acer saccharinum",
    "purple sycamore (0066)": "Acer pseudoplatanus",

    # Lime
    "crimean lime": "Tilia x euchlora",
    "common lime": "Tilia x europaea",
    "silver pendent lime": "Tilia",
    "white basswood": "Tilia heterophylla",
    "american lime": "Tilia americana",
    "small leaved lime": "Tilia cordata",
    "small leaves lime": "Tilia cordata",
    "broad leafed lime / tilia": "Tilia platyphyllos",

    # Plane
    "london plane.": "Platanus x hispanica",
    "london plane (hybrid)": "Platanus x hispanica",
    "london plane (platanus x hispanica)": "Platanus x hispanica",
    "london plane (platanus x hispanics)": "Platanus x hispanica",

    # Ash
    "afghan ash": "Fraxinus xanthoxyloides",
    "weeping ash": "Fraxinus",
    "ash (single leaved)": "Fraxinus excelsior",
    "manna ash - fraxinus ornus": "Fraxinus ornus",

    # Hawthorn
    "northern downy hawthorn": "Crataegus submollis",
    "grignon's thorn": "Crataegus x grignonensis",
    "hawthorne": "Crataegus",
    "paul's scarlet hawthorn": "Crataegus",
    "hawthorn paul's scarlet": "Crataegus",

    # Horse chestnut
    "red horse chestnut": "Aesculus x carnea",
    "hybrid buckeye": "Aesculus x hybrida",

    # Willow and poplar
    "weeping willow": "Salix",
    "willow tree": "Salix",
    "crack willow": "Salix",
    "hybrid black poplar": "Populus x canadensis",
    "white poplar.": "Populus alba",

    # Cherry and fruit trees
    "kanzan cherry": "Prunus",
    "winter flowering cherry": "Prunus",
    "tibetan cherry": "Prunus serrula",
    "ornamental plum": "Prunus",
    "a type of plum": "Prunus",
    "gean": "Prunus avium",
    "black thorn": "Prunus spinosa",
    "mulberry": "Morus",
    "paradise apple tree": "Malus",
    "malus apple tree": "Malus",
    "malus crab apple tree": "Malus",
    "apple tree (species unknown)": "Malus",

    # Conifers
    "scot's pine": "Pinus sylvestris",
    "type of pine": "Pinus",
    "pine (lodgepole)": "Pinus contorta",
    "weeping spruce": "Picea",
    "blue atlas cedar": "Cedrus",
    "himalayan cedar": "Cedrus deodara",
    "western hemlock": "Tsuga heterophylla",
    "korean fur, aboes koreana": "Abies koreana",
    "lutea cypress": "Cupressus",
    "lawson cyprus": "Chamaecyparis lawsoniana",
    "nootka cypress": "Cupressaceae",

    # Other broadleaf trees
    "corkscrew hazel": "Corylus avellana",
    "hazel species": "Corylus",
    "flowering dogwood": "Cornus florida",
    "wingnut": "Pterocarya",
    "liquidamber": "Liquidambar",
    "tulip trer": "Liriodendron tulipifera",
    "tulip tree, liriodendron tulipifera":
        "Liriodendron tulipifera",
    "indian bean tree": "Catalpa",
    "tree of heaven.": "Ailanthus altissima",
    "golden holly": "Ilex",
    "holly highclere": "Ilex",
    "cut leaf hornbeam": "Carpinus",
    "cut-leaf alder": "Alnus",
    "cut-leafed alder": "Alnus",
    "alder 'imperialis': cut-leaved": "Alnus glutinosa",
    "katsura": "Cercidiphyllum",
    "avocado tree": "Persea americana",
    "amur cork": "Phellodendron amurense",
    "amur cork tree": "Phellodendron amurense",
    "spindle": "Euonymus",
    "box": "Buxus",
    "privet": "Ligustrum",
    "lilac": "Syringa",
    "staghorn sumac": "Rhus typhina",
})


# =========================================================
# Normalisation
# =========================================================

def normalise(value):

    if pd.isna(value):
        return ""

    value = str(value).lower().strip()

    value = value.replace("×", "x")
    value = value.replace("’", "'")

    return re.sub(r"\s+", " ", value)

def main():
    # =========================================================
    # Load scientific resources
    # =========================================================

    species = pd.read_csv(
        RESOURCE_DIR / "gwddagg_v2.2_binomial.csv"
    )

    genera = pd.read_csv(
        RESOURCE_DIR / "gwddagg_v2.2_genus.csv"
    )

    urban = pd.read_csv(
        RESOURCE_DIR / "TS7_Volume_eqns_from_urban.csv",
        encoding="latin1",
    )

    mapping = pd.read_csv(MAPPING_PATH)


    species_lookup = {
        normalise(row["binomial"]): row
        for _, row in species.iterrows()
    }

    genus_lookup = {
        normalise(row["genus"]): row
        for _, row in genera.iterrows()
    }


    urban_names = {
        normalise(name): name
        for name in urban["Equation Species"].unique()
    }


    # =========================================================
    # Resolve scientific species or genus
    # =========================================================

    def resolve_taxonomy(raw_label):

        label = normalise(raw_label)

        if not label or label in {
            "unknown", "other", "rare/other"
        }:
            return None, "unresolved"

        # Avoid automatically resolving uncertain or multiple trees
        if (
            "?" in label
            or "possibly" in label
            or "a pair" in label
            or " and " in label
            or " mix " in label
            or " or " in label
            or "grafted" in label
            or "/" in label
        ):
            return None, "ambiguous"

        # Explicit common-name mapping
        if label in COMMON_NAMES:
            return COMMON_NAMES[label], "common_name"

        # Already a scientific name or genus
        if label in species_lookup:
            return species_lookup[label]["binomial"], "scientific_name"

        if label in genus_lookup:
            return genus_lookup[label]["genus"], "genus"

        # Scientific name inside parentheses
        for candidate in re.findall(r"\(([^)]+)\)", label):

            candidate = normalise(candidate)

            if candidate in species_lookup:
                return (
                    species_lookup[candidate]["binomial"],
                    "extracted_scientific_name",
                )

            # Remove cultivar descriptions and try binomial
            words = candidate.split()

            if len(words) >= 2:

                binomial = " ".join(words[:2])

                if binomial in species_lookup:
                    return (
                        species_lookup[binomial]["binomial"],
                        "parent_species",
                    )

            if candidate in genus_lookup:
                return (
                    genus_lookup[candidate]["genus"],
                    "extracted_genus",
                )
            # Fall back to a recognised genus when the
            # species, hybrid or cultivar is not in GWDD.

            words = candidate.split()

            if words:
                genus_key = words[0]

                if genus_key in genus_lookup:
                    return (
                        genus_lookup[genus_key]["genus"],
                        "extracted_genus_fallback",
                    )

        return None, "unresolved"


    # =========================================================
    # Density lookup
    # =========================================================

    def lookup_density(taxon):

        if not taxon:
            return None, None

        key = normalise(taxon)

        if key in species_lookup:

            row = species_lookup[key]

            if pd.notna(row["wsg_est"]) and row["wsg_est"] > 0:
                return row, "species"

        genus = key.split()[0]

        if genus in genus_lookup:

            row = genus_lookup[genus]

            if pd.notna(row["wsg_est"]) and row["wsg_est"] > 0:
                return row, "genus"

        return None, None


    # =========================================================
    # Tree group
    # =========================================================

    def get_tree_group(row):

        if row is None:
            return None

        genus = normalise(row["genus"])
        group = row["group"]
        family = row["family"]

        # Ginkgo is not a conifer.
        if genus == "ginkgo":
            return "other"

        # Palms require separate equations.
        if family == "Arecaceae":
            return "palm"

        if group == "Gymnosperms":
            return "conifer"

        if group == "Angiosperms":
            return "broadleaf"

        return None


    # =========================================================
    # Select allometric equation
    # =========================================================

    def select_equation(taxon, tree_group):

        if not taxon:
            return None, "unresolved"

        key = normalise(taxon)

        # Direct species match
        if key in urban_names:
            return urban_names[key], "exact_species"

        # Scientific synonyms for London plane
        if key in {
            "platanus x hispanica",
            "platanus x acerifolia",
            "platanus hybrida",
        }:

            return "Platanus hybrida", "species_synonym"

        # General urban models
        if tree_group == "broadleaf":
            return "Urb Gen Broadleaf", "general_broadleaf"

        if tree_group == "conifer":
            return "Urb Gen Conifer", "general_conifer"

        return None, "unresolved"


    # =========================================================
    # Populate mapping
    # =========================================================

    results = []

    for _, original in mapping.iterrows():

        result = original.to_dict()

        raw_label = original["raw_species_label"]

        taxon, resolution = resolve_taxonomy(raw_label)

        density_row, density_match = lookup_density(taxon)

        result["scientific_name"] = (
            taxon if taxon and " " in taxon else None
        )

        result["identification_status"] = resolution

        result["taxonomy_resolution"] = (
            "species_or_hybrid" if taxon and " " in taxon
            else "genus" if taxon
            else "unknown"
        )

        if taxon:
            result["genus"] = taxon.split()[0]

        if density_row is not None:

            result["family"] = density_row["family"]

            result["tree_group"] = get_tree_group(density_row)

            result["wood_density_kg_m3"] = (
                1000.0 * density_row["wsg_est"]
            )

            result["wood_density_reference"] = GWDD_REFERENCE

            result["wood_density_match_type"] = density_match

            result["wood_density_n_observations"] = density_row["nb"]

            matched_species, match_type = select_equation(
                taxon,
                result["tree_group"],
            )

            result["matched_equation_species"] = matched_species
            result["allometry_match_type"] = match_type

        else:

            result["notes"] = "Wood density requires review"

        results.append(result)


    output = pd.DataFrame(results)


    # =========================================================
    # Diagnostics
    # =========================================================

    valid = (
        output["wood_density_kg_m3"].notna()
        & output["matched_equation_species"].notna()
    )

    total_trees = output["n_trees"].sum()

    matched_trees = output.loc[valid, "n_trees"].sum()

    print("\n=== ALLOMETRY COVERAGE ===")

    print(f"Total species labels: {len(output)}")
    print(f"Total tree entries: {total_trees}")
    print(f"Matched species labels: {valid.sum()}")
    print(f"Matched tree entries: {matched_trees}")
    print(f"Tree coverage: {100 * matched_trees / total_trees:.2f}%")

    print("\n=== ALLOMETRY METHOD COUNTS ===")

    print(
        output.groupby(
            "allometry_match_type",
            dropna=False,
        )["n_trees"].sum()
    )

    print("\n=== UNRESOLVED LABELS ===")

    print(
        output.loc[
            ~valid,
            ["raw_species_label", "n_trees", "identification_status"],
        ]
        .sort_values("n_trees", ascending=False)
        .to_string(index=False)
    )


    # =========================================================
    # Save candidate mapping for review
    # =========================================================

    output_path = RESOURCE_DIR / "treeco_species_mapping_candidate.csv"

    output.to_csv(output_path, index=False)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()