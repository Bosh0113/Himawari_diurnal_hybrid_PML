"""Read the constants used by the published experiment from package resources."""
import csv
import json
from importlib.resources import files

PFT_NAMES = ("ENF", "EBF", "DNF", "DBF", "MF", "SHR", "SAV", "GRA", "WET", "CRO")


def load_parameters() -> dict[str, list[float]]:
    """PFT parameter columns in the order of PFT_NAMES."""
    path = files("h0_pml").joinpath("resources", "pft_parameters.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    if tuple(document["new_classes"]) != PFT_NAMES:
        raise ValueError("PFT codes and parameter rows have different ordering")
    return document["parameters"]


def load_annual_co2() -> dict[int, float]:
    """Return the frozen annual global atmospheric CO2 series in ppm (2015–2025)."""
    path = files("h0_pml").joinpath("resources", "annual_co2.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["year"]): float(row["co2_ppm"]) for row in csv.DictReader(stream)}
