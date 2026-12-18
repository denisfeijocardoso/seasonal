from pathlib import Path
from typing import Any
import yaml

CONFIG_DIR = Path(__file__).parent

def load_yaml(file_name) -> dict[str, Any]:
    with open(CONFIG_DIR / file_name) as f:
        return yaml.safe_load(f)

PARAMETERS_RUN = load_yaml("parameters_run.yaml")

MODELS_CONFIG = load_yaml("models.yaml")

VARIABLES_CONFIG = load_yaml("variables_download.yaml")

def get_periods_aggregation() -> list[str]:
    return PARAMETERS_RUN["periods"]

def get_climatology_period(
    base: str,
    month: int | None = None,
) -> tuple[int, int]:
    """Return the configured climatology, including any monthly override."""
    base_config = PARAMETERS_RUN["bases"][base]
    climatology = base_config["climatology"]
    override = base_config.get("climatology_by_month", {}).get(month, {})
    return (
        override.get("start_year", climatology["start_year"]),
        override.get("end_year", climatology["end_year"]),
    )


