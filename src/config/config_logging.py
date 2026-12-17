from src.config.paths import PATH_LOG
from .simple_logging import configure_logging


def setup_logging(year_fcst: int, month_fcst: int) -> None:
    configure_logging(PATH_LOG)
