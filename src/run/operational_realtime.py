from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config.config_logging import setup_logging
from src.config.config_models import get_multimodel_version
from src.config.c3s_versions import update_c3s_model_versions
from src.config.paths import PATH_POSPROC
from src.run.curves import CurvesRunConfig, run_curves
from src.run.realtime import RealtimeRunConfig, run_realtime
from src.run.common import select_calibrations, select_variables, validate_month
from src.run.copernicus_hindcast_readiness import (
    ensure_copernicus_hindcasts_ready,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rodar pipeline operacional da previsao sazonal."
    )

    parser.add_argument("--base", type=str, default="nmme")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--var", type=str, default=None)
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--calibration", type=str, default="all")
    parser.add_argument("--map-workers", type=int, default=4)
    parser.add_argument("--curve-workers", type=int, default=8)
    parser.add_argument(
        "--overwrite-maps",
        action="store_true",
        help="Refaz mapas de previsao mesmo quando a figura ja existe.",
    )

    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Repassa --skip-download para realtime.",
    )
    parser.add_argument(
        "--skip-interpolation",
        action="store_true",
        help="Repassa --skip-interpolation para realtime.",
    )
    parser.add_argument(
        "--skip-products",
        action="store_true",
        help="Repassa --skip-products para realtime.",
    )
    parser.add_argument(
        "--skip-hindcast-download",
        action="store_true",
        help="No Copernicus, apenas audita e nao baixa hindcasts ausentes.",
    )
    parser.add_argument(
        "--skip-hindcast-interpolation",
        action="store_true",
        help="No Copernicus, apenas audita e nao interpola hindcasts ausentes.",
    )
    existing_curves_group = parser.add_mutually_exclusive_group()
    existing_curves_group.add_argument(
        "--skip-existing-curves",
        action="store_true",
        default=True,
        help="Pula curvas ja existentes (padrao).",
    )
    existing_curves_group.add_argument(
        "--overwrite-curves",
        action="store_true",
        help="Refaz curvas mesmo quando a figura ja existe.",
    )
    parser.add_argument(
        "--skip-realtime",
        action="store_true",
        help="Pula realtime e segue para validacao/curvas.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Pula checagem minima dos NetCDFs do multimodelo.",
    )
    parser.add_argument(
        "--skip-curves",
        action="store_true",
        help="Pula curves.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_operational_realtime(args)


def run_operational_realtime(args: argparse.Namespace) -> None:
    validate_month(args.month)

    if args.map_workers < 1:
        raise ValueError("--map-workers precisa ser maior ou igual a 1.")
    if args.curve_workers < 1:
        raise ValueError("--curve-workers precisa ser maior ou igual a 1.")

    setup_logging(args.year, args.month)
    logger = logging.getLogger(__name__)

    if args.base == "copernicus":
        try:
            update_c3s_model_versions(args.model, logger)
        except Exception as e:
            logger.warning("Nao foi possivel checar versão dos modelos C3S: %s", e)

    logger.info(
        "Iniciando pipeline operacional: base=%s year=%s month=%s",
        args.base,
        args.year,
        args.month,
    )

    if (
        args.base == "copernicus"
        and not args.skip_realtime
        and not args.skip_products
    ):
        logger.info("Executando etapa: prontidao dos hindcasts Copernicus")
        ensure_copernicus_hindcasts_ready(
            args.month,
            select_variables(args.var),
            download_missing=not getattr(args, "skip_hindcast_download", False),
            interpolate_missing=not getattr(
                args,
                "skip_hindcast_interpolation",
                False,
            ),
            logger=logger,
        )
        logger.info("Etapa concluida: prontidao dos hindcasts Copernicus")

    if not args.skip_realtime:
        run_realtime_step(args)

    if not args.skip_validation:
        validate_multimodel_outputs(
            args.base,
            args.year,
            args.month,
            select_variables(args.var),
            select_calibrations(args.calibration),
        )

    if not args.skip_curves:
        run_curves_step(args)

    logger.info(
        "Pipeline operacional concluido: base=%s year=%s month=%s",
        args.base,
        args.year,
        args.month,
    )


def run_realtime_step(args: argparse.Namespace) -> None:
    logger = logging.getLogger(__name__)
    logger.info("Executando etapa: realtime")
    run_realtime(
        RealtimeRunConfig(
            base=args.base,
            year=args.year,
            month=args.month,
            var=args.var,
            model=args.model,
            calibration=args.calibration,
            include_multimodel=True,
            skip_download=args.skip_download,
            skip_interpolation=args.skip_interpolation,
            skip_products=args.skip_products,
            map_workers=args.map_workers,
            overwrite_maps=getattr(args, "overwrite_maps", False),
        )
    )
    logger.info("Etapa concluida: realtime")


def run_curves_step(args: argparse.Namespace) -> None:
    logger = logging.getLogger(__name__)
    logger.info("Executando etapa: curves")
    run_curves(
        CurvesRunConfig(
            base=args.base,
            year=args.year,
            month=args.month,
            workers=args.curve_workers,
            skip_existing=not args.overwrite_curves,
        )
    )
    logger.info("Etapa concluida: curves")


def validate_multimodel_outputs(
    base: str,
    year: int,
    month: int,
    variables: list[str],
    calibrations: list[str],
) -> None:
    version = get_multimodel_version(base)
    forecast_date = f"{year}{month:02d}0100"
    root = PATH_POSPROC / base / version / "forecast"

    missing: list[Path] = []
    empty: list[Path] = []

    for calibration in calibrations:
        directory = root / calibration / "multimodel" / str(year) / forecast_date
        if not directory.is_dir():
            missing.append(directory)
            continue

        for var in variables:
            pattern = f"fcst_{var}_*_multimodel_*_{forecast_date}.nc"
            if not any(directory.glob(pattern)):
                empty.append(directory / pattern)

    if missing or empty:
        details = [*(str(path) for path in missing), *(str(path) for path in empty)]
        raise FileNotFoundError(
            "Saidas minimas do multimodelo nao encontradas:\n"
            + "\n".join(details)
        )

    logging.getLogger(__name__).info(
        "Validacao concluida: posproc=%s variables=%s calibrations=%s",
        root,
        variables,
        calibrations,
    )


if __name__ == "__main__":
    main()
