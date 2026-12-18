from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import xarray as xr

from src.config.config_models import build_model_dir_name, get_list_models
from src.config.loader import get_climatology_period
from src.config.paths import PATH_HCST
from src.data.download_data import download_hcstfile_copernicus
from src.run.interpolation import run_interpolation_hindcast_models


NO_CDS_DOWNLOAD_MODELS = {"bam", "echam"}
NO_INTERPOLATION_MODELS = {"echam"}


@dataclass(frozen=True)
class HindcastRequirement:
    model: str
    variable: str
    year: int
    raw: Path
    interpolated: Path


@dataclass(frozen=True)
class HindcastReadinessReport:
    missing_raw: tuple[HindcastRequirement, ...]
    invalid_raw: tuple[HindcastRequirement, ...]
    missing_interpolated: tuple[HindcastRequirement, ...]
    invalid_interpolated: tuple[HindcastRequirement, ...]

    @property
    def ready(self) -> bool:
        return not any(
            (
                self.missing_raw,
                self.invalid_raw,
                self.missing_interpolated,
                self.invalid_interpolated,
            )
        )


def build_hindcast_requirements(
    month: int,
    variables: list[str] | tuple[str, ...],
    *,
    root: str | Path = PATH_HCST,
) -> list[HindcastRequirement]:
    """Resolve todos os hindcasts exigidos pela configuracao Copernicus."""

    if month < 1 or month > 12:
        raise ValueError("Mes precisa estar entre 1 e 12")

    start_year, end_year = get_climatology_period("copernicus", month)
    requirements: list[HindcastRequirement] = []
    for model in get_list_models("copernicus"):
        model_dir = build_model_dir_name(model)
        for variable in variables:
            for year in range(start_year, end_year + 1):
                directory = Path(root) / "copernicus" / model_dir / str(year)
                stem = f"{variable}_monthly_{model_dir}_hcst"
                suffix = f"{year}{month:02d}01.nc"
                requirements.append(
                    HindcastRequirement(
                        model=model,
                        variable=variable,
                        year=year,
                        raw=directory / f"{stem}_{suffix}",
                        interpolated=directory / f"{stem}_interp_{suffix}",
                    )
                )
    return requirements


def _valid_netcdf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 2000:
        return False
    try:
        with xr.open_dataset(path, decode_times=False) as dataset:
            if not dataset.data_vars:
                return False
            return all(size > 0 for size in dataset.sizes.values())
    except Exception:
        return False


def inspect_hindcasts(
    requirements: list[HindcastRequirement],
) -> HindcastReadinessReport:
    missing_raw: list[HindcastRequirement] = []
    invalid_raw: list[HindcastRequirement] = []
    missing_interpolated: list[HindcastRequirement] = []
    invalid_interpolated: list[HindcastRequirement] = []

    for requirement in requirements:
        if not requirement.raw.exists():
            missing_raw.append(requirement)
        elif not _valid_netcdf(requirement.raw):
            invalid_raw.append(requirement)

        if requirement.model in NO_INTERPOLATION_MODELS:
            continue
        if not requirement.interpolated.exists():
            missing_interpolated.append(requirement)
        elif not _valid_netcdf(requirement.interpolated):
            invalid_interpolated.append(requirement)

    return HindcastReadinessReport(
        tuple(missing_raw),
        tuple(invalid_raw),
        tuple(missing_interpolated),
        tuple(invalid_interpolated),
    )


def _unique_model_variables(
    requirements: tuple[HindcastRequirement, ...],
) -> list[tuple[str, str]]:
    return sorted({(item.model, item.variable) for item in requirements})


def _download_missing_raw(
    report: HindcastReadinessReport,
    month: int,
    logger: logging.Logger,
) -> None:
    missing = [
        item
        for item in report.missing_raw
        if item.model not in NO_CDS_DOWNLOAD_MODELS
    ]
    for item in missing:
        logger.info(
            "Baixando hindcast C3S ausente: model=%s var=%s year=%s month=%02d",
            item.model,
            item.variable,
            item.year,
            month,
        )
        download_hcstfile_copernicus(
            item.year,
            item.year,
            month,
            month,
            item.model,
            item.variable,
        )


def _interpolate_missing(
    report: HindcastReadinessReport,
    month: int,
    logger: logging.Logger,
) -> None:
    for model, variable in _unique_model_variables(report.missing_interpolated):
        if model in NO_INTERPOLATION_MODELS:
            continue
        logger.info(
            "Completando interpolacoes de hindcast: model=%s var=%s month=%02d",
            model,
            variable,
            month,
        )
        run_interpolation_hindcast_models(
            "copernicus",
            [model],
            variable,
            month,
        )


def _format_group(
    label: str,
    requirements: tuple[HindcastRequirement, ...],
) -> list[str]:
    if not requirements:
        return []
    grouped: dict[tuple[str, str], list[int]] = {}
    for item in requirements:
        grouped.setdefault((item.variable, item.model), []).append(item.year)
    lines = [f"{label}:"]
    for (variable, model), years in sorted(grouped.items()):
        lines.append(
            f"  {variable}/{model}: " + ", ".join(str(year) for year in years)
        )
    return lines


def format_readiness_report(report: HindcastReadinessReport) -> str:
    lines: list[str] = []
    for label, requirements in (
        ("brutos ausentes", report.missing_raw),
        ("brutos invalidos", report.invalid_raw),
        ("interpolados ausentes", report.missing_interpolated),
        ("interpolados invalidos", report.invalid_interpolated),
    ):
        lines.extend(_format_group(label, requirements))
    return "\n".join(lines) if lines else "todos os hindcasts estao prontos"


def ensure_copernicus_hindcasts_ready(
    month: int,
    variables: list[str] | tuple[str, ...],
    *,
    download_missing: bool = True,
    interpolate_missing: bool = True,
    logger: logging.Logger | None = None,
) -> HindcastReadinessReport:
    """Garante hindcasts brutos/interpolados de todos os modelos configurados."""

    log = logger or logging.getLogger(__name__)
    requirements = build_hindcast_requirements(month, variables)
    report = inspect_hindcasts(requirements)
    log.info("Auditoria inicial dos hindcasts Copernicus:\n%s", format_readiness_report(report))

    if report.invalid_raw or report.invalid_interpolated:
        raise RuntimeError(
            "Hindcasts Copernicus invalidos; corrija os arquivos antes da rodada:\n"
            + format_readiness_report(report)
        )

    if download_missing:
        _download_missing_raw(report, month, log)
        report = inspect_hindcasts(requirements)

    if interpolate_missing:
        _interpolate_missing(report, month, log)
        report = inspect_hindcasts(requirements)

    if not report.ready:
        raise FileNotFoundError(
            "Hindcasts Copernicus incompletos para a rodada:\n"
            + format_readiness_report(report)
        )

    log.info(
        "Hindcasts Copernicus prontos: month=%02d models=%s variables=%s years=%s-%s",
        month,
        list(get_list_models("copernicus")),
        list(variables),
        *get_climatology_period("copernicus", month),
    )
    return report
