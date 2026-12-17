"""Prepara forecasts compartilhados BAM/Jaci e ECHAM46/FTP."""
import logging
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
import xarray as xr
from src.config.paths import PATH_FCST
from src.data.echam_forecast import normalize_echam_forecast

logger = logging.getLogger(__name__)
FTP_ROOT = 'ftp://ftp.funceme.br/modelagem/echam46/echam46_multi_member'


def validate_forecast(path: Path) -> None:
    with xr.open_dataset(path, decode_times=False) as ds:
        if len(ds.data_vars) != 1 or any(n == 0 for n in ds.sizes.values()):
            raise ValueError(f'Forecast invalido: {path}')
        if not bool(ds[next(iter(ds.data_vars))].notnull().any()):
            raise ValueError(f'Forecast sem dados: {path}')


def prepare_bam_forecast(year, month, variables, *, root=PATH_FCST):
    available = []
    for var in variables:
        name = f'{var}_monthly_bam12_fcst_{year}{month:02d}01.nc'
        source = root / 'bam12_jaci' / str(year) / name
        destination = root / 'bam12' / str(year) / name
        if destination.exists():
            validate_forecast(destination)
            available.append(destination)
            logger.info('BAM ja preparado: %s', destination)
        elif source.exists():
            validate_forecast(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            available.append(destination)
            logger.info('BAM movido: %s -> %s', source, destination)
        else:
            logger.warning('BAM nao recebido: %s', source)
    return available


def prepare_echam_forecast(year, month, variables, *, root=PATH_FCST):
    available = []
    for var in variables:
        name = f'{var}_monthly_echam46_fcst_{year}{month:02d}01.nc'
        destination = root / 'echam46' / str(year) / name
        if destination.exists():
            validate_forecast(destination)
            available.append(destination)
            logger.info('ECHAM ja preparado: %s', destination)
            continue
        url = f'{FTP_ROOT}/{var}_monthly_echam46_fcst_hind9120_{year}{month:02d}01.nc'
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f'.{name}.', suffix='.part', delete=False) as stream:
                temporary = Path(stream.name)
                logger.info('Baixando ECHAM: %s', url)
                with urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, stream)
            validate_forecast(temporary)
            with xr.open_dataset(temporary, decode_times=False) as ds:
                normalize_echam_forecast(ds, year, month)
                expected = 'pr' if var == 'prec' else 't2m'
                if expected not in ds:
                    raise ValueError(f'Variavel {expected} ausente: {url}')
            temporary.replace(destination)
            available.append(destination)
            logger.info('ECHAM instalado: %s', destination)
        except Exception:
            logger.exception('ECHAM indisponivel ou download invalido: %s', url)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return available
