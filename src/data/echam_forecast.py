"""Normalização de previsões e interpolação de previsões e hindcasts do ECHAM4.6."""
import numpy as np
import xarray as xr


LAT_GPCP = np.arange(-88.75, 91.25, 2.5)
LON_GPCP = np.arange(1.25, 361.25, 2.5)


def interpolate_echam(dataset: xr.Dataset) -> xr.Dataset:
    """Interpola para a grade GPCP com longitude cíclica e extrapolação polar."""
    ordered = dataset.sortby("lat")
    cyclic = xr.concat(
        [
            ordered,
            ordered.isel(lon=slice(0, 1)).assign_coords(lon=[360.0]),
        ],
        dim="lon",
    )
    return cyclic.interp(
        lat=LAT_GPCP,
        lon=LON_GPCP,
        method="linear",
        kwargs={"fill_value": "extrapolate"},
    )


def normalize_echam_forecast(dataset: xr.Dataset, year: int, month: int) -> xr.Dataset:
    result = dataset
    if 'year' in result.dims:
        # Forecast usa o ano de emissao, inclusive dezembro (sem regra do hindcast).
        result = result.sel(year=year, drop=True)
    if 'month' in result.dims:
        values = result.month.values.astype(int)
        expected = (month - 1 + np.arange(len(values))) % 12 + 1
        if not np.array_equal(values, expected):
            raise ValueError('Meses do forecast ECHAM nao correspondem a emissao')
        result = result.rename(month='time').assign_coords(
            valid_month=('time', values), time=np.arange(len(values)),
        )
    if 'member' in result.dims:
        result = result.rename(member='ens')
    if 'time' not in result.dims or result.sizes['time'] < 5:
        raise ValueError('Forecast ECHAM precisa de pelo menos cinco meses')
    if len(result.data_vars) != 1:
        raise ValueError('Forecast ECHAM precisa conter uma unica variavel')
    name = next(iter(result.data_vars))
    result = result.copy()
    result[name].attrs = dict(result[name].attrs)
    if name == 'pr':
        result[name].attrs.update(units='mm', cell_methods='time: sum')
    elif name == 't2m':
        result[name].attrs.update(units='K', cell_methods='time: mean')
    else:
        raise ValueError(f'Variavel ECHAM nao reconhecida: {name}')
    return result
