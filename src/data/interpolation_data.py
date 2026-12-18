import xarray as xr
import logging
from src.data.echam_forecast import LAT_GPCP, LON_GPCP, interpolate_echam, normalize_echam_forecast
from src.config.loader import get_climatology_period
from src.config.paths import PATH_FCST, PATH_HCST, PATH_OBS
from src.config.config_models import build_model_dir_name, get_dim_names, forecast_file_path

logger = logging.getLogger(__name__)

#Os dados das previsões e observações do ERA5 serão interpolados para a grade dos dados do GPCP

def interpolate_to_gpcp(data, lat_dim="lat", lon_dim="lon"):
    """Interpola um Dataset/DataArray para a grade GPCP, como no BAM."""
    if data[lat_dim].values[0] > data[lat_dim].values[-1]:
        data = data.sortby(lat_dim)
    return data.interp(
        {lat_dim: LAT_GPCP, lon_dim: LON_GPCP}, method="linear"
    )


def interpolation_hindcast_model(
        base: str,
        model: str,
        var: str,
        month_hcst: int
) -> None:
    
    start_year, end_year = get_climatology_period(base, month_hcst)
    years_climatology = range(start_year, end_year + 1)

    month_hcst = f"{month_hcst:02d}"

    name_model_dir = build_model_dir_name(model)

    dims_model = get_dim_names(
        base,
        model
    )

    dim_lat = dims_model["lat"]
    dim_lon = dims_model["lon"]
    
    for year in years_climatology:

        year_dir = (
            PATH_HCST /
            base /
            name_model_dir /
            str(year) 
        )

        path_hcst_file = (
            year_dir /
            f"{var}_monthly_{name_model_dir}_hcst_{year}{month_hcst}01.nc"
        )

        path_interp_file = (
            year_dir /
            f"{var}_monthly_{name_model_dir}_hcst_interp_{year}{month_hcst}01.nc"
        )

        if path_interp_file.exists():

            logger.info(
                f"Arquivo já interpolado: {path_interp_file} — pulando."
            )

            continue

        try:

            with xr.open_dataset(
                path_hcst_file, 
                decode_times=False                
            ) as hcst:

            
                ds_interp = interpolate_to_gpcp(hcst, dim_lat, dim_lon)

                # Salva o arquivo interpolado
                ds_interp.to_netcdf(path_interp_file)
                ds_interp.close()

                logger.info(
                    f"Arquivo interpolado: {path_interp_file}"
                    )
                
        except Exception:
            logger.exception(
                f"Erro ao interpolar {path_hcst_file}"
            )

def interpolation_forecast_model(
        base: str,
        model: str,
        var: str,
        year_fcst: int,
        month_fcst: int
) -> None:

    month_fcst = f"{month_fcst:02d}"

    name_model_dir = build_model_dir_name(model)

    dims_model = get_dim_names(
        base,
        model
    )

    dim_lat = dims_model["lat"]
    dim_lon = dims_model["lon"]

    year_dir = (
        PATH_FCST /
        base /
        name_model_dir /
        str(year_fcst) 
    )

    path_fcst_file = forecast_file_path(base, model, var, year_fcst, int(month_fcst))
    path_interp_file = path_fcst_file.with_name(
        path_fcst_file.name.replace('_fcst_', '_fcst_interp_')
    )

    if path_interp_file.exists():

        logger.info(
            f"Arquivo já interpolado: {path_interp_file} — pulando."
        )

        return

    try:

        with xr.open_dataset(
            path_fcst_file, 
            decode_times=False                
        ) as fcst:

        
            if model == "echam":
                normalized = normalize_echam_forecast(fcst, year_fcst, int(month_fcst))
                ds_interp = interpolate_echam(normalized)
            else:
                ds_interp = interpolate_to_gpcp(fcst, dim_lat, dim_lon)

            # Salva o arquivo interpolado
            ds_interp.to_netcdf(path_interp_file)
            ds_interp.close()

            logger.info(
                f"Arquivo interpolado: {path_interp_file}"
                )
            
    except Exception:
        logger.exception(
            f"Erro ao interpolar {path_fcst_file}"
        )
