import numpy as np
import pandas as pd
import xarray as xr
import calendar
from src.config.loader import get_periods_aggregation, get_climatology_period
from src.config.paths import PATH_OBS
from src.processing.data_processing import build_periods_obs

class Observation:
    """Dados observacionais."""

    def __init__(
        self, 
        base: str, 
        var: str, 
        month_obs: int,
        *,
        echam_labels: bool = False,
    ):
        self.base = base
        self.var = var
        self.month_obs = month_obs
        self.echam_labels = echam_labels

        self.periods = get_periods_aggregation()

        self.climatology_dates = self.get_climatology_dates()

    def get_climatology_dates(self) -> dict[int, list[pd.Timestamp]]:
        '''Gera um dicionário com todas as datas do período climatológico.'''
        
        start_year, end_year = get_climatology_period(self.base, self.month_obs)

        years_climatology = range(
            start_year, 
            end_year + 1
        )

        dates_by_year = {
            year: []
            for year in years_climatology
        }

        for year in years_climatology:

            start_date = pd.Timestamp(
                # Em dezembro, o rótulo do hindcast ECHAM indica o ano de JFM.
                year=year - 1 if self.echam_labels and self.month_obs == 12 else year,
                month=self.month_obs, 
                day=1
            )

            for i in range(5): #5 meses a frente

                dates_by_year[year].append(
                    start_date + pd.DateOffset(months=i)
                )
                
        return dates_by_year

    def load_year(
        self,
        year_climatology: int
    ) -> xr.DataArray:
        ''' Carrega os dados das observações para um determinado ano de climatologia. '''

        obs_config = {

            "prec": { 

                "var_name": "precip",

                "path": lambda year, month:(
                    PATH_OBS /
                    "gpcp"/
                    str(year) / 
                    f"obs_gpcp_prec_mon_mean_{year}{month:02d}01.nc"                
            ),

                "transform": lambda data, ndays: data * ndays
            },

            "t2mt": {

                "var_name": "t2m",

                "path": lambda year, month:(
                    PATH_OBS /
                    "era5"/ 
                    f"obs_era5_t2mt_monthly_interp_{year}{month:02d}01.nc"
                ),

                "transform": lambda data, ndays: data - 273.15                
            }
        }
        
        config = obs_config[self.var]

        monthly_data = []

        for lead, date in enumerate(
            self.climatology_dates[year_climatology]
        ):

            ndays = calendar.monthrange(
                date.year, 
                date.month
            )[1]

            file_name_obs = config["path"](
                date.year,
                date.month
            )

            ds = xr.open_dataset(
                file_name_obs, 
                decode_timedelta=True
            )

            da = ds[config["var_name"]]
            da = da.squeeze()

            da = config["transform"](
                da, 
                ndays
            )

            da = da.expand_dims(
                lead=[lead]
            )

            monthly_data.append(da)

        obs_data_year = xr.concat(
            monthly_data,
            dim="lead"
        )

        return obs_data_year

    def calculate_periods_year(
        self,
        year_climatology: int
    ) -> dict[str, xr.DataArray]:
        ''' Carrega os dados observados para um ano específico e calcula os períodos de agregamento. '''

        data = self.load_year(year_climatology)

        periods = build_periods_obs(
             self.var,
             data
        )

        periods_loaded = {
            k: y.load()
            for k, y in periods.items()
        }

        return periods_loaded

    def calculate_periods_all_years(self)  -> dict[str, xr.DataArray]:
        '''Calcula os agregados para todos os anos da climatologia'''

        periods_all_years = {
            period: []
            for period in self.periods
        }


        for year in self.climatology_dates:

            periods = self.calculate_periods_year(
                year
            )

            for period, da in periods.items():
                
                da = da.expand_dims(year=[year])
                periods_all_years[period].append(da)

        observations = {}

        for period, das in periods_all_years.items():

            observations[period] = xr.concat(
                das,
                dim="year"
            )

        return observations

    def compute_statistics(
        self,
        exclude_year: int | None = None
    ) -> dict[str, dict[str, xr.DataArray]]:
        '''Calcula as estatísticas climatológicas das observações.'''

        obs = self.calculate_periods_all_years()

        obs_statistics = {}

        for period, da in obs.items():

            climatology = da

            if exclude_year is not None:
                climatology = da.drop_sel(
                    year=exclude_year,
                    errors="ignore"
                )
            
            mean = climatology.mean("year")

            q1 = climatology.quantile(0.25, "year")
            q3 = climatology.quantile(0.75, "year")


            obs_statistics[period] = {
                "total": climatology,
                "mean": mean,
                "median": climatology.median("year"),
                "std": climatology.std("year"),
                "tinf": climatology.quantile(0.33, "year"),   
                "tsup": climatology.quantile(0.66, "year"),
                "iqr": q3 - q1,
                "anom": climatology - mean,
            }

        return obs_statistics

    def mean_std_anom_obs_gamma(self):
        '''Calcula a média, desvio padrão e anomalia da climatologia das observações'''

        obs_periods = self.calculate_obs_periods() 

        # Períodos que queremos calcular estatísticas
        selected_periods = ['mnth00','mnth01', 'mnth02', 'mnth03', 'mnth04',
                            'seas00', 'seas01', 'seas02']

        stats = {}

        for label in selected_periods:
            data = obs_periods.get(label)
            data_array = np.array(data)

            # Calcula média, desvio padrão e anomalias
            mean = np.nanmean(data_array, axis=0)
            median = np.nanmedian(data_array, axis=0)
            variance = np.nanvar(data_array, axis=0)
            std = np.nanstd(data_array, axis=0)
            tercil_inf = np.nanpercentile(data_array, 33.33, axis=0)
            tercil_sup = np.nanpercentile(data_array, 66.66, axis=0)
            quartil_inf = np.nanpercentile(data_array, 25, axis=0)
            quartil_sup = np.nanpercentile(data_array, 75, axis=0) 
            iqr_obs =  quartil_sup - quartil_inf         
            obs_total = data_array      
            anomaly = obs_total - mean     

            # Armazena os resultados
            stats[label] = {
                'total': obs_total,
                'mean': mean,      
                'median': median,
                'variance': variance,   
                'std': std,        
                'anomaly': anomaly,   
                'tercinf': tercil_inf,
                'tercsup': tercil_sup,
                "iqr": iqr_obs
            }

        return stats
