import xarray as xr
from src.config.config_models import build_model_dir_name, get_dim_names, select_multimodel_members
from src.processing.data_processing import (
    build_periods_model,
    drop_auxiliary_coords,
    standardize_model_dims,
)
from src.config.loader import get_periods_aggregation, get_climatology_period
from src.config.paths import PATH_HCST

class Hindcast:
    """Dados de previsão retrospectiva (hindcast)."""

    def __init__(
            self, 
            base: str, 
            var: str,
            month_hcst: int,
            models_available: list[str],
            *,
            align_echam: bool = False,
    ):
        
        self.align_echam = align_echam
        self.base = base
        self.var = var
        self.month_hcst = month_hcst
        self.models_available = models_available
        self.multimodel_members = select_multimodel_members(models_available)

        self.periods = get_periods_aggregation()

    def load_year(
        self, 
        model:str,
        year_hcst: int
    ) -> dict[str, xr.DataArray]:
        ''' Carrega os hindcasts para um determinado modelo e ano de climatologia '''

        name_model = build_model_dir_name(model)       

        file_path = (
            PATH_HCST / 
            self.base / 
            name_model/
            str(year_hcst)/
            f"{self.var}_monthly_{name_model}_hcst_interp_{year_hcst}{self.month_hcst:02d}01.nc"
        )

        with xr.open_dataset(file_path, decode_times=False) as ds:
            #ds = xr.open_dataset(file_path, decode_times=False)
            ds = ds.squeeze()

            if len(ds.data_vars) != 1:
                raise ValueError(
                    f"Esperava 1 variável, encontrei {list(ds.data_vars)}"
                )

            var_name = next(iter(ds.data_vars))
            da = ds[var_name]

            dims = get_dim_names(self.base, model)

            # Media ensemble quando o arquivo possui membros. Os arquivos
            # ECHAM 1991-2020 preservam os 20 membros na dimensao ens.
            if dims["member"] in da.dims:
                da = da.mean(dim=dims["member"], skipna=True)

            #Conversão de precipitação (m/s -> mm/dia)
            if (
                self.base == "copernicus" 
                and self.var == "prec"
                and model not in ("bam", "echam")
            ): 
                da = (da * 1000  * 86400)

            da = standardize_model_dims(da, dims)

            periods = build_periods_model(
                model, 
                self.var,
                year_hcst,
                self.month_hcst,
                da
            )

            periods_loaded = {
                k: y.load()
                for k,y in periods.items()
            }

            return drop_auxiliary_coords(periods_loaded)

    def load_year_members(
        self, 
        model: str,
        year_hcst: int
    ) -> dict[str, xr.DataArray]:
        '''Carrega hindcast mantendo a dimensão dos membros.'''

        name_model = build_model_dir_name(model)       

        file_path = (
            PATH_HCST / 
            self.base / 
            name_model/
            str(year_hcst)/
            f"{self.var}_monthly_{name_model}_hcst_interp_{year_hcst}{self.month_hcst:02d}01.nc"
        )

        with xr.open_dataset(file_path, decode_times=False) as ds:
            ds = ds.squeeze()

            if len(ds.data_vars) != 1:
                raise ValueError(
                    f"Esperava 1 variável, encontrei {list(ds.data_vars)}"
                )

            var_name = next(iter(ds.data_vars))
            da = ds[var_name]

            if (
                self.base == "copernicus" 
                and self.var == "prec"
                and model not in ("bam", "echam")
            ): 
                da = da * 1000 * 86400

            dims = get_dim_names(self.base, model)

            da = standardize_model_dims(
                da,
                dims,
                keep_member=True
            )

            periods = build_periods_model(
                model, 
                self.var,
                year_hcst,
                self.month_hcst,
                da
            )

            periods_loaded = {
                k: y.load()
                for k,y in periods.items()
            }

            return drop_auxiliary_coords(periods_loaded)

    def _climatology_file_year_offset(self, model: str) -> int:
        return int(self.align_echam and model == "echam" and self.month_hcst == 12)

    def load_years_climatology(
        self, 
        model: str
    )  -> dict[str, xr.DataArray]:
        '''Carrega os hindcasts de um determinado modelo 
        e gera os agregados para todo período de climatologia'''

        start_year, end_year = get_climatology_period(self.base, self.month_hcst)

        years_climatology = range(start_year, end_year + 1)
        # Na média, dezembro de Y dos demais modelos corresponde ao
        # arquivo ECHAM de rótulo Y+1. O último rótulo disponível é 2020.
        offset = self._climatology_file_year_offset(model)

        periods_by_year = {
            period: []
            for period in self.periods
        }

        for year in years_climatology:

            if offset and year + offset > 2020:
                continue
            periods = self.load_year(model, year + offset)

            for period, da in periods.items():
                
                da = da.expand_dims(year=[year])
                periods_by_year[period].append(da)

        hindcast = {}

        for period, das in periods_by_year.items():

            hindcast[period] = xr.concat(
                das,
                dim="year"
            )

        return hindcast 

    def load_years_climatology_members(
        self,
        model: str
    ) -> dict[str, xr.DataArray]:
        '''Carrega hindcasts com membros para todo o período climatológico.'''

        start_year, end_year = get_climatology_period(self.base, self.month_hcst)

        years_climatology = range(
            start_year, 
            end_year + 1
        )

        offset = self._climatology_file_year_offset(model)

        periods_by_year = {
            period: []
            for period in self.periods
        }

        for year in years_climatology:

            if offset and year + offset > 2020:
                continue
            periods = self.load_year_members(model, year + offset)

            for period, da in periods.items():

                if model == "cfs" and "member" in da.dims:
                    da = da.isel(member=slice(0, 24))

                if model == "geos" and "member" in da.dims:
                    da = da.isel(member=slice(0, 4))
                
                da = da.expand_dims(year=[year])
                periods_by_year[period].append(da)

        hindcast = {}

        for period, das in periods_by_year.items():

            hindcast[period] = xr.concat(
                das,
                dim="year"
            )

        return hindcast


    def load_available_models(self) -> dict[str, dict[str, xr.DataArray]]:    
        '''Processa os hindcasts para cada modelo da lista models_available
        para todos os períodos de agregamento'''

        model_hcsts = {}
        
        for model in self.multimodel_members:

            model_hcsts[model] = self.load_years_climatology(model)
            if self.align_echam and model == "echam" and self.month_hcst == 12:
                start, end = get_climatology_period(self.base, self.month_hcst)
                # Sem dezembro de 2020, a média desse ano usa os demais modelos.
                model_hcsts[model] = {
                    key: da.reindex(year=range(start, end + 1))
                    for key, da in model_hcsts[model].items()
                }

        return model_hcsts

    def build_multimodel(self) -> dict[str, xr.DataArray]:
        '''Calcula a média multimodelo para todos os períodos de agregamento
        a partir dos modelos disponíveis na lista models_available'''  

        if len(self.multimodel_members) < 2:
            raise ValueError(
                "São necessários pelo menos 2 modelos para calcular o multimodelo."
            )
        
        hcst_models = self.load_available_models()
        
        multimodel = {}
            
        for period in self.periods:
            
            arrays = [
                hcst_models[model][period]
                .expand_dims(model=[model])
                for model in self.multimodel_members
            ]

            multimodel[period] = (
                xr.concat(arrays, dim="model")
                .mean(dim="model", skipna=True)
            )

        return multimodel

    def get_hindcast(
        self,
        model: str
    ):
        if model == "multimodel":
            return self.build_multimodel()
            
        return self.load_years_climatology(model)        

    def get_hindcast_target(
        self,
        model: str,
        target_year: int
    ) -> dict[str, xr.DataArray]:

        if model == "multimodel":
            hcst_models = {}

            for available_model in self.multimodel_members:
                hcst_models[available_model] = self.load_year(
                    available_model,
                    target_year
                )

            target = {}

            for period in self.periods:

                arrays = [
                    hcst_models[available_model][period]
                    .expand_dims(model=[available_model])
                    for available_model in self.multimodel_members
                ]

                target[period] = (
                    xr.concat(arrays, dim="model")
                    .mean(dim="model", skipna=True)
                )

            return target

        return self.load_year(
            model,
            target_year
        )

    def compute_statistics(
        self, 
        model: str,
        exclude_year: int | None = None
    ) -> dict[str, dict[str, xr.DataArray]]:
        '''Calcula estatísticas climatológicas dos hindcasts.'''

        hcst = self.get_hindcast(model)

        hcst_statistics = {}

        for period, da in hcst.items():

            climatology = da

            if exclude_year is not None:
                climatology = da.drop_sel(
                    year=exclude_year,
                    errors="ignore"
                )

            mean = climatology.mean("year")

            hcst_statistics[period] ={
                "mean": mean,
                "std": climatology.std("year"),
                "anom": climatology - mean
            }

        return hcst_statistics
