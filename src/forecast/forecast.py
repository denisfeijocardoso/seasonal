import xarray as xr
from src.config.config_models import build_model_dir_name, get_dim_names, select_multimodel_members, forecast_file_path
from src.processing.data_processing import (
    build_periods_model,
    drop_auxiliary_coords,
    standardize_model_dims,
)
from src.config.loader import get_periods_aggregation
from src.config.paths import PATH_FCST

class Forecast:
    """Dados de previsão em tempo-real (real-time forecast)."""

    def __init__(
            self, 
            base: str, 
            var: str,
            year_fcst: int, 
            month_fcst: int,
            models_available: list[str]
    ):
        
        self.base = base
        self.var = var
        self.year_fcst = year_fcst
        self.month_fcst = month_fcst
        self.models_available = models_available
        self.multimodel_members = select_multimodel_members(models_available)

        self.periods = get_periods_aggregation()

    def load_data(
            self, 
            model:str
    ) -> xr.DataArray:
        ''' Carrega os dados das previsões em tempo-real para um modelo específico.'''

        name_model = build_model_dir_name(model)

        file_path = forecast_file_path(
            self.base, model, self.var, self.year_fcst, self.month_fcst,
            interpolated=True,
        )

        ds = xr.open_dataset(file_path, decode_times=False)
        if model == "echam":
            from src.data.echam_forecast import normalize_echam_forecast
            ds = normalize_echam_forecast(ds, self.year_fcst, self.month_fcst)

        ds = ds.squeeze()
        
        if len(ds.data_vars) != 1:
            raise ValueError(
                f"Esperava 1 variável, encontrei {list(ds.data_vars)}"
            )

        var_name = next(iter(ds.data_vars))
        da = ds[var_name]

        dims = get_dim_names(self.base, model)

        #Média Ensemble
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

        return da

    def calculate_periods(
        self,
        model: str
    ) -> dict[str, xr.DataArray]:
        '''Processa as previsões em tempo-real para um modelo específico
        para todos os períodos de acumulo/média'''

        da = self.load_data(model)

        model_fcst = build_periods_model(
                model, 
                self.var,
                self.year_fcst,
                self.month_fcst,
                da
        )

        return drop_auxiliary_coords(model_fcst)

    def load_models_available(self) -> dict[str, dict[str, xr.DataArray]]:    
        '''Processa as previsões em tempo-real para cada modelo disponível
        para todos os períodos de acumulo/média'''

        model_fcsts = {}
        
        for model in self.multimodel_members:

            model_fcsts[model] = self.calculate_periods(model)

        return model_fcsts

    def build_multimodel(self) -> dict[str, xr.DataArray]:
        '''Calcula a média multimodelo para todos os períodos de acúmulo/media
        a partir dos modelos disponíveis'''  

        # Verifica se há mais de um modelo disponível
        if len(self.multimodel_members) < 2:
            raise ValueError(
                "São necessários pelo menos 2 modelos para calcular o multimodelo."
            )
        
        fcst_models = self.load_models_available()
        
        multimodel = {}
            
        for period in self.periods:
            
            arrays = [
                fcst_models[model][period]
                .expand_dims(model=[model])
                for model in self.multimodel_members
            ]

            multimodel[period] = (
                xr.concat(arrays, dim="model")
                .mean(dim="model", skipna=True)
            )

        return multimodel

    def get_forecast(
            self,
            model: str
    ) -> dict[str, xr.DataArray]:
        
        if model == "multimodel":
            return self.build_multimodel()
            
        return self.calculate_periods(model)
