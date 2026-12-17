"""Original seasonal point fitter, shared by legacy and vectorized fallback.

The estimator and its failure handling are unchanged. No sample is removed.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


def fit_survival(obs_pt, anomhcst):
    present = np.ones_like(obs_pt)

    df = pd.DataFrame({"obs": obs_pt, "anomhcst": anomhcst, "present": present})
    

    try:

        cox_model = CoxPHFitter()

        cox_model.fit(
            df, 
            duration_col="obs", 
            event_col="present"
        )

        coef = cox_model.params_["anomhcst"]
        basePEX = cox_model.baseline_survival_
        varx_clim = basePEX.index.values
        proby_clim = basePEX.values.flatten()    

    except Exception:

        coef = 0.0

        basePEX = pd.Series(
            np.linspace(1, 0, len(df)), 
            index=np.sort(df["obs"])
        )

        varx_clim = basePEX.index.values
        proby_clim = basePEX.values.flatten()
    
    return coef, varx_clim, proby_clim
