"""Experimental batched Cox: one covariate, unit weights, all events observed.

Columns are independent locations. Unsupported/unstable columns are evaluated
by the existing fitter. This engine is opt-in; its fallback is the original seasonal fitter.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, wait
from functools import lru_cache
import hashlib
import inspect
import logging

import numpy as np
import pandas as pd
from lifelines.fitters.coxph_fitter import SemiParametricPHFitter
from lifelines.utils import StepSizer

import lifelines

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def vectorized_supported():
    sources = (
        (SemiParametricPHFitter, '_newton_raphson_for_efron_model', 'b4f2a8c727b9069d498f4475863bd472fb2eeae5eaa0d5b75de3bae1c1ae60a3'),
        (SemiParametricPHFitter, '_compute_baseline_hazard', 'd7e81c8de1dec13fe9f6aef983cfde9cf465543cf8b6f16ccd22241faaf335a4'),
        (StepSizer, 'update', 'd2ed74c2e61df430a9914cc47fd5f476ca0fedd418d6c108de577cefc736c0cb'),
    )
    try:
        return lifelines.__version__ == '0.30.0' and all(
            hashlib.sha256(inspect.getsource(getattr(cls, name)).encode()).hexdigest() == expected
            for cls, name, expected in sources)
    except (AttributeError, OSError, TypeError):
        return False


def _tie_layout(times):
    n, p = times.shape
    rank = np.arange(n)[:, None]
    starts = np.vstack([np.ones((1, p), dtype=bool), times[1:] != times[:-1]])
    ends = np.vstack([times[:-1] != times[1:], np.ones((1, p), dtype=bool)])
    first = np.maximum.accumulate(np.where(starts, rank, 0), axis=0)
    last = np.minimum.accumulate(np.where(ends, rank, n - 1)[::-1], axis=0)[::-1]
    fraction = (rank - first) / (last - first + 1)
    return first, last, fraction


def efron_derivatives(x, times, beta, layout=None):
    """Efron Hessian, gradient and log likelihood, independently per column.

    Every sample is an observed event with weight one, exactly as _fit_survival.
    x and times must be sorted together by ascending observation in each column.
    """
    first, last, fraction = _tie_layout(times) if layout is None else layout
    scores = np.exp(x * beta[None, :])
    weighted_x = scores * x
    weighted_xx = weighted_x * x

    def risks(values):
        suffix = np.vstack([np.cumsum(values[::-1], axis=0)[::-1], np.zeros((1, values.shape[1]))])
        risk = np.take_along_axis(suffix, first, axis=0)
        tied = risk - np.take_along_axis(suffix, last + 1, axis=0)
        return risk - fraction * tied

    denom = risks(scores)
    numer = risks(weighted_x)
    second = risks(weighted_xx)
    expected_x = numer / denom
    gradient = np.sum(x, axis=0) - np.sum(expected_x, axis=0)
    hessian = np.sum(expected_x * expected_x - second / denom, axis=0)
    likelihood = beta * np.sum(x, axis=0) - np.sum(np.log(denom), axis=0)
    return hessian, gradient, likelihood


def fit_survival_block(observations, hindcast_anomaly):
    """Return the same (coefficient, curve x, survival) contract for each point."""
    from .cox_fitter import fit_survival as _fit_survival
    observations = np.asarray(observations, dtype=float)
    hindcast_anomaly = np.asarray(hindcast_anomaly, dtype=float)
    if observations.ndim != 2 or observations.shape != hindcast_anomaly.shape:
        raise ValueError('Entradas do bloco Cox devem ter forma (amostras, pontos) identica')
    n, p = observations.shape
    fits = [None] * p
    reasons = np.full(p, '', dtype=object)
    iterations = np.zeros(p, dtype=int)
    finite = np.isfinite(observations).all(axis=0) & np.isfinite(hindcast_anomaly).all(axis=0)
    reasons[~finite] = 'nonfinite'
    if not vectorized_supported() or n < 2:
        reasons[:] = 'unsupported'
    candidates = np.flatnonzero(reasons == '')
    if candidates.size:
        order = np.argsort(observations[:, candidates], axis=0, kind='stable')
        times = np.take_along_axis(observations[:, candidates], order, axis=0)
        raw = np.take_along_axis(hindcast_anomaly[:, candidates], order, axis=0)
        # pandas uses the same mean/std(ddof=1) convention as the stock fitter.
        frame = pd.DataFrame(raw)
        mean, std = frame.mean().to_numpy(), frame.std(ddof=1).to_numpy()
        good = np.isfinite(std) & (std > 0) & (std * std >= 1e-4)
        reasons[candidates[~good]] = 'low_variance'
        ids = candidates[good]
        times, raw, mean, std = times[:, good], raw[:, good], mean[good], std[good]
        with np.errstate(all='ignore'):
            x = (raw - mean) / std
            layout = _tie_layout(times)
            count = len(ids)
            beta, delta, previous = np.zeros(count), np.zeros(count), np.zeros(count)
            active = np.ones(count, dtype=bool)
            sizers = [StepSizer(0.95) for _ in range(count)]
            steps = np.full(count, 0.95)
            for iteration in range(1, 501):
                indices = np.flatnonzero(active)
                if not len(indices):
                    break
                beta[indices] += steps[indices] * delta[indices]
                subset_layout = tuple(v[:, indices] for v in layout)
                hessian, gradient, likelihood = efron_derivatives(x[:, indices], times[:, indices], beta[indices], subset_layout)
                update = gradient / -hessian
                valid = (np.isfinite(hessian) & np.isfinite(gradient) & np.isfinite(likelihood)
                         & np.isfinite(update) & (hessian < 0))
                failed = indices[~valid]
                reasons[ids[failed]] = 'numerical'
                active[failed] = False
                for local, position in enumerate(indices):
                    iterations[ids[position]] = iteration
                    if not valid[local]:
                        continue
                    norm = abs(update[local])
                    ll = likelihood[local]
                    decrement = gradient[local] * update[local] / 2
                    converged = (norm < 1e-7 or
                                 (previous[position] != 0 and abs(ll - previous[position]) / -previous[position] < 1e-9)
                                 or decrement < 1e-7)
                    if converged:
                        active[position] = False
                        if norm > 0.1:
                            reasons[ids[position]] = 'nonunique'
                    elif (iteration >= 500 or steps[position] <= 1e-5
                          or (abs(ll) < 1e-4 and norm > 1)):
                        active[position] = False
                        reasons[ids[position]] = 'convergence'
                    delta[position] = update[local]
                    previous[position] = ll
                    steps[position] = sizers[position].update(norm).next()
            # Breslow baseline, as in lifelines; Efron above is used for fitting.
            for position, point in enumerate(ids):
                if reasons[point]:
                    continue
                values, starts, counts = np.unique(times[:, position], return_index=True, return_counts=True)
                scores = np.exp(x[:, position] * beta[position])
                grouped = np.add.reduceat(scores, starts)
                risk = np.cumsum(grouped[::-1])[::-1]
                survival = np.exp(-np.cumsum(counts / risk))
                coefficient = beta[position] / std[position]
                if not np.isfinite(coefficient) or not np.isfinite(survival).all():
                    reasons[point] = 'baseline'
                else:
                    # Preserve numpy scalar promotion used by the seasonal fitter,
                    # notably when forecast anomalies are float32 (NEP 50).
                    fits[point] = (coefficient, values, survival)
    for point in range(p):
        if fits[point] is None:
            fits[point] = _fit_survival(observations[:, point], hindcast_anomaly[:, point])
            if not reasons[point]:
                reasons[point] = 'numerical'
    reason_counts = {str(reason): int(np.sum(reasons == reason)) for reason in np.unique(reasons) if reason}
    return fits, dict(points=p, vectorized=int(np.sum(reasons == '')),
                      fallback=int(np.sum(reasons != '')), fallback_reasons=reason_counts,
                      max_iterations=int(iterations.max()) if p else 0)


def _process_block(start, observations, anomaly, fields, compute_precipitation):
    from .cox import _products_from_survival
    fits, stats = fit_survival_block(observations, anomaly)
    products = []
    for point, (coefficient, values, survival) in enumerate(fits):
        products.append(_products_from_survival(
            coefficient, values, survival, observations.shape[0],
            fields['fcst_anomaly'][point], fields['obs_median'][point],
            fields['obs_tercinf'][point], fields['obs_tercsup'][point],
            compute_precipitation))
    return start, products, stats


def compute_vectorized_outputs(inputs, compute_precipitation=False, *, executor=None, block_size=256):
    from .cox import initialize_outputs, fill_outputs
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('Tamanho do bloco Cox deve ser inteiro positivo')
    n = inputs['ntime']
    nlat, nlon = inputs['nlat'], inputs['nlon']
    total = nlat * nlon
    outputs = initialize_outputs(n, nlat, nlon, compute_precipitation)
    obs = inputs['obs_total'].reshape(n, total)
    hc = inputs['hcst_anomaly'].reshape(n, total)
    fields = {key: inputs[key].reshape(total) for key in
              ['fcst_anomaly', 'obs_median', 'obs_tercinf', 'obs_tercsup']}
    totals = dict(points=0, vectorized=0, fallback=0, fallback_reasons={}, max_iterations=0)

    def arguments(start):
        end = min(start + block_size, total)
        return (start, obs[:, start:end], hc[:, start:end],
                {key: value[start:end] for key, value in fields.items()}, compute_precipitation)

    def store(result):
        start, products, stats = result
        for offset, point in enumerate(products):
            ilat, ilon = divmod(start + offset, nlon)
            fill_outputs(outputs, point, ilat, ilon, inputs['obs_median'], compute_precipitation)
        for key in ['points', 'vectorized', 'fallback']:
            totals[key] += stats[key]
        totals['max_iterations'] = max(totals['max_iterations'], stats['max_iterations'])
        for reason, count in stats['fallback_reasons'].items():
            totals['fallback_reasons'][reason] = totals['fallback_reasons'].get(reason, 0) + count

    starts = iter(range(0, total, block_size))
    if executor is None:
        for start in starts:
            store(_process_block(*arguments(start)))
    else:
        pending = set()
        limit = max(1, 2 * getattr(executor, '_max_workers', 1))
        for _ in range(limit):
            start = next(starts, None)
            if start is None:
                break
            pending.add(executor.submit(_process_block, *arguments(start)))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                store(future.result())
                start = next(starts, None)
                if start is not None:
                    pending.add(executor.submit(_process_block, *arguments(start)))
    logger.info('Cox vetorizado seasonal: %s', totals)
    return outputs, totals
