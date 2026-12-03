"""Conditional Monte Carlo sensitivity intervals for the TreeCo M4 model.

These are not calibrated predictive intervals for carbon. The DBH SplitCP
radius is used only as an assumed scenario range. Growth and structural
uncertainties are not independently calibrated by this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


METHOD = "Conditional Monte Carlo sensitivity (not calibrated carbon coverage)"


def _uniform(u, lo, hi):
    if not np.isfinite([lo, hi]).all() or hi < lo:
        raise ValueError(f"Invalid sampling range: {lo}, {hi}")
    return lo + (hi - lo) * u


def _empirical(u, values, lower):
    values = np.asarray(values, dtype=float).ravel()
    values = np.sort(values[np.isfinite(values) & (values >= lower)])
    if not len(values):
        raise ValueError(f"No empirical calibration observations >= {lower}")
    return values[np.minimum((u * len(values)).astype(int), len(values) - 1)]


def sample_dbh(row, u, dimensions, cp_radius):
    d = float(row['DIAMETER_CM_IMAGE'])
    source = row['DIAMETER_SOURCE_FINAL_IMAGE']
    if source == 'citizen_category_improved':
        g = d * np.pi
        for midpoint, low, high in [(15, 0, 30), (45, 30, 60), (80, 60, 100)]:
            if np.isclose(g, midpoint):
                return _uniform(u, max(1., low / np.pi), high / np.pi)
        # M4 uses the empirical median for the 100+ cm category.
        empirical = np.asarray(dimensions.circumference_distribution, dtype=float).ravel()
        empirical = empirical[np.isfinite(empirical) & (empirical >= 100)]
        if len(empirical) and np.isclose(g, np.median(empirical)):
            return _empirical(u, empirical, 100) / np.pi
        raise ValueError(f"Unrecognised M4 circumference category: {g}")
    if source == 'model_inferred_dbh_final':
        if cp_radius is None:
            raise ValueError('Monte Carlo requires --dbh-conformal-csv for model DBH.')
        return _uniform(u, max(1., d - cp_radius), d + cp_radius)
    if source.startswith('model_inferred'):
        raise ValueError(f"Unverified model DBH source: {source}; do not apply unrelated SplitCP calibration.")
    if source.startswith('citizen') or source == 'observed_dbh':
        return _uniform(u, max(1., .8 * d), 1.2 * d)
    raise ValueError(f"Unsupported diameter source: {source}")


def sample_height(row, u, dimensions):
    h = float(row['HEIGHT_M_IMAGE'])
    source = row['HEIGHT_SOURCE_FINAL_IMAGE']
    minimum = 1.3 + 1e-6
    if source == 'citizen_category_improved':
        if np.isclose(h, 3.5):
            return _uniform(u, 2., 5.)
        if np.isclose(h, 7.5):
            return _uniform(u, 5., 10.)
        empirical = np.asarray(dimensions.height_distribution, dtype=float).ravel()
        empirical = empirical[np.isfinite(empirical) & (empirical >= 10)]
        if len(empirical) and np.isclose(h, np.median(empirical)):
            return _empirical(u, empirical, 10.)
        raise ValueError(f"Unrecognised M4 height category: {h}")
    if source.startswith('model_inferred'):
        for midpoint, lo, hi in [(2.5, minimum, 5.), (7.5, 5., 10.), (12.5, 10., 15.)]:
            if np.isclose(h, midpoint):
                return _uniform(u, lo, hi)
        if np.isclose(h, 17.5):
            return _empirical(u, dimensions.height_distribution, 15.)
        raise ValueError(f"Unrecognised model height class midpoint: {h}")
    if source == 'citizen_measured':
        return _uniform(u, max(minimum, h - 1.), h + 1.)
    if source == 'citizen_estimated':
        return _uniform(u, max(minimum, h - 2.5), h + 2.5)
    raise ValueError(f"Unsupported height source: {source}")


def _summary(draws, confidence):
    alpha = (1. - confidence) / 2.
    lo, med, hi = np.quantile(draws, [alpha, .5, 1. - alpha])
    return {'LOWER': float(lo), 'MEDIAN': float(med), 'UPPER': float(hi),
            'MEAN': float(np.mean(draws)), 'SD': float(np.std(draws, ddof=1))}


def propagate_carbon_uncertainty(image_rows, agg, dimensions, *, cp_radius=None,
                                 n_samples=10000, confidence=.90, seed=42):
    """Sample the same tree-level latent quantiles across its image rows.

    Each image retains its original allometric coefficients and central estimate.
    Stock and sequestration are averaged over exactly their respective valid
    image rows before aggregation. One global growth multiplier is shared
    across trees and between D and H, a deliberately correlated sensitivity
    scenario. Distinct tree IDs have independent dimension quantiles; within
    a tree D/H quantiles are independent (an unverified simplifying assumption).
    """
    if n_samples < 2 or not 0 < confidence < 1:
        raise ValueError('Require at least 2 samples and 0 < confidence < 1.')
    if agg['ID'].isna().any() or not agg['ID'].is_unique:
        raise ValueError('Monte Carlo requires unique, nonmissing entry IDs.')
    rng = np.random.default_rng(seed)
    growth_multiplier = rng.uniform(.5, 1.5, n_samples)
    result = agg.copy()
    result['CARBON_UNCERTAINTY_METHOD'] = 'unavailable (no valid stock)'
    result['MC_CONFIDENCE'] = np.nan
    result['MC_SAMPLES'] = np.nan
    result['MC_SEED'] = np.nan
    metrics = ('CARBON_STOCK_KG', 'CARBON_SEQUESTERED_KG_YR', 'CO2_SEQUESTERED_KG_YR')
    for name in metrics:
        for stat in ('LOWER', 'MEDIAN', 'UPPER', 'MEAN', 'SD'):
            result[f'{name}_MC_{stat}'] = np.nan
    totals = {scope: {name: np.zeros(n_samples) for name in metrics}
              for scope in ('all_valid', 'mapped')}
    counts = {scope: {name: 0 for name in metrics} for scope in totals}
    groups = image_rows.groupby('ID', sort=False)
    for idx, tree in result.iterrows():
        if not np.isfinite(tree['CARBON_STOCK_KG']):
            continue
        rows = groups.get_group(tree['ID'])
        rows = rows[np.isfinite(rows['CARBON_STOCK_KG_IMAGE'])]
        u_d, u_h = rng.random((2, n_samples))
        stock_sum = np.zeros(n_samples)
        seq_sum = np.zeros(n_samples)
        n_seq = 0
        central_stock, central_seq = [], []
        for _, row in rows.iterrows():
            d0, h0, b, c, stock0 = (float(row[k]) for k in (
                'DIAMETER_CM_IMAGE', 'HEIGHT_M_IMAGE', 'EXPONENT_B_IMAGE',
                'EXPONENT_C_IMAGE', 'CARBON_STOCK_KG_IMAGE'))
            try:
                d = sample_dbh(row, u_d, dimensions, cp_radius)
                h = sample_height(row, u_h, dimensions)
            except ValueError as exc:
                raise ValueError(f"Tree {tree['ID']}: {exc}") from exc
            # Algebraically identical to f_C*rho*a*D**b*H**c, with fixed rho,a,f_C.
            stock = stock0 * (d / d0)**b * (h / h0)**c
            stock_sum += stock
            central_stock.append(stock0)
            if np.isfinite(row['CARBON_SEQUESTERED_KG_YR_IMAGE']):
                gd, gh = (float(row[k]) for k in ('DIAMETER_GROWTH_CM_YR_IMAGE', 'HEIGHT_GROWTH_M_YR_IMAGE'))
                seq = stock * (b * gd / d + c * gh / h) * growth_multiplier
                seq_sum += seq
                n_seq += 1
                central_seq.append(stock0 * (b * gd / d0 + c * gh / h0))
        if not len(rows) or not np.isclose(np.mean(central_stock), tree['CARBON_STOCK_KG']):
            raise ValueError(f"Stock aggregation mismatch for ID {tree['ID']}")
        if n_seq and not np.isclose(np.mean(central_seq), tree['CARBON_SEQUESTERED_KG_YR']):
            raise ValueError(f"Sequestration aggregation mismatch for ID {tree['ID']}")
        draws = {'CARBON_STOCK_KG': stock_sum / len(rows)}
        if n_seq:
            draws['CARBON_SEQUESTERED_KG_YR'] = seq_sum / n_seq
            draws['CO2_SEQUESTERED_KG_YR'] = seq_sum / n_seq * (44. / 12.)
        mapped = pd.notna(tree['LATITUDE']) and pd.notna(tree['LONGITUDE']) and n_seq > 0
        for name, samples in draws.items():
            if not np.isfinite(samples).all():
                raise ValueError(f"Nonfinite simulated {name} for ID {tree['ID']}")
            for stat, value in _summary(samples, confidence).items():
                result.at[idx, f'{name}_MC_{stat}'] = value
            totals['all_valid'][name] += samples
            counts['all_valid'][name] += 1
            if mapped:
                totals['mapped'][name] += samples
                counts['mapped'][name] += 1
        result.at[idx, 'CARBON_UNCERTAINTY_METHOD'] = METHOD
        result.at[idx, 'MC_CONFIDENCE'] = confidence
        result.at[idx, 'MC_SAMPLES'] = n_samples
        result.at[idx, 'MC_SEED'] = seed
    summary = []
    for scope, sums in totals.items():
        for name, samples in sums.items():
            if not counts[scope][name]:
                continue
            mask = result[name].notna()
            if scope == 'mapped':
                mask &= result['LATITUDE'].notna() & result['LONGITUDE'].notna() & result['CARBON_SEQUESTERED_KG_YR'].notna()
            summary.append({'scope': scope, 'metric': name, 'entries': counts[scope][name],
                            'central': float(result.loc[mask, name].sum()),
                            'confidence': confidence, 'samples': n_samples, 'seed': seed,
                            'method': METHOD, **{k.lower(): v for k, v in _summary(samples, confidence).items()}})
    result.attrs['mc_summary'] = summary
    result.attrs['mc_assumptions'] = {
        'citizen_dbh_numeric': 'uniform +/-20%, truncated at 1 cm',
        'citizen_height_numeric': 'uniform +/-1 m, truncated above 1.3 m',
        'citizen_height_fallback': 'uniform +/-2.5 m, truncated above 1.3 m',
        'citizen_categories': 'uniform bounded categories; empirical open-ended categories',
        'model_dbh': 'uniform within truncated SplitCP range, assumed scenario, not a predictive distribution',
        'model_dbh_radius_cm': cp_radius,
        'model_height': 'uniform within predicted class; empirical H>=15 m for open class; classification errors omitted',
        'growth': 'single shared Uniform(0.5,1.5) multiplier for both growth rates across all entries',
        'dependence': 'same D and H quantiles for all images of each ID, D and H independent, dimensions independent across IDs',
        'fixed': 'wood density, carbon fraction, coefficients and taxonomy; model structural uncertainty omitted',
        'interval': 'central quantiles of scenario draws; not calibrated carbon prediction intervals',
    }
    return result
