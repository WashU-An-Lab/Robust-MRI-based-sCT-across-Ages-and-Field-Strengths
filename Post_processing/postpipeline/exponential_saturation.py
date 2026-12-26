"""Univariate increasing exponential saturation fits for the saved DSC cohort."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def saturation_curve(scaled_x, parameters):
    baseline, fraction, rate_scaled = parameters
    amplitude = (1 - baseline) * fraction
    return baseline + amplitude * (-np.expm1(-rate_scaled * scaled_x))


def fit_saturation(x, y, origin, span, initial=None):
    """Bound DSC to [0, 1] and fit an increasing curve using multiple starts."""
    if span <= 0 or len(np.unique(x)) < 4:
        raise ValueError('Saturation fitting requires at least four distinct x values.')
    scaled_x = (np.asarray(x, dtype=float) - origin) / span
    y = np.asarray(y, dtype=float)
    if np.any((y < 0) | (y > 1)) or not np.isfinite(y).all():
        raise ValueError('DSC must contain finite values between 0 and 1.')
    starts = [np.array([np.quantile(y, .1), .8, rate])
              for rate in [.05, .5, 2., 10., 50.]]
    if initial is not None:
        starts.insert(0, initial)
    candidates = []
    for start in starts:
        result = least_squares(
            lambda parameters: saturation_curve(scaled_x, parameters) - y,
            start, bounds=([0., 0., 1e-6], [1., 1., 100.]),
            max_nfev=2000, ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        if result.success and np.isfinite(result.fun).all():
            candidates.append(result)
    if not candidates:
        raise ValueError('All exponential saturation optimization starts failed.')
    result = min(candidates, key=lambda candidate: np.dot(candidate.fun, candidate.fun))
    boundary = any(np.isclose(result.x, [0., 0., 1e-6], atol=1e-5)) or any(
        np.isclose(result.x, [1., 1., 100.], atol=1e-5)
    )
    return result.x, bool(boundary)


def physical_parameters(parameters, span):
    baseline, fraction, rate_scaled = parameters
    amplitude = (1 - baseline) * fraction
    return np.array([baseline, baseline + amplitude, amplitude, rate_scaled / span])


def fit_metrics(y, predicted, parameter_count):
    residual = y - predicted
    rss = float(residual @ residual)
    n = len(y)
    tss = float(np.sum((y - y.mean()) ** 2))
    # Count all estimated mean parameters, including the baseline/intercept.
    # AICc additionally counts the estimated residual variance.
    k = parameter_count + 1
    aic = n * np.log(max(rss / n, np.finfo(float).tiny)) + 2 * k
    return {
        'n': n, 'mean_parameters': parameter_count, 'rss': rss,
        'r_squared': 1 - rss / tss,
        'adjusted_r_squared': 1 - (rss / (n - parameter_count)) / (tss / (n - 1)),
        'rmse': np.sqrt(rss / n),
        'aicc': aic + 2 * k * (k + 1) / (n - k - 1),
    }


def analyze_saturation(data, output_prefix, bootstrap=200, seed=42):
    """Fit each predictor separately; these curves do not estimate unique effects."""
    from MI_plot import DISEASE_COLORS
    if bootstrap < 100:
        raise ValueError('Use at least 100 bootstrap resamples for saturation intervals.')
    if len(data) <= 5 or data.DSC.nunique() < 2:
        raise ValueError('Saturation comparison needs >5 subjects and varying DSC.')
    y = data.DSC.to_numpy(dtype=float)
    metrics, parameter_rows, curve_rows = [], [], []
    predictions = data[['SubjectID', 'Age', 'MI', 'DSC', 'Disease']].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    try:
        for ax, variable in zip(axes, ['Age', 'MI']):
            x = data[variable].to_numpy(dtype=float)
            origin, span = float(x.min()), float(np.ptp(x))
            parameters, boundary = fit_saturation(x, y, origin, span)
            grid = np.linspace(x.min(), x.max(), 250)
            grid_scaled = (grid - origin) / span
            fitted = saturation_curve((x - origin) / span, parameters)
            grid_fitted = saturation_curve(grid_scaled, parameters)
            linear_coef = np.polyfit(x, y, 1)
            linear_fitted = np.polyval(linear_coef, x)
            rng = np.random.default_rng(seed)
            boot_parameters, boot_predictions = [], []
            boundary_count = 0
            for _ in range(bootstrap):
                indices = rng.integers(0, len(data), len(data))
                try:
                    estimate, at_boundary = fit_saturation(
                        x[indices], y[indices], origin, span, initial=parameters
                    )
                except ValueError:
                    continue
                boot_parameters.append(physical_parameters(estimate, span))
                boot_predictions.append(saturation_curve(grid_scaled, estimate))
                boundary_count += int(at_boundary)
            if len(boot_parameters) < .9 * bootstrap:
                raise ValueError(f'{variable}: fewer than 90% of bootstrap fits converged.')
            ci = np.percentile(boot_parameters, [2.5, 97.5], axis=0)
            band = np.percentile(boot_predictions, [2.5, 97.5], axis=0)
            estimates = physical_parameters(parameters, span)
            for index, name in enumerate(['baseline_at_x0', 'plateau', 'amplitude', 'rate_k']):
                parameter_rows.append({
                    'variable': variable, 'parameter': name, 'estimate': estimates[index],
                    'ci95_lower': ci[0, index], 'ci95_upper': ci[1, index],
                    'x0': origin, 'x_unit': 'years' if variable == 'Age' else 'bits',
                    'bootstrap_requested': bootstrap, 'bootstrap_success': len(boot_parameters),
                    'bootstrap_boundary_fits': boundary_count,
                    'fit_at_boundary': boundary,
                })
            for name, prediction, count in [('linear', linear_fitted, 2),
                                             ('exponential_saturation', fitted, 3)]:
                metrics.append({'variable': variable, 'model': name,
                                **fit_metrics(y, prediction, count)})
            for i, x_value in enumerate(grid):
                curve_rows.append({'variable': variable, 'x': x_value,
                                   'predicted_dsc': grid_fitted[i],
                                   'ci95_lower': band[0, i], 'ci95_upper': band[1, i],
                                   'linear_dsc': np.polyval(linear_coef, x_value)})
            predictions[f'{variable}_saturation_dsc'] = fitted
            predictions[f'{variable}_linear_dsc'] = linear_fitted
            for disease, subset in data.groupby('Disease', observed=True):
                ax.scatter(subset[variable], subset.DSC, s=30, alpha=.8,
                           color=DISEASE_COLORS.get(disease, 'tab:gray'),
                           edgecolor='white', linewidth=.4, label=str(disease))
            ax.fill_between(grid, band[0], band[1], color='0.5', alpha=.18)
            ax.plot(grid, grid_fitted, color='black', linewidth=2, label='Exponential saturation')
            ax.plot(grid, np.polyval(linear_coef, grid), color='0.45', linestyle='--',
                    linewidth=1.5, label='Linear')
            ax.set_title(f'{variable} versus DSC')
            ax.set_xlabel('Age (years)' if variable == 'Age' else 'Mutual information (bits)')
            ax.grid(alpha=.18)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc='lower right')
            print(f'{variable} saturation: plateau={estimates[1]:.6f}, '
                  f'k={estimates[3]:.6f}, bootstrap={len(boot_parameters)}/{bootstrap}', flush=True)
        axes[0].set_ylabel('DSC')
        fig.suptitle('Univariate exponential saturation fits')
        fig.text(.5, .02, 'Shading: pointwise 95% bootstrap intervals for the fitted mean; no covariate adjustment.',
                 ha='center', fontsize=9, color='0.35')
        fig.tight_layout(rect=(0, .06, 1, .96))
        for extension in ['png', 'pdf']:
            fig.savefig(f'{output_prefix}_saturation.{extension}', dpi=300, bbox_inches='tight')
    finally:
        plt.close(fig)
    return [('saturation_models', pd.DataFrame(metrics)),
            ('saturation_parameters', pd.DataFrame(parameter_rows)),
            ('saturation_curves', pd.DataFrame(curve_rows)),
            ('saturation_predictions', predictions)]


def append_saturation_report(output_prefix, tables, bootstrap, seed):
    tables = dict(tables)
    metrics = tables['saturation_models'].set_index(['variable', 'model'])
    parameters = tables['saturation_parameters'].set_index(['variable', 'parameter'])
    lines = ['', '## Exponential saturation fitting', '',
             'Two separate univariate models are fitted on the same complete-case cohort: Age → DSC and MI → DSC. Neither model adjusts for the other predictor or Disease. Disease is used only to color the scatter points.', '',
             '`DSC(x) = L - (L - b) exp[-k (x - x0)]`, where `x0` is the observed minimum x, `b` is the fitted DSC at x0, `L` is the plateau, and `k` is the rate in inverse x units. Age and MI are used in their original units; the z-scores in the multivariable models are unchanged.', '',
             'The fit assumes an increasing saturating relationship, with `0 ≤ b ≤ L ≤ 1` and `k > 0`. For numerical stability, x is divided by its observed range during optimization; the fitted rate is reported in original units. The scaled rate is bounded to [1e-6, 100]; boundary fits are recorded in the parameter table. Multiple starting points are used.', '',
             '| Predictor | Fit | R² | Adjusted R²* | RMSE | AICc* |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for (variable, model), row in metrics.iterrows():
        lines.append(f'| {variable} | {model} | {row.r_squared:.6f} | '
                     f'{row.adjusted_r_squared:.6f} | {row.rmse:.6f} | {row.aicc:.3f} |')
    lines += ['', '| Predictor | Parameter | Estimate | Bootstrap 95% CI |',
              '| --- | --- | ---: | --- |']
    for (variable, name), row in parameters.iterrows():
        lines.append(f'| {variable} | {name} | {row.estimate:.6f} | '
                     f'[{row.ci95_lower:.6f}, {row.ci95_upper:.6f}] |')
    for variable in ['Age', 'MI']:
        linear, saturation = metrics.loc[(variable, 'linear')], metrics.loc[(variable, 'exponential_saturation')]
        x0 = parameters.loc[(variable, 'plateau'), 'x0']
        lines += ['', f'{variable}: x0 = {x0:.6f}. Saturation minus linear ΔR² = '
                  f'{saturation.r_squared - linear.r_squared:.6f}; ΔAICc = '
                  f'{saturation.aicc - linear.aicc:.3f} (lower AICc is preferred).']
        boundary_fits = int(parameters.loc[(variable, 'plateau'), 'bootstrap_boundary_fits'])
        if boundary_fits:
            lines += ['', f'{variable}: {boundary_fits}/{bootstrap} bootstrap fits reached an '
                      'optimization boundary. Treat the parameter intervals as conditional on '
                      'the imposed bounds; the data may not tightly identify the asymptote or rate.']
    lines += ['', f'Intervals use {bootstrap} subject-level pairs-bootstrap resamples with seed {seed}, refitting the curve on each resample with the original x0 and scaling. The shaded bands are pointwise intervals for the mean curve, not prediction intervals for individual subjects. Convergence and boundary counts are exported.', '',
              '*Adjusted R² here is the descriptive residual-degrees-of-freedom calculation `1 - [RSS/(n-p)]/[TSS/(n-1)]`, with p=2 for the line and p=3 for saturation. It is not a nonlinear-model significance test. Gaussian AICc counts p+1 parameters including the residual variance and omits the same additive likelihood constant from all models.', '',
              'The plateau describes the model asymptote and should not be treated as a proven biological or algorithmic ceiling. Intervals are conditional on the imposed increasing, bounded model; boundary estimates and extrapolation beyond the observed x range require particular care.', '',
              'These are in-sample trend comparisons. Their R² values and saturation parameters must not be used to rank the independent contributions of Age and MI; use the multivariable analyses above for that question.']
    report_path = Path(f'{output_prefix}_report.md')
    with report_path.open('a', encoding='utf-8') as report:
        report.write('\n'.join(lines) + '\n')
