"""Build a reviewer-response report from the latest saved DSC/HD95 cohorts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from MI_log_age import fit

folder=Path(__file__).resolve().parent/'MI_plots'
lines=['# Age, mutual information, and segmentation performance',
'## Analysis methods',
'For each outcome (DSC and HD95), ordinary least-squares regression with an intercept was fitted using ln(age), MI, and their combination. All three models for an outcome used the same 78 complete cases. Age was measured in years and natural-log transformed; subject 37 was assigned the user-confirmed age of 0.1 months (0.1/12 years). Coefficients below are unstandardized. Conventional 95% confidence intervals and two-sided p-values assume independent observations and homoscedastic errors. AIC uses Gaussian maximum likelihood, counting regression coefficients and residual variance. AIC comparisons are within an outcome; DSC and HD95 AICs should not be compared directly.',
'MI was calculated between each registered MRI and the 13.5-year-old reference MRI, as confirmed by the investigator, and is treated as a candidate registration-quality proxy. All 78 subjects were confirmed by the investigator to be 3T scans. The preprocessing, mask/region, and MI estimator must still be specified before submission.']
all_single=[]
for outcome in ['DSC','HD95']:
    prefix=folder/f'{outcome}_MI_mask_lnAge_MI_{outcome}'
    d=pd.read_csv(f'{prefix}_complete_cases.csv')
    models=pd.read_csv(f'{prefix}_model_comparison.csv')
    coef=pd.read_csv(f'{prefix}_coefficients.csv')
    vif=pd.read_csv(f'{prefix}_vif.csv')
    audit=json.loads(Path(f'{prefix}_audit.json').read_text())
    lines += [f'## {outcome}', '| Model | R squared | Adjusted R squared | AIC |','|---|---:|---:|---:|']
    for _,r in models.iterrows():
        label={'ln_age_only':f'{outcome} ~ ln(age)','MI_only':f'{outcome} ~ MI','ln_age_plus_MI':f'{outcome} ~ ln(age) + MI'}[r.model]
        lines.append(f'| {label} | {r.r_squared:.4f} | {r.adjusted_r_squared:.4f} | {r.aic:.2f} |')
    lines += ['### Joint-model coefficients','| Predictor | Beta | 95% CI | p-value | VIF |','|---|---:|---|---:|---:|']
    for _,r in coef.iloc[1:].iterrows():
        v=float(vif.loc[vif.predictor.eq(r.term),'VIF'].iloc[0])
        lines.append(f'| {r.term} | {r.coefficient:.5f} | [{r.ci95_lower:.5f}, {r.ci95_upper:.5f}] | {r.p_value:.6g} | {v:.4f} |')
    lines += ['### Single-predictor coefficients','| Predictor | Beta | 95% CI | p-value |','|---|---:|---|---:|']
    y=d[outcome].to_numpy()
    for field,label in [('ln_age','ln(age)'),('MI','MI')]:
        x=np.column_stack([np.ones(len(d)),d[field]])
        b,cov,se,df,r2=fit(x,y); margin=t.ppf(.975,df)*se[1]; p=2*t.sf(abs(b[1]/se[1]),df)
        lines.append(f'| {label} | {b[1]:.5f} | [{b[1]-margin:.5f}, {b[1]+margin:.5f}] | {p:.6g} |')
        all_single.append({'outcome':outcome,'predictor':label,'beta':b[1],'ci95_lower':b[1]-margin,'ci95_upper':b[1]+margin,'p_value':p})
    gain=models.iloc[2].r_squared-models.iloc[0].r_squared
    age_gain=models.iloc[2].r_squared-models.iloc[1].r_squared
    lines += [f'Adding MI to ln(age) increased R squared by {gain:.5f} ({100*gain:.3f} percentage points). Adding ln(age) to MI increased R squared by {age_gain:.5f} ({100*age_gain:.3f} percentage points). AIC(MI-only) minus AIC(ln(age)-only) was {audit["delta_aic_MI_minus_ln_age"]:.2f}, favoring the ln(age)-only model.']
lines += ['## Interpretation',
'Age was the stronger statistical predictor of both DSC and HD95 in this cohort. This conclusion is supported by three complementary findings: ln(age)-only models explained more variance than MI-only models and had substantially lower AIC; ln(age) remained significant after adjustment for MI; and adding ln(age) to MI produced a much greater increase in R squared than adding MI to ln(age). Older age was associated with higher DSC and lower HD95. MI was significant in the single-predictor models, but provided little additional explanatory value after accounting for age and was not significant in either joint model. The conclusion is based on model comparisons and incremental explained variance, not solely on comparing p-values. These are in-sample statistical associations, not causal effects or externally validated predictive performance.',
'VIF was 1.8946 for both predictors in both joint models, below the prespecified threshold of 5. Identical VIFs arise from identical predictor values and samples, irrespective of the outcome. With two predictors and an intercept, the two predictor VIFs are also identical.',
'The ln(age)-only model had a lower AIC than the joint model by only 0.48 for DSC and 1.54 for HD95. These small differences do not strongly distinguish those two specifications. The much larger AIC differences quoted above compare ln(age)-only with MI-only.',
'## Draft response to the reviewer',
'Thank you for highlighting the importance of registration to the 13.5-year-old reference MRI, particularly for infants whose anatomy differs substantially from the reference. To quantitatively examine the association between age, image similarity, and final segmentation performance, we performed additional regression analyses using natural-log-transformed age and mutual information (MI), considered as an image-similarity proxy for registration quality. We fitted age-only, MI-only, and joint models for DSC and HD95 using the same 78 complete cases, restricted to infants and children scanned at 3T. MI was calculated between each registered MRI and the 13.5-year-old reference MRI.',
'For DSC, the joint model had R squared = 0.6803 and adjusted R squared = 0.6718. The ln(age) coefficient was 0.03039 (95% CI 0.02431 to 0.03646; p = 2.18 x 10^-15), whereas the MI coefficient was -0.04028 (95% CI -0.10636 to 0.02581; p = 0.2285). For HD95, the joint model had R squared = 0.1729 and adjusted R squared = 0.1509. The ln(age) coefficient was -0.18194 (95% CI -0.29192 to -0.07196; p = 0.00150), whereas the MI coefficient was 0.40205 (95% CI -0.79500 to 1.59911; p = 0.5055). All predictor VIFs were 1.8946.',
'The age-only models explained more variation than the MI-only models (DSC: R squared 0.6740 versus 0.2566; HD95: 0.1680 versus 0.0532). The corresponding AIC differences, defined as AIC(MI-only) minus AIC(age-only), were 64.30 for DSC and 10.08 for HD95. Adding MI to the age-only models increased R squared by 0.0063 for DSC and 0.0049 for HD95. Conversely, adding ln(age) to the MI-only models increased R squared by 0.4237 for DSC and 0.1198 for HD95. Taken together, the model comparisons and joint-model coefficients support age as the stronger statistical predictor of segmentation performance, with MI providing little additional explanatory value beyond age. In the joint models, ln(age) remained statistically significant for both DSC (p = 2.18 x 10^-15) and HD95 (p = 0.00150), whereas MI was not statistically significant for DSC (p = 0.2285) or HD95 (p = 0.5055). VIF was 1.8946 for both predictors in both models, below the threshold of 5, indicating no concerning multicollinearity under this criterion. The age-related performance differences persisted after accounting for the measured image-similarity metric.',
'These additional analyses provide quantitative evidence that age has a stronger statistical association with performance than the measured MI proxy. However, MI measures image similarity rather than geometric alignment error and may reflect age-dependent anatomy and image appearance. We therefore interpret the results as showing that MI does not fully explain the observed age-related performance degradation; they do not establish that registration error is unimportant or exclude it as a causal contributor.',
'## Items to resolve before submission',
'- Specify exactly how MI was measured, including the registered image pair, region/mask, and estimator. Ensure the metric is independent of outcome-derived segmentation masks; otherwise disclose the dependency and avoid treating it as an independent registration-quality measure.\n- The investigator has confirmed that all 78 subjects were scanned at 3T; field strength was not independently checked against scanner metadata.\n- Add a direct geometric registration-quality assessment if the response needs to establish registration accuracy: for example, target registration error from independently annotated anatomical landmarks, reported by age group. Alternatively, a controlled comparison using an age-matched reference could assess sensitivity of final performance to the reference choice.\n- Verify residual diagnostics and consider a prespecified robust or sensitivity analysis, especially for HD95; conventional OLS inference has not been validated by residual diagnostics here.\n- Do not claim that a nonsignificant MI coefficient demonstrates no registration effect. Disease, scanner/protocol, and motion are not adjusted in these models.',
'## Data provenance',
'DSC sources: DSC_ages.xlsx and the updated DSC_MI_mask.xlsx. HD95 sources: HD95_ages.xlsx and HD95_MI_mask.xlsx. This report uses their saved latest complete-case analysis tables; it does not re-extract the Excel files.']
report = '\n\n'.join(lines)+'\n'
while '|\n\n|' in report:
    report = report.replace('|\n\n|','|\n|')
Path(folder/'Registration_age_MI_reviewer_report.md').write_text(report,encoding='utf-8')
pd.DataFrame(all_single).to_csv(folder/'Registration_age_MI_single_coefficients.csv',index=False)
print(pd.DataFrame(all_single).to_string(index=False))
print('Saved Registration_age_MI_reviewer_report.md')



