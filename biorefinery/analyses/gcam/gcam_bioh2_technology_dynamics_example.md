# GCAM Bio-H2 technology-dynamics example

Run date: 2026-08-24

## Question and experimental design

The experiment asks how GCAM responds when a Bio-H2 plant available in 2025 either remains unchanged or improves exogenously in future model periods. It separates a plant-technology pathway from the system conditions that determine deployment.

Three controlled comparisons were run through 2050:

1. unabated Bio-H2, current 2025 technology held constant;
2. unabated Bio-H2, identical in 2025 and improving from 2030 onward;
3. Bio-H2-CCS current versus improving, under both the SSP2 reference case and an illustrative CO2 tax starting at 25 in 2025 and increasing 5% per year.

The improvements are illustrative correlated pathway assumptions, not endogenous GCAM learning and not a literature-calibrated learning curve. They should ultimately be replaced with year-specific prospective BioSTEAM/GREET assumptions.

## Unabated Bio-H2 assumptions

| Year | Biomass input | Electricity input | Water W/C | Non-energy cost |
| --- | ---: | ---: | ---: | ---: |
| 2025 | 1.40155 | 0.11795 | 0.11863 | 2.00022 |
| 2030 | 1.37000 | 0.10800 | 0.11400 | 1.88000 |
| 2035 | 1.34000 | 0.09800 | 0.10900 | 1.75000 |
| 2040 | 1.31000 | 0.08800 | 0.10400 | 1.62000 |
| 2045 | 1.28000 | 0.07800 | 0.09900 | 1.50000 |
| 2050 | 1.25000 | 0.07000 | 0.09500 | 1.40000 |

The current case repeats the 2025 row in all periods. Energy coefficients are GJ input/GJ H2, water coefficients are m3/GJ H2, and non-energy cost uses the GCAM input currency basis. Natural-gas input is zero in this illustrative unabated pathway.

## Correct deployment result

The table sums all operating technology vintages in each model year. Physical energy outputs are EJ/yr.

| Year | Bio-H2, current | Bio-H2, improving | Change | Electrolysis, current | Electrolysis, improving | NG SMR, current | NG SMR, improving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025 | 0.000718 | 0.000718 | 0.0% | 0.000190 | 0.000190 | 0.003707 | 0.003707 |
| 2030 | 0.021261 | 0.024028 | +13.0% | 0.009721 | 0.009566 | 0.146288 | 0.144432 |
| 2035 | 0.043372 | 0.053622 | +23.6% | 0.026480 | 0.025864 | 0.363520 | 0.357404 |
| 2040 | 0.070690 | 0.096785 | +36.9% | 0.057671 | 0.055950 | 0.663280 | 0.650237 |
| 2045 | 0.091955 | 0.139297 | +51.5% | 0.092797 | 0.090126 | 0.943544 | 0.926221 |
| 2050 | 0.115653 | 0.197270 | +70.6% | 0.143624 | 0.139935 | 1.200401 | 1.180372 |

The improving pathway therefore produces a genuine GCAM dynamic: the two cases are identical in 2025, then the more efficient/less costly technology gains progressively more output. By 2050 its output is 0.0816 EJ/yr higher. Some of that growth displaces NG SMR and electrolysis, while some reflects price-responsive growth and interactions with the rest of the hydrogen system.

## CCS finding

`biomass to H2 CCS` remains at zero physical output in every reported period in both the current and improving cases. This remains true under the illustrative 25-and-5% CO2 tax. GCAM's built-in `gas ATR CCS` route is also inactive in that sensitivity.

This is not a solver failure: all periods solved normally. It means this policy/market environment does not cross the CCS entry threshold. Since the candidate is inactive, improving its coefficients cannot affect the energy system. A stronger climate constraint, a different CCS policy, or a targeted deployment/technology-share experiment is required before prospective Bio-H2-CCS improvements can produce system dynamics.

Do not interpret the very large serialized generalized cost of the inactive CCS technology as a plant levelized cost. GCAM reports it for a zero-output technology and it is not a valid TEA comparison. Use the explicit input coefficients and non-energy cost for model auditing, and use output/share changes to evaluate deployment.

## Files

- Current unabated case: `input/gcamdata/add_ons/biosteam_bioh2_p50.xml`
- Improving unabated case: `input/gcamdata/add_ons/biosteam_bioh2_improving.xml`
- Current CCS case: `input/gcamdata/add_ons/biosteam_bioh2_ccs_current_static.xml`
- Improving CCS case: `input/gcamdata/add_ons/biosteam_bioh2_ccs_improving.xml`

The GCAM batch and configuration files were restored to their original p50 setup after the runs.
