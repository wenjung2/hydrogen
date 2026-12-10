# GCAM–BioSTEAM consequential LCA interface

The third LCA method in `biorefinery.model.create_model` is a soft link to
paired GCAM scenarios. GCAM should be run once for a counterfactual and once
with the biomass-H2 technology enabled. The resulting GCAM energy-flow
inventories must be characterized with year- and scenario-specific GREET
factors before they are passed back to BioSTEAM.

This separation is intentional: GCAM's direct CO2 output is not a complete
life-cycle inventory, and launching GCAM inside every BioSTEAM uncertainty
sample would be both slow and methodologically unclear.

## Automatic BioSTEAM-to-GCAM XML transfer

Running `biorefinery.model.run_model` now writes a validated GCAM add-on XML
after the uncertainty evaluation. The exporter:

1. reads the `GCAM interface` columns from `model.table`;
2. drops simulations missing any required GCAM value;
3. calculates the 50th percentile from the remaining simulations;
4. converts non-energy cost from 2016 to 1975 USD/GJ H2; and
5. writes either `biosteam_bioh2_p50.xml` or
   `biosteam_bioh2_ccs_current_static.xml` in GCAM's `add_ons` directory.

It writes XML only. It does not launch GCAM. If the destination exists, its
immediately previous version is retained beside it with a `.bak` suffix.

```python
from biorefinery.model import create_model, run_model

model = create_model(scenario=1)
run_model(N=100, model=model, export_gcam=True)
```

Use `gcam_output='path/to/file.xml'` to override the destination or
`export_gcam=False` to retain results without updating GCAM. The default
quantile is `gcam_quantile=0.50`.

An existing full-evaluation workbook can be transferred without rerunning
BioSTEAM:

```python
from biorefinery._gcam import export_static_gcam_xml

export_static_gcam_xml('path/to/full_evaluation.xlsx')
export_static_gcam_xml('path/to/ccs_full_evaluation.xlsx', ccs=True)
```

An improving pathway requires an independently evaluated BioSTEAM uncertainty
workbook for every technology vintage. This avoids relabeling the 2025 plant as
an improved future technology:

```python
from biorefinery._gcam import export_trajectory_gcam_xml

years = range(2025, 2051, 5)
export_trajectory_gcam_xml({year: f'results_{year}.xlsx' for year in years})
```

Pass `ccs=True` for the CCS trajectory. The exporter does not interpolate or
invent missing future technology years.

## CCS technology mapping

For a CCS case, use BioSTEAM's `GCAM interface` metric group to parameterize
GCAM's existing `biomass to H2 CCS` technology, not the unabated
`biomass to H2` technology. The mapping is:

| BioSTEAM metric | GCAM XML field |
| --- | --- |
| `regional biomass coefficient` | `minicam-energy-input name="regional biomass"/coefficient` |
| `regional natural gas coefficient` | `minicam-energy-input name="regional natural gas"/coefficient` |
| `elect_td_ind coefficient` | `minicam-energy-input name="elect_td_ind"/coefficient` |
| `water_td_ind_W coefficient` | withdrawal-water input coefficient |
| `water_td_ind_C coefficient` | consumption-water input coefficient |
| `standard-capture-component remove-fraction` | `standard-capture-component/remove-fraction` |
| `non-energy input cost excluding energy, water, and CO2 T&S` | non-energy `input-cost`, automatically converted from 2016 to 1975 USD/GJ H2 |

The reported carbon-storage output ratio is a diagnostic in Mt CO2/EJ H2.
GCAM computes storage demand internally from the fuel carbon coefficients and
`remove-fraction`; do not add the diagnostic as a second physical input.

BioSTEAM's plant-wide remove fraction is CO2 carbon delivered to storage divided
by biomass-plus-natural-gas carbon entering the plant. It is therefore not the
same quantity as A401's absorber recovery. The latter can remain 95% while the
GCAM removal fraction is lower because uncaptured process sources and carbon in
non-CO2 outlets are included in the plant boundary.

BioSTEAM assigns no transport-and-storage cost to the delivered CO2 stream.
GCAM's `carbon-storage` market prices that service, avoiding double counting.
The physical storage-output ratio remains a diagnostic only; GCAM calculates
storage demand internally from the fuel carbon coefficients and capture rate.

## Required long-table schema

Save a CSV with one row per scenario and GCAM model year:

```text
scenario,year,lifecycle_ghg_Mt_CO2e_per_yr,bio_h2_EJ_per_yr,foreground_ci_kg_CO2e_per_kg_H2
GCAM_SSP2,2025,<GREET-characterized total>,0,<blank>
GCAM_SSP2_BioSTEAM_p50,2025,<GREET-characterized total>,<GCAM biomass-H2 output>,<BioSTEAM CI used>
GCAM_SSP2,2030,<GREET-characterized total>,0,<blank>
GCAM_SSP2_BioSTEAM_p50,2030,<GREET-characterized total>,<GCAM biomass-H2 output>,<BioSTEAM CI used>
```

Units are Mt CO2e/yr and EJ H2 (LHV)/yr. The optional foreground-CI column is
strongly recommended. It lets the BioSTEAM uncertainty model replace the
foreground embedded in the deployment scenario instead of double counting it.

## Use

```python
from biorefinery.model import create_model

model = create_model(
    scenario=2,
    technology_year=2030,
    technology_baseline_overrides={
        # Use calibrated 2030 values keyed by parameter-workbook names.
        'Gasifier temperature': 870.0,
    },
    gcam_results='path/to/gcam_consequential_lca_results.csv',
    gcam_year=2030,
    gcam_counterfactual_scenario='GCAM_SSP2',
    gcam_deployment_scenario='GCAM_SSP2_BioSTEAM_p50',
)
results = model.metrics_at_baseline()
```

`technology_year` is the BioSTEAM plant-design vintage; `gcam_year` is the
GCAM operating/reporting period. For the main prospective pathway they should
match. A future technology year requires explicit baseline overrides so the
current 2025 plant cannot be silently relabeled as an improved plant.

For the distinct sensitivity "current plant in a future background," keep
`technology_year=2025`, select a future `gcam_year`, and set
`allow_mismatched_years=True`. This changes the GCAM background but keeps the
BioSTEAM foreground technology static.

The recommended paired GCAM horizon is 2025, 2030, 2035, 2040, 2045, and 2050.
Run the full sequence in GCAM, characterize both scenarios in each period, and
then select one paired year at a time with `gcam_year`.

The primary result is **Net consequential impact** (deployment minus
counterfactual). Negative values are climate benefits. The same result is also
reported as **GHG mitigation**, with climate benefits shown as positive.

For multiple years, cumulative mitigation is trapezoidally integrated between
the paired model years. Do not mix scenarios that use different socioeconomic,
carbon-price, or technology assumptions in a single pair.
