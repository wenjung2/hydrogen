# -*- coding: utf-8 -*-
"""
Created on Wed May 27 11:30:39 2026

@author: IGB
"""


import os
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
import numpy as np
import pandas as pd
import chaospy as cp
import biosteam as bst
from biosteam.process_tools import UnitGroup
from biosteam.evaluation import Model, Metric
import biorefinery
from biorefinery import (
    load_preferences_and_process_settings,
    price,
    CFs,
    HydrogenTEA,
    FOAKHydrogenTEA,
)
from biosteam.units.design_tools.cost_index import CEPCI_by_year
from biorefinery._lca import (
    ConsequentialBioH2LCA,
    GREET45VH2LCA,
    create_hydrogen_lca,
)
from biorefinery._gcam import (
    NOMINAL_NATURAL_GAS_C_KG_PER_GJ,
    default_gcam_addon_path,
    extract_gcam_quantile,
    export_static_gcam_xml,
    write_gcam_addon_xml,
)
from warnings import filterwarnings; filterwarnings('ignore')
import warnings

# BioSTEAM Model uses __slots__; parameter setters need tea/lca/etc. outside the flowsheet.
# PARAMETER_NAMESPACE = {}

H2_filepath = biorefinery.__file__.replace('\\__init__.py', '')
input_folder = os.path.join(H2_filepath, 'analyses', 'parameter_distributions')
os.makedirs(input_folder, exist_ok=True)

full_parameter_distributions_filename = 'parameter-distributions_full.xlsx'
full_parameter_distributions_filepath = os.path.join(input_folder, full_parameter_distributions_filename)

H2_results_filepath = H2_filepath + '\\analyses\\results\\'

# Parameters in parameter-distributions_full.xlsx (Sheet1) that only apply with CCS on.
_CCS_ONLY_PARAMETER_NAMES = frozenset({
    'CO2 capture ratio',
    'CO2 capture recovery',
})
# Legacy input rows to ignore before registering parameters or building setters.
# Capture and compression are inside the biorefinery gate; CO2 T&S is not.
_POST_GATE_CCS_PARAMETER_NAMES = frozenset({
    'ccs transport distance',
    'co2 transport and storage unit cost',
})
_FIXED_PARAMETER_NAMES = frozenset({
    'Internal rate of return',
    'Federal corporate tax rate',
    'Feedstock unit price',
    'Natural gas unit price (conventional)',
    'Electricity unit price (conventional)',
})

_LABOR_COST_REFERENCE_USD_YR = 3_651_112.0
_DRY_FEED_REFERENCE_TPD = 2_205.0
_CCS_ONLY_LOAD_MARKERS = (
    'A401.',
    'C401.',
    'F401.',
    'ccs_CO2',
)

_WU_REFERENCE_PARAMETER_BASELINES = {
    'gasifier temperature': 856.54,
    'wgs fresh steam/co ratio': biorefinery.system._SHIFT_STEAM_CO_RATIO,
}

_BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR = 2025
_GCAM_MODEL_YEARS = frozenset({
    2025, 2030, 2035, 2040, 2045, 2050,
    2055, 2060, 2065, 2070, 2075, 2080, 2085, 2090, 2095, 2100,
})

# These are the uncertainty outputs directly transferred by _gcam.py into a
# GCAM biomass-to-H2 technology. Keep the sensitivity table focused on inputs
# that can change GCAM technology choice and system outcomes.
GCAM_SENSITIVITY_METRICS = (
    'regional biomass coefficient',
    'regional natural gas coefficient',
    'elect_td_ind coefficient',
    'water_td_ind_W coefficient',
    'water_td_ind_C coefficient',
    'standard-capture-component remove-fraction',
    'non-energy input cost excluding energy, water, and CO2 T&S',
)

_PLANT_SCALE_PARAMETER = 'Feedstock dry flow'
_PLANT_SCALE_ANALYSIS_METRICS = (
    ('TEA', 'Minimum selling price'),
    ('TEA', 'Production rate (nameplate)'),
    ('TEA', 'Total capital investment'),
    ('TEA', 'Total installed equipment cost'),
    ('TEA', 'Annual operating cost (incl. electricity credit)'),
    ('TEA', 'Fixed operating cost'),
    ('GCAM interface', 'H2 energy output (LHV)'),
    ('GCAM interface', 'regional biomass coefficient'),
    ('GCAM interface', 'regional natural gas coefficient'),
    ('GCAM interface', 'elect_td_ind coefficient'),
    ('GCAM interface', 'water_td_ind_C coefficient'),
    ('GCAM interface', 'standard-capture-component remove-fraction'),
    (
        'GCAM interface',
        'non-energy input cost excluding energy, water, and CO2 T&S',
    ),
    ('LCA', 'Total GWP100a'),
    ('LCA - 45VH2-GREET', 'Well-to-gate carbon intensity'),
)

# Conditional future process state used for the paper's process-innovation
# comparison. Targets and uncertainty bounds stay inside the engineering ranges
# already represented by parameter-distributions_full.xlsx. Contextual inputs
# (feedstock properties, prices, scale, and LCA factors) are deliberately not
# shifted so that the case isolates process innovation.
IMPROVED_PROCESS_STATE = {
    'Plant annual operating days': {
        'baseline': 350.0,
        'distribution': ('triangular', 330.0, 350.0, 363.0),
    },
    'Gasifier steam/biomass ratio': {
        'baseline': 0.70,
        'distribution': ('triangular', 0.64, 0.70, 0.80),
    },
    'Gasifier heat-transfer efficiency': {
        'baseline': 0.98,
        'distribution': ('triangular', 0.95, 0.98, 0.99),
    },
    'WGS fresh steam/CO ratio': {
        'baseline': 0.75,
        'distribution': (
            'triangular',
            0.693380286068271,
            0.75,
            0.8667253575853386,
        ),
    },
    'PSA H2 recovery ratio': {
        'baseline': 0.94,
        'distribution': ('triangular', 0.90, 0.94, 0.95),
    },
    'Boiler efficiency': {
        'baseline': 0.86,
        'distribution': ('triangular', 0.82, 0.86, 0.88),
    },
    'Turbogenerator efficiency': {
        'baseline': 0.91,
        'distribution': ('triangular', 0.87, 0.91, 0.935),
    },
    # Applied only when the CCS train is active. The target is intentionally
    # below the maximum because capture recovery has electricity and natural-
    # gas penalties in the completed sensitivity analysis.
    'CO2 capture recovery': {
        'baseline': 0.90,
        'distribution': ('triangular', 0.85, 0.90, 0.95),
    },
}

_MODEL_TECHNOLOGY_CASES = {}
_MODEL_TEA_BASES = {}
_MODEL_RUN_CONFIGS = {}
_MODEL_REVISION = hashlib.sha256(b''.join(
    path.read_bytes() for path in sorted(Path(__file__).parent.glob('*.py'))
)).hexdigest()

# The financial and construction assumptions are defined in
# FOAKHydrogenTEA.default_assumptions. This state replaces only the operating-
# day uncertainty loaded from the nth-plant-oriented parameter workbook.
FOAK_UNCERTAINTY_STATE = {
    'Plant annual operating days': {
        'baseline': 300.0,
        'distribution': ('triangular', 275.0, 300.0, 320.0),
    },
}


def _normalize_technology_case(value):
    value = str(value).strip().lower()
    if value not in ('current', 'improved'):
        raise ValueError("technology_case must be 'current' or 'improved'.")
    return value


def _normalize_tea_basis(value):
    value = str(value).strip().lower()
    if value not in ('foak', 'nth'):
        raise ValueError("tea_basis must be 'foak' or 'nth'.")
    return value


def _apply_foak_uncertainty_state(model):
    """Apply transparent FOAK availability assumptions and uncertainty."""
    parameters = {p.name.casefold(): p for p in model.parameters if p.active}
    missing = sorted(
        name for name in FOAK_UNCERTAINTY_STATE
        if name.casefold() not in parameters
    )
    if missing:
        raise ValueError(
            'FOAK parameter(s) are unavailable: ' + ', '.join(missing)
        )
    for name, configuration in FOAK_UNCERTAINTY_STATE.items():
        parameter = parameters[name.casefold()]
        shape, lower, midpoint, upper = configuration['distribution']
        if shape != 'triangular':
            raise ValueError(f'Unsupported FOAK distribution: {shape!r}.')
        parameter.baseline = float(configuration['baseline'])
        parameter.distribution = cp.Triangle(lower, midpoint, upper)


def _apply_improved_process_state(model, ccs_enabled):
    """Apply future engineering targets and target-centered uncertainty."""
    parameters = {
        p.name.casefold(): p for p in model.parameters if p.active
    }
    required = {name.casefold() for name in IMPROVED_PROCESS_STATE}
    if not ccs_enabled:
        required.remove('CO2 capture recovery'.casefold())
    missing = sorted(required - set(parameters))
    if missing:
        raise ValueError(
            'Improved-process parameter(s) are unavailable: '
            + ', '.join(missing)
        )

    applied = {}
    for name, configuration in IMPROVED_PROCESS_STATE.items():
        parameter = parameters.get(name.casefold())
        if parameter is None:
            continue
        shape, lower, midpoint, upper = configuration['distribution']
        if shape != 'triangular':
            raise ValueError(f'Unsupported improved distribution: {shape!r}.')
        parameter.baseline = float(configuration['baseline'])
        parameter.distribution = cp.Triangle(lower, midpoint, upper)
        applied[name] = dict(configuration)
    return applied


def _validate_model_year(value, name):
    """Return an integer GCAM/BioSTEAM model year with clear validation."""
    try:
        year = int(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{name} must be an integer model year.') from err
    if year != value or year not in _GCAM_MODEL_YEARS:
        choices = ', '.join(str(i) for i in sorted(_GCAM_MODEL_YEARS))
        raise ValueError(f'{name} must be one of: {choices}.')
    return year


def _is_ccs_only_parameter(param):
    name = (param.name or '').strip()
    if name in _CCS_ONLY_PARAMETER_NAMES:
        return True
    setter = getattr(param, 'setter', None)
    source = getattr(setter, '__source__', '') or ''
    return any(marker in source for marker in _CCS_ONLY_LOAD_MARKERS)


def _biorefinery_gate_parameter_rows(distributions):
    """Ignore legacy downstream CCS inputs without modifying the workbook."""
    names = distributions['Parameter name'].str.strip().str.casefold()
    return distributions.loc[~names.isin(_POST_GATE_CCS_PARAMETER_NAMES)]


def _patch_ccs_only_parameters(model, ccs_enabled):
    """Remove fixed assumptions and, without capture, CCS-only parameters."""
    patched = []
    retained = []
    for p in model.parameters:
        name = (p.name or '').strip()
        remove = name in _FIXED_PARAMETER_NAMES
        remove = remove or (not ccs_enabled and _is_ccs_only_parameter(p))
        if p.active and remove:
            patched.append(p.name)
        else:
            retained.append(p)
    if patched:
        model.parameters = retained
    return patched


#%%
def create_model(
        scenario=1, combustor_oxidant='o2',
        technology_year=2025, technology_case='current', tea_basis='foak',
        technology_baseline_overrides=None,
        greet_electricity_region='U.S. Total', greet_electricity_CI=None,
        gcam_results=None, gcam_year=2025,
        gcam_counterfactual_scenario='GCAM_SSP2',
        gcam_deployment_scenario='GCAM_SSP2_BioSTEAM_p50',
        gcam_totals_include_foreground=True,
        allow_mismatched_years=False):
    """
    Build TEA/LCA model for a paper DFBR scenario.

    Parameters
    ----------
    scenario : int
        Passed to ``create_hydrogen_system`` (default 2). See that function
        for Scenario 1 / 2 / 3 presets.
    combustor_oxidant : {'o2', 'air'}
        R203 oxidant; default ``'o2'`` (paper ASU oxygen). Use ``'air'`` for
        ambient-air combustor comparison. See ``create_hydrogen_system``.
    technology_year : int
        BioSTEAM plant-design vintage. The calibrated current design is 2025.
        A later current-case year requires ``technology_baseline_overrides``;
        the named improved case supplies its own future targets. This prevents
        the static 2025 plant from being silently relabeled. The year also
        anchors the project duration: 25 years for the FOAK basis and 40
        years for the mature nth-plant comparison.
    technology_case : {'current', 'improved'}
        ``'current'`` retains the active parameter workbook. ``'improved'``
        applies the sensitivity-selected process targets and target-centered
        uncertainty in ``IMPROVED_PROCESS_STATE``. The improved state requires
        a future ``technology_year``.
    tea_basis : {'foak', 'nth'}
        Economic basis for the plant. ``'foak'`` is the transparent non-RAND
        case in :class:`FOAKHydrogenTEA` and is the default. ``'nth'`` retains
        the previous mature-plant assumptions for comparison.
    technology_baseline_overrides : mapping, optional
        Future-vintage baseline values keyed by names in the parameter
        distribution workbook, for example ``{'Gasifier temperature': 875}``.
        These update baseline setters only; uncertainty distributions remain
        those defined in the workbook.
    greet_electricity_region : str
        Official December 2025 45VH2-GREET grid region used by the second LCA
        method. Defaults to the model's ``'U.S. Total'`` factor; use the actual
        plant region for a facility-specific assessment.
    greet_electricity_CI : float, optional
        Override in kg CO2e/kWh for a qualifying EAC-backed electricity mix.
        When supplied, this takes precedence over ``greet_electricity_region``.
    gcam_results : path-like or pandas.DataFrame, optional
        Paired GCAM/GREET prospective life-cycle results for the third LCA
        method. See ``ConsequentialBioH2LCA`` for the required long-table
        schema. GCAM is deliberately not run for every BioSTEAM sample.
    gcam_year : int
        GCAM operating/reporting year selected from the paired results table.
        This does not alter the BioSTEAM plant design.
    gcam_counterfactual_scenario, gcam_deployment_scenario : str
        Paired GCAM scenario names. Defaults match the local SSP2 database.
    gcam_totals_include_foreground : bool
        Whether ``lifecycle_ghg_Mt_CO2e_per_yr`` already includes the
        BioSTEAM foreground used to generate the deployment scenario.
    allow_mismatched_years : bool
        If False, loading GCAM results requires ``technology_year`` to equal
        ``gcam_year``. Set True only for an intentional experiment such as a
        fixed 2025 plant operating in a 2050 background system.
    """
    technology_case = _normalize_technology_case(technology_case)
    tea_basis = _normalize_tea_basis(tea_basis)
    technology_year = _validate_model_year(
        technology_year, 'technology_year')
    gcam_year = _validate_model_year(gcam_year, 'gcam_year')
    if technology_baseline_overrides is not None:
        if not isinstance(technology_baseline_overrides, Mapping):
            raise TypeError('technology_baseline_overrides must be a mapping.')
        technology_baseline_overrides = dict(technology_baseline_overrides)
    else:
        technology_baseline_overrides = {}
    if (
            technology_year != _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR
            and technology_case == 'current'
            and not technology_baseline_overrides):
        raise ValueError(
            f'No calibrated BioSTEAM assumptions were supplied for '
            f'technology_year={technology_year}. Provide '
            'technology_baseline_overrides, or use technology_year=2025 for '
            'the current static plant.'
        )
    if (
            technology_case == 'improved'
            and technology_year == _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR):
        raise ValueError(
            "technology_case='improved' requires a future technology_year "
            '(2030 or later).'
        )
    if (
            gcam_results is not None
            and technology_year != gcam_year
            and not allow_mismatched_years):
        raise ValueError(
            f'technology_year={technology_year} and gcam_year={gcam_year} do '
            'not match. Set allow_mismatched_years=True only when this is an '
            'intentional static-technology/future-background experiment.'
        )

    system = biorefinery.create_hydrogen_system(
        scenario=scenario, combustor_oxidant=combustor_oxidant,
    )
    ccs_enabled = scenario in (2, 3)

    u = system.flowsheet.unit
    s = system.flowsheet.stream

    # Unit groups
    handling_drying = UnitGroup('handling_drying', units = [i for i in system.units if \
                                                            i.ID[1] in ('1')])
        
    gasification = UnitGroup('gasification', units=[
        i for i in system.units if i.ID[1] == '2' and i.ID != 'U201'
    ])
        
    _ccs_capture_unit_ids = ('F401', 'A401', 'H901', 'F901', 'M903', 'S901', 'M902', 'C401')
    if ccs_enabled:
        _ccs_unit_ids = ('H403',) + _ccs_capture_unit_ids
    else:
        _ccs_unit_ids = ()
    
    carbon_capture = UnitGroup('carbon_capture',
                               units=[i for i in system.units if i.ID in _ccs_unit_ids],)
    
    cleanup_conditioning = UnitGroup('cleanup_conditioning',
                                     units=[i for i in system.units if i.ID[1] in ('3')])
    
    shift_conversion = UnitGroup('shift_conversion',
                                 units=[i for i in system.units if i.ID[1] in ('4') and i.ID not in _ccs_unit_ids])
    
    psa = UnitGroup('psa', units = [i for i in system.units if i.ID[1] in ('5')])

    air_separation = UnitGroup(
        'air_separation',
        units=[i for i in system.units if i.ID == 'U201'],
    )
        
    facilities = UnitGroup('facilities', units = [i for i in system.units if \
                                                  i.ID in ('BT','CWP', 'CT', 'PWC', 'ADP', 'CIP', 'FWT')])
                                                  
    BT = UnitGroup('BT', units = [i for i  in system.units if \
                                  i.ID in ('BT')])

    CT = UnitGroup('CT', units = [i for i  in system.units if \
                                  i.ID in ('CT')])
                                  
    other_facilities = UnitGroup('other_facilities', units = [i for i in facilities if \
                                    i.ID not in ('BT', 'CT')])

    process_groups = [handling_drying, gasification, cleanup_conditioning, carbon_capture, shift_conversion, \
                      psa, BT, CT, other_facilities]
    if air_separation.units:
        process_groups.insert(6, air_separation)

    process_groups_dict = {}
    for i in range(len(process_groups)):
        group = process_groups[i]
        process_groups_dict[group.name] = group


    load_preferences_and_process_settings(T='K',
                                          flow_units='kg/hr',
                                          N=100,
                                          P_units='Pa',
                                          CE=CEPCI_by_year[2016], # Year 2016, to be consistent with H2A and csv
                                          indicator='GWP100',
                                          electricity_EI=CFs['GWP_100']['Electricity'],
                                          electricity_price=price['electricity'],)

    system.set_tolerance(rmol=1e-6, mol=1e-5, maxiter=400)

    get_flow_tpd = lambda: (s.feedstock.F_mass-s.feedstock.imass['H2O'])*24/907.185

    if tea_basis == 'foak':
        tea_class = FOAKHydrogenTEA
        duration = (technology_year, technology_year + 25)
        economic_assumptions = {}
    else:
        tea_class = HydrogenTEA
        duration = (technology_year, technology_year + 40)
        economic_assumptions = {
            'IRR': 0.10,
            'operating_days': 330,
            'construction_schedule': (0.08, 0.60, 0.32),
            'startup_months': 3,
            'startup_FOCfrac': 1.0,
            'startup_salesfrac': 0.5,
            'startup_VOCfrac': 0.75,
            'WC_over_FCI': 0.05,
            'finance_interest': 0.037,
            'finance_years': 10,
            'finance_fraction': 0.60,
            'contingency': 0.15,
        }

    tea = tea_class(
                      system=system,
                      duration=duration,
                      inflation_rate=0.019,
                      depreciation='MACRS7', income_tax=0.21,
                      lang_factor=None,
                      OSBL_units=(u.BT, u.CT, u.CWP, u.PWC, u.ADP, u.CIP),
                      warehouse=0.0, site_development=0.0, additional_piping=0.0,
                      proratable_costs=0.15, field_expenses=0.02, construction=0.10,
                      land_cost=2751813,
                      labor_cost=(
                          _LABOR_COST_REFERENCE_USD_YR
                          * get_flow_tpd() / _DRY_FEED_REFERENCE_TPD
                      ),
                      labor_burden=0.9, property_insurance=0.007, maintenance=0.03,
                      steam_power_depreciation='MACRS20', boiler_turbogenerator=u.BT,
                      **economic_assumptions)
                                         
    system.operating_hours = tea.operating_days * 24
    get_annual_factor = lambda: tea.operating_days * 24

    feedstock_ID = 'cornstover'
    product_stream = s.hydrogen_product
    input_biogenic_carbon_streams = (s.feedstock,)


    # The conventional LCA parameter setters mutate their factor dictionary,
    # and its helper streams must be registered on this case's flowsheet.
    with system.flowsheet.temporary():
        lca = create_hydrogen_lca(
            system=system,
            CFs={key: values.copy() for key, values in CFs.items()},
            feedstock=s.feedstock,
            feedstock_ID=feedstock_ID,
            main_product=product_stream,
            carbon_capture_stream=s.ccs_CO2,
            main_product_chemical_IDs=['H2'],
            by_products=[],
            cooling_tower=u.CT,
            chilled_water_processing_units=u.CWP,
            boiler=u.BT, has_turbogenerator=True,
            add_EOL_GWP=True,
            input_biogenic_carbon_streams=input_biogenic_carbon_streams,
        )

    lca_45vh2 = GREET45VH2LCA(
        system=system,
        feedstock=s.feedstock,
        main_product=product_stream,
        carbon_capture_stream=s.ccs_CO2,
        natural_gas_streams=(s.natural_gas, s.combustor_ng),
        electricity_region=greet_electricity_region,
        electricity_CI=greet_electricity_CI,
    )

    lca_consequential = ConsequentialBioH2LCA(
        foreground_lca=lca_45vh2,
        gcam_results=gcam_results,
        year=gcam_year,
        counterfactual_scenario=gcam_counterfactual_scenario,
        deployment_scenario=gcam_deployment_scenario,
        totals_include_foreground=gcam_totals_include_foreground,
    )
                                          

    # =============================================================================
    # Metrics
    # =============================================================================
    # 0. TEA
    def get_product_stream_MSP():
        for i in range(3):
            product_price = tea.solve_price(product_stream)
        return product_price
    
    get_yield = lambda: product_stream.imass['H2'] / (s.feedstock.F_mass - s.feedstock.imass['Water']) * 1000 # in kg H2/dry MT biomass

    get_yield_annual = lambda: product_stream.imass['H2'] * get_annual_factor() / 1e6  # MM kg/yr pure H2
    get_yield_annual_nameplate = lambda: product_stream.imass['H2'] * 8760 / 1e6  # BCL 100% capacity
    get_purity_fraction = lambda: product_stream.imass['H2'] / product_stream.F_mass
    get_purity_percent = lambda: 100.0 * get_purity_fraction()

    # Report the headline MSP consistently per kg of contained hydrogen.
    get_MSP = lambda: get_product_stream_MSP() / get_purity_fraction()
    get_total_product_yield = lambda: product_stream.F_mass * get_annual_factor() / 1e6

    get_overall_TCI = lambda: tea.TCI / 1e6
    get_overall_installed_cost = lambda: tea.installed_equipment_cost / 1e6

    # annual operating cost
    get_overall_AOC = lambda: tea.AOC / 1e6
    get_material_cost = lambda: tea.material_cost / 1e6
    get_overall_FOC = lambda: tea.FOC / 1e6

    def get_NG_AOC():
        # BT fuel stream + optional Area 200 combustor makeup (same $/kg).
        cost = float(s.natural_gas.cost)
        if hasattr(s, 'combustor_ng'):
            cost += float(s.combustor_ng.cost)
        return cost * get_annual_factor() / 1e6
    # annual sale revenue from products, note that electricity credit is not included,
    # but negative sales from waste disposal are included
    # (i.e., wastes are products of negative selling price)
    get_annual_sale = lambda: tea.sales / 1e6

    # System power accounting. Positive balance means export; grid import is
    # reported separately as a positive burden to avoid sign ambiguity.
    get_electricity_balance = lambda: (
        system.get_electricity_production()
        - system.get_electricity_consumption()
    )
    get_grid_electricity_import = lambda: max(
        0.0, -get_electricity_balance(),
    )
    get_electricity_revenue = lambda: (
        get_electricity_balance() * bst.PowerUtility.price / 1e6
    )
    get_gross_electricity_consumption = lambda: (
        system.power_utility.consumption / 1e3
    )
    get_gross_electricity_production = lambda: (
        system.power_utility.production / 1e3
    )
    get_specific_electricity_consumption = lambda: (
        system.power_utility.consumption
        / max(float(product_stream.imass['H2']), 1e-12)
    )

    # Process I/O coefficients use gross product mass (H2 plus impurities),
    # deliberately without a hydrogen-purity correction.
    get_gross_h2_product_rate = lambda: float(product_stream.F_mass)

    def get_biomass_LHV_input():
        return (
            float(s.feedstock.LHV) / 1e6
            / max(get_gross_h2_product_rate(), 1e-12)
        )

    def get_natural_gas_LHV_input():
        natural_gas_LHV = float(s.natural_gas.LHV)
        if hasattr(s, 'combustor_ng'):
            natural_gas_LHV += float(s.combustor_ng.LHV)
        return (
            natural_gas_LHV / 1e6
            / max(get_gross_h2_product_rate(), 1e-12)
        )

    def get_fresh_water_input():
        # PWC purchases the consolidated process/boiler/cooling-tower makeup;
        # A401 makeup water is purchased independently. Do not add the PWC
        # demand streams again, and exclude inherent biomass moisture/recycles.
        fresh_water_streams = (
            u.PWC.makeup_reverse_osmosis_grade_water,
            u.PWC.makeup_process_water,
            s.makeup_water,
        )
        fresh_water_kg_hr = sum(
            float(stream.imass['Water']) for stream in fresh_water_streams
        )
        US_gal_hr = fresh_water_kg_hr / 3.785411784
        return US_gal_hr / max(get_gross_h2_product_rate(), 1e-12)
    
    def get_stored_co2_mass_rate():
        """Captured and conditioned CO2 at the biorefinery gate [kg/h]."""
        return float(s.ccs_CO2.imass['CO2'])

    def get_BT_dry_feed_tpd():
        fuel_mass = 0.0
        for stream in u.BT.ins[:2]:
            water = float(stream.imass['Water']) if 'Water' in stream.chemicals.IDs else 0.0
            fuel_mass += max(0.0, float(stream.F_mass) - water)
        return fuel_mass * 24.0 / 907.185

    get_BT_installed_active = lambda: u.BT.installed_cost / 1e6
    get_tar_reformer_installed = lambda: u.R301.installed_cost / 1e6
    get_psa_separator_installed = lambda: u.R501.installed_cost / 1e6
    get_psa_h2_compressor_installed = lambda: u.C501.installed_cost / 1e6
    get_psa_total_installed = lambda: (u.R501.installed_cost + u.C501.installed_cost) / 1e6
    get_syngas_compressor_power = lambda: u.K301.power_utility.consumption / 1e3
    get_syngas_compressor_installed = lambda: u.K301.installed_cost / 1e6
    get_syngas_compressor_suction_pressure = lambda: u.K301.ins[0].P / 1e5
    get_syngas_compressor_discharge_pressure = lambda: u.K301.outs[0].P / 1e5
    get_syngas_compressor_pressure_ratio = lambda: (
        u.K301.outs[0].P / max(u.K301.ins[0].P, 1e-12)
    )
    
    def get_co2_molar_rate(stream):
        """Return a stream's non-negative CO2 flow [kmol/h]."""
        if 'CO2' not in stream.chemicals.IDs:
            return 0.0
        return max(0.0, float(stream.imol['CO2']))

    def get_co2_stream_capture_fraction():
        """Fraction of outgoing CO2 in the captured stream at the plant gate."""
        stored_co2 = get_co2_molar_rate(s.ccs_CO2)
        emitted_co2 = sum(
            get_co2_molar_rate(stream)
            for stream in system.products
            if stream is not s.ccs_CO2
        )
        total_co2 = stored_co2 + emitted_co2
        if total_co2 <= 1e-12:
            return 0.0
        return min(1.0, max(0.0, stored_co2 / total_co2))

    def get_gcam_remove_fraction():
        """Stored carbon / modeled fuel-input carbon for GCAM's CCS component.

        GCAM applies remove-fraction to carbon implied by its biomass and
        natural-gas energy inputs, not merely to outlet streams already in the
        CO2 form. Its fuel carbon factors must be harmonized separately.
        """
        stored_carbon = max(0.0, float(s.ccs_CO2.get_atomic_flow('C')))
        input_carbon = sum(
            max(0.0, float(stream.get_atomic_flow('C')))
            for stream in (s.feedstock, s.natural_gas, s.combustor_ng)
        )
        if input_carbon <= 1e-12:
            return 0.0
        return min(1.0, max(0.0, stored_carbon / input_carbon))

    get_total_CCS_ratio = lambda: 100.0 * get_gcam_remove_fraction()

    def get_hxn_value(name):
        return max(0.0, float(getattr(u.HXN, name, 0.0))) / 1e6

    get_hxn_hot_utility_before = lambda: get_hxn_value('original_heat_util_load')
    get_hxn_hot_utility_after = lambda: get_hxn_value('actual_heat_util_load')
    get_hxn_heat_recovery = lambda: max(
        0.0, get_hxn_hot_utility_before() - get_hxn_hot_utility_after(),
    )

    get_captured_co2_rate = lambda: get_stored_co2_mass_rate() / 1e3
    get_ccs_specific_heating = lambda: (
        carbon_capture.get_heating_duty()
        / get_captured_co2_rate() if get_captured_co2_rate() > 0.0 else 0.0
    )
    get_ccs_specific_cooling = lambda: (
        carbon_capture.get_cooling_duty()
        / get_captured_co2_rate() if get_captured_co2_rate() > 0.0 else 0.0
    )
    get_ccs_specific_electricity = lambda: (
        carbon_capture.get_electricity_consumption() * 1e3
        / get_captured_co2_rate() if get_captured_co2_rate() > 0.0 else 0.0
    )
    def get_capture_source_rate(design_key):
        if not ccs_enabled:
            return 0.0
        return max(0.0, float(u.A401.design_results.get(design_key, 0.0))) / 1e3

    get_shifted_syngas_co2_rate = lambda: get_capture_source_rate(
        'Shifted syngas CO2 captured'
    )
    get_gasifier_flue_co2_rate = lambda: get_capture_source_rate(
        'Gasifier flue CO2 captured'
    )
    get_rectisol_co2_rate = lambda: get_capture_source_rate(
        'Rectisol gas CO2 captured'
    )
    get_chp_co2_rate = lambda: get_capture_source_rate('CHP flue CO2 captured')

    def get_co2_product_purity():
        total = float(s.ccs_CO2.F_mass)
        return 100.0 * get_stored_co2_mass_rate() / total if total > 0.0 else 0.0

    # GCAM uses energy input per unit of H2 energy output. These coefficients
    # are total plant coefficients for the selected BioSTEAM configuration;
    # CCS energy penalties are therefore already embedded and must not be
    # added again in GCAM.
    def get_h2_LHV_output():
        return max(0.0, float(product_stream.LHV)) / 1e6  # GJ/h

    def get_gcam_biomass_coefficient():
        return max(0.0, float(s.feedstock.LHV)) / 1e6 / max(
            get_h2_LHV_output(), 1e-12
        )

    def get_gcam_natural_gas_coefficient():
        natural_gas_LHV = sum(
            max(0.0, float(stream.LHV))
            for stream in (s.natural_gas, s.combustor_ng)
        )
        return natural_gas_LHV / 1e6 / max(get_h2_LHV_output(), 1e-12)

    def get_gcam_biomass_carbon_coefficient():
        """Carbon in the actual biomass feed [kg C/GJ biomass LHV]."""
        energy = max(0.0, float(s.feedstock.LHV)) / 1e6
        carbon = max(0.0, float(s.feedstock.get_atomic_flow('C'))) * 12.011
        return carbon / energy if energy > 1e-12 else 0.0

    def get_gcam_natural_gas_carbon_coefficient():
        """Carbon in both natural-gas feeds [kg C/GJ gas LHV]."""
        streams = (s.natural_gas, s.combustor_ng)
        energy = sum(max(0.0, float(stream.LHV)) for stream in streams) / 1e6
        carbon = sum(
            max(0.0, float(stream.get_atomic_flow('C'))) * 12.011
            for stream in streams
        )
        # The composition is undefined at zero flow. The nominal pure-CH4
        # factor preserves XML compatibility and contributes zero carbon.
        return carbon / energy if energy > 1e-12 else NOMINAL_NATURAL_GAS_C_KG_PER_GJ

    def get_gcam_input_carbon_intensity():
        """Carbon carried by GCAM's two fuel inputs [kg C/GJ H2]."""
        return (
            get_gcam_biomass_coefficient() * get_gcam_biomass_carbon_coefficient()
            + get_gcam_natural_gas_coefficient()
            * get_gcam_natural_gas_carbon_coefficient()
        )

    def get_gcam_stored_carbon_intensity():
        """Captured carbon available for downstream storage [kg C/GJ H2]."""
        return (
            max(0.0, float(s.ccs_CO2.get_atomic_flow('C'))) * 12.011
            / max(get_h2_LHV_output(), 1e-12)
        )

    def get_gcam_electricity_coefficient():
        # GCAM's elect_td_ind input is purchased electricity. Internal CHP
        # generation is already paid for through biomass/NG inputs.
        net_import_kW = max(
            0.0,
            float(system.power_utility.consumption)
            - float(system.power_utility.production),
        )
        return net_import_kW * 0.0036 / max(get_h2_LHV_output(), 1e-12)

    def get_fresh_water_mass_rate():
        return sum(
            float(stream.imass['Water']) for stream in (
                u.PWC.makeup_reverse_osmosis_grade_water,
                u.PWC.makeup_process_water,
                s.makeup_water,
            )
        )

    def get_gcam_water_withdrawal_coefficient():
        # kg water/h / 1000 = m3/h to engineering accuracy.
        return get_fresh_water_mass_rate() / 1000.0 / max(
            get_h2_LHV_output(), 1e-12
        )

    def get_gcam_water_consumption_coefficient():
        # PWC's explicit discharge is treated as return flow. Off-site
        # wastewater is conservatively not credited as an immediate return to
        # the source watershed. This boundary is stated separately from W.
        returned_water = max(
            0.0, float(u.PWC.outs[-1].imass['Water'])
        )
        consumed_water = max(0.0, get_fresh_water_mass_rate() - returned_water)
        return consumed_water / 1000.0 / max(get_h2_LHV_output(), 1e-12)

    def get_gcam_storage_output_ratio():
        # kg/GJ is numerically identical to Mt/EJ.
        return get_stored_co2_mass_rate() / max(get_h2_LHV_output(), 1e-12)

    def get_gcam_nonenergy_cost_excluding_ts():
        """Levelized non-market-input cost in 2016 USD/GJ H2.

        Biomass, natural gas, water, and purchased electricity are represented
        by separate GCAM markets. CO2 transport and storage is price-neutral
        in BioSTEAM and represented by GCAM's carbon-storage market. The
        residual is the appropriate BioSTEAM cost passed to GCAM's non-energy
        input, before conversion to the GCAM configuration's currency year.
        """
        rows = get_itemized_msp_usd_per_kg()
        included = (
            'Capital-related costs',
            'Fixed O&M',
            'Non-energy material costs',
            'Other variable costs (utilities excluding water and electricity)',
            'Other product costs',
            'Byproduct credits',
            'Tax and loss-carryforward interaction',
        )
        residual_usd_per_kg = sum(float(rows[i]) for i in included)
        h2_GJ_per_kg = get_h2_LHV_output() / max(
            float(product_stream.imass['H2']), 1e-12
        )
        return max(0.0, residual_usd_per_kg) / max(h2_GJ_per_kg, 1e-12)

    def get_itemized_msp_usd_per_kg():
        return tea.itemized_cost_table(
            product_stream,
            feedstock_ID='feedstock',
        )['USD/kg H2']

    def get_itemized_msp_row(row):
        return float(get_itemized_msp_usd_per_kg()[row])

    get_msp_breakdown_capital = lambda: get_itemized_msp_row('Capital-related costs')
    get_msp_breakdown_foc = lambda: get_itemized_msp_row('Fixed O&M')
    get_msp_breakdown_feedstock = lambda: get_itemized_msp_row('Feedstock costs')
    get_msp_breakdown_natural_gas = lambda: get_itemized_msp_row('Natural gas costs')
    get_msp_breakdown_water = lambda: get_itemized_msp_row('Water costs')
    get_msp_breakdown_nonenergy_material = lambda: get_itemized_msp_row(
        'Non-energy material costs'
    )
    get_msp_breakdown_electricity = lambda: get_itemized_msp_row(
        'Net electricity costs'
    )
    get_msp_breakdown_byproduct = lambda: get_itemized_msp_row('Byproduct credits')
    get_msp_breakdown_other_variable = lambda: get_itemized_msp_row(
        'Other variable costs (utilities excluding water and electricity)'
    )
    get_msp_breakdown_other_product = lambda: get_itemized_msp_row(
        'Other product costs'
    )
    get_msp_breakdown_tax_interaction = lambda: get_itemized_msp_row(
        'Tax and loss-carryforward interaction'
    )
    get_msp_breakdown_total = lambda: get_itemized_msp_row('Total (MSP)')
    get_msp_breakdown_total_minus_msp = lambda: get_msp_breakdown_total() - get_MSP()

    metrics = [Metric('Minimum selling price', get_MSP, '$/kg', 'TEA'),
               Metric('Yield', get_yield, 'kg H2/MT dry biomass', 'TEA'),
               Metric('Production rate', get_yield_annual, '10^6 kg/yr', 'TEA'),
               Metric('Production rate (nameplate)', get_yield_annual_nameplate, '10^6 kg/yr', 'TEA'),
               Metric('Product purity', get_purity_percent, '%', 'TEA'),
               Metric('Product-stream selling price', get_product_stream_MSP, '$/kg product', 'TEA'),
               Metric('Total product-stream production', get_total_product_yield, '10^6 kg/yr', 'TEA'),
               Metric('Total capital investment', get_overall_TCI, '10^6 $', 'TEA'),
               Metric('Total installed equipment cost', get_overall_installed_cost, '10^6 $', 'TEA'),
               Metric('Annual operating cost (incl. electricity credit)', get_overall_AOC, '10^6 $/yr', 'TEA'),
               Metric('Annual feed and material cost', get_material_cost, '10^6 $/yr', 'TEA'),
               Metric('Fixed operating cost', get_overall_FOC, '10^6 $/yr', 'TEA'),
               Metric('NG cost', get_NG_AOC, '10^6 $/yr', 'TEA'),
               Metric('Net coproduct revenue and disposal cost (excl. H2/electricity)', get_annual_sale, '10^6 $/yr', 'TEA'),
               Metric('Net electricity balance (positive = export)', get_electricity_balance, 'kWh/yr', 'TEA'),
               Metric('Grid electricity import', get_grid_electricity_import, 'kWh/yr', 'TEA'),
               Metric('Net electricity revenue', get_electricity_revenue, '10^6 $/yr', 'TEA'),
               Metric('Gross electricity consumption', get_gross_electricity_consumption, 'MW', 'TEA'),
               Metric('Gross electricity production', get_gross_electricity_production, 'MW', 'TEA'),
               Metric('Specific electricity consumption', get_specific_electricity_consumption, 'kWh/kg H2', 'TEA'),
               Metric('BT dry feed basis', get_BT_dry_feed_tpd, 'dry US ton/day', 'TEA'),
               Metric('BT installed cost (active)', get_BT_installed_active, '10^6 $', 'TEA'),
               Metric('Tar reformer installed cost',
                      get_tar_reformer_installed, '10^6 $', 'TEA'),
               Metric('PSA separator installed cost', get_psa_separator_installed, '10^6 $', 'TEA'),
               Metric('PSA H2 compressor installed cost', get_psa_h2_compressor_installed, '10^6 $', 'TEA'),
               Metric('PSA total installed cost', get_psa_total_installed, '10^6 $', 'TEA'),
               Metric('Syngas compressor power', get_syngas_compressor_power, 'MW', 'TEA'),
               Metric('Syngas compressor suction pressure', get_syngas_compressor_suction_pressure, 'bar', 'TEA'),
               Metric('Syngas compressor discharge pressure', get_syngas_compressor_discharge_pressure, 'bar', 'TEA'),
               Metric('Syngas compressor pressure ratio', get_syngas_compressor_pressure_ratio, '', 'TEA'),
               Metric('Syngas compressor incremental installed cost (included in Rectisol)', get_syngas_compressor_installed, '10^6 $', 'TEA'),
               Metric('HXN hot utility before integration', get_hxn_hot_utility_before, 'GJ/h', 'Heat integration'),
               Metric('HXN hot utility after integration', get_hxn_hot_utility_after, 'GJ/h', 'Heat integration'),
               Metric('HXN heat recovered', get_hxn_heat_recovery, 'GJ/h', 'Heat integration'),
               Metric('Absorber CO2 recovery specification',
                      lambda: 100.0 * float(u.A401.CO2_recovery)
                      if ccs_enabled else 0.0,
                      '%', 'CCS'),
               Metric('Plant-wide carbon removal fraction',
                      get_total_CCS_ratio, '%', 'CCS'),
               Metric('CO2-stream capture fraction',
                      lambda: 100.0 * get_co2_stream_capture_fraction(),
                      '%', 'CCS'),
               Metric('CO2 delivered to storage', get_captured_co2_rate,
                      'tonne/h', 'CCS performance'),
               Metric('Shifted-syngas CO2 captured',
                      get_shifted_syngas_co2_rate, 'tonne/h', 'CCS performance'),
               Metric('Gasifier-flue CO2 captured',
                      get_gasifier_flue_co2_rate, 'tonne/h', 'CCS performance'),
               Metric('Rectisol CO2 captured',
                      get_rectisol_co2_rate, 'tonne/h', 'CCS performance'),
               Metric('CHP-flue CO2 captured',
                      get_chp_co2_rate, 'tonne/h', 'CCS performance'),
               Metric('Stored CO2 product purity',
                      get_co2_product_purity, 'wt%', 'CCS performance'),
               Metric('CO2 delivery pressure',
                      lambda: float(s.ccs_CO2.P) / 1e5
                      if get_stored_co2_mass_rate() > 0.0 else 0.0,
                      'bar', 'CCS performance'),
               Metric('Specific CCS heating demand', get_ccs_specific_heating, 'GJ/tonne CO2', 'CCS performance'),
               Metric('Specific CCS cooling demand', get_ccs_specific_cooling, 'GJ/tonne CO2', 'CCS performance'),
               Metric('Specific CCS electricity demand', get_ccs_specific_electricity, 'kWh/tonne CO2', 'CCS performance'),
               ]

    metrics.extend([
        Metric('FOAK basis indicator', lambda: float(tea_basis == 'foak'),
               '1 = FOAK', 'TEA assumptions'),
        Metric('Target IRR', lambda: 100.0 * tea.IRR,
               '%', 'TEA assumptions'),
        Metric('Project life', lambda: tea.duration[1] - tea.duration[0],
               'yr', 'TEA assumptions'),
        Metric('Construction period', lambda: len(tea.construction_schedule),
               'yr', 'TEA assumptions'),
        Metric('Startup period', lambda: tea.startup_months,
               'month', 'TEA assumptions'),
        Metric('Annual operating days', lambda: tea.operating_days,
               'd/yr', 'TEA assumptions'),
        Metric('General plant contingency', lambda: 100.0 * tea.contingency,
               '% of DPI', 'TEA assumptions'),
        Metric('Working capital', lambda: 100.0 * tea.WC_over_FCI,
               '% of FCI', 'TEA assumptions'),
        Metric('Debt fraction', lambda: 100.0 * tea.finance_fraction,
               '% of FCI', 'TEA assumptions'),
        Metric('Debt interest rate', lambda: 100.0 * tea.finance_interest,
               '%/yr', 'TEA assumptions'),
        Metric('Debt term', lambda: tea.finance_years,
               'yr', 'TEA assumptions'),
        Metric(
            'Capitalized construction interest',
            lambda: float(tea.accumulate_interest_during_construction),
            '1 = yes',
            'TEA assumptions',
        ),
    ])

    # Values intended for direct transfer to GCAM's biomass-to-H2 technology.
    # Physical coefficients are independent of currency conventions. Convert
    # the final non-energy cost from 2016 USD to the currency year used by the
    # selected GCAM configuration before writing XML.
    metrics.extend([
        Metric('H2 energy output (LHV)', get_h2_LHV_output,
               'GJ/h', 'GCAM interface'),
        Metric('regional biomass coefficient', get_gcam_biomass_coefficient,
               'GJ/GJ H2', 'GCAM interface'),
        Metric('regional natural gas coefficient',
               get_gcam_natural_gas_coefficient,
               'GJ/GJ H2', 'GCAM interface'),
        Metric('regional biomass CO2 coefficient',
               get_gcam_biomass_carbon_coefficient,
               'kg C/GJ biomass', 'GCAM interface'),
        Metric('regional natural gas CO2 coefficient',
               get_gcam_natural_gas_carbon_coefficient,
               'kg C/GJ natural gas', 'GCAM interface'),
        Metric('fuel input carbon intensity',
               get_gcam_input_carbon_intensity,
               'kg C/GJ H2', 'GCAM interface'),
        Metric('stored carbon intensity',
               get_gcam_stored_carbon_intensity,
               'kg C/GJ H2', 'GCAM interface'),
        Metric('elect_td_ind coefficient', get_gcam_electricity_coefficient,
               'GJ/GJ H2', 'GCAM interface'),
        Metric('water_td_ind_W coefficient',
               get_gcam_water_withdrawal_coefficient,
               'm3/GJ H2', 'GCAM interface'),
        Metric('water_td_ind_C coefficient',
               get_gcam_water_consumption_coefficient,
               'm3/GJ H2', 'GCAM interface'),
        Metric('standard-capture-component remove-fraction',
               get_gcam_remove_fraction, 'fraction', 'GCAM interface'),
        Metric('carbon-storage output ratio', get_gcam_storage_output_ratio,
               'Mt CO2/EJ H2', 'GCAM interface'),
        Metric('non-energy input cost excluding energy, water, and CO2 T&S',
               get_gcam_nonenergy_cost_excluding_ts,
               '2016 USD/GJ H2', 'GCAM interface'),
    ])

    metrics.extend([
        Metric('Gross H2 product output', get_gross_h2_product_rate,
               'kg/hr', 'I/O coefficients'),
        Metric('Biomass LHV input', get_biomass_LHV_input,
               'GJ/kg gross H2 product', 'I/O coefficients'),
        Metric('Natural gas LHV input', get_natural_gas_LHV_input,
               'GJ/kg gross H2 product', 'I/O coefficients'),
        Metric('Fresh water input', get_fresh_water_input,
               'US gal/kg gross H2 product', 'I/O coefficients'),
    ])

    metrics.extend([
        Metric('Capital', get_msp_breakdown_capital, '$/kg', 'MSP breakdown'),
        Metric('Fixed O&M', get_msp_breakdown_foc, '$/kg', 'MSP breakdown'),
        Metric('Feedstock', get_msp_breakdown_feedstock, '$/kg', 'MSP breakdown'),
        Metric('Natural gas', get_msp_breakdown_natural_gas, '$/kg', 'MSP breakdown'),
        Metric('Water', get_msp_breakdown_water, '$/kg', 'MSP breakdown'),
        Metric('Non-energy materials', get_msp_breakdown_nonenergy_material, '$/kg', 'MSP breakdown'),
        Metric('Net electricity', get_msp_breakdown_electricity,
               '$/kg', 'MSP breakdown'),
        Metric('Byproduct credits', get_msp_breakdown_byproduct, '$/kg', 'MSP breakdown'),
        Metric('Other variable', get_msp_breakdown_other_variable, '$/kg', 'MSP breakdown'),
        Metric('Other product/disposal', get_msp_breakdown_other_product, '$/kg', 'MSP breakdown'),
        Metric('Tax and loss-carryforward interaction', get_msp_breakdown_tax_interaction, '$/kg', 'MSP breakdown'),
        Metric('Total', get_msp_breakdown_total, '$/kg', 'MSP breakdown'),
        Metric('Total minus MSP', get_msp_breakdown_total_minus_msp, '$/kg', 'MSP breakdown'),
    ])

    for i in process_groups: i.autofill_metrics(shorthand=False, 
                                                electricity_production=False, 
                                                electricity_consumption=True,
                                                material_cost=True)
    metrics_labels_dict = {
        'Installed cost':(0, '10^6 $'), 
        'Material cost':(4,'USD/h'), 
        'Cooling duty':(1,'GJ/h'), 
        'Heating duty':(2,'GJ/h'), 
        'Electricity usage':(3, 'MW'),}

    for m, u_i in metrics_labels_dict.items():
        for ug in process_groups:
            metrics.append(Metric(ug.name, ug.metrics[u_i[0]], u_i[1], m))
            
    # 1. Carbon use
    by_products = []
    all_products = [product_stream] + by_products
    check_C_balance = lambda: lca.system_carbon_balance

    get_C_in = lambda: sum([i.get_atomic_flow('C') for i in system.feeds])
    get_C_feedstock = lambda: s.feedstock.get_atomic_flow('C')
    get_C_NG = lambda: s.natural_gas.get_atomic_flow('C')

    get_C_emissions = lambda: sum(
        i.get_atomic_flow('C') for i in system.products
        if i not in all_products and i is not s.ccs_CO2
    )

    get_C_captured = lambda: system.flowsheet.ccs_CO2.get_atomic_flow('C')
    get_C_emissions_boiler = lambda: u.S901.design_results.get('CHP vent carbon', 0.0)
    get_C_emissions_WWT = lambda: system.flowsheet.wastewater_offsite.get_atomic_flow('C')


    metrics.extend((Metric('Carbon balance', check_C_balance, '', 'Carbon'),))
    carbon_units = 'kmol C/h'
    metrics.extend((Metric('Total C in', get_C_in, carbon_units, 'Carbon'),))
    metrics.extend((Metric('Feedstock C', get_C_feedstock, carbon_units, 'Carbon'),))
    metrics.extend((Metric('NG C', get_C_NG, carbon_units, 'Carbon'),))
    metrics.extend((Metric('Non-H2 outlet C', get_C_emissions, carbon_units, 'Carbon'),))
    metrics.extend((Metric('Captured C', get_C_captured, carbon_units, 'Carbon'),))
    metrics.extend((Metric(
        'Overall plant carbon capture fraction',
        lambda: get_C_captured() / max(get_C_in(), 1e-12),
        'fraction', 'Carbon',
    ),))
    metrics.extend((Metric(
        'Residual plant carbon fraction',
        lambda: get_C_emissions() / max(get_C_in(), 1e-12),
        'fraction', 'Carbon',
    ),))
    metrics.extend((Metric('Vent carbon attributed to boiler', get_C_emissions_boiler, carbon_units, 'Carbon'),))
    metrics.extend((Metric('Offsite wastewater C', get_C_emissions_WWT, carbon_units, 'Carbon'),))

    # 2. LCA
    get_GWP = lambda: lca.GWP
    get_material_GWP = lambda: lca.material_GWP
    get_other_materials_GWP = lambda: get_material_GWP() - lca.material_GWP_breakdown['CH4']


    metrics.append(Metric('Total GWP100a', get_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Electricity', lambda: lca.net_electricity_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Direct emissions', lambda: lca.direct_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Input biogenic carbon equivalent', lambda: lca.biogenic_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - EoL emissions', lambda: lca.EOL_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Direct & EOL non-biogenic emissions', lambda: lca.direct_non_biogenic_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Feedstock (FGHTP)', lambda: lca.FGHTP_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Materials (except feedstock)', get_material_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Materials other', get_other_materials_GWP, 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Materials breakdown - CH4', lambda: lca.material_GWP_breakdown['CH4'], 'kg-CO2-eq/kg', 'LCA'))
    metrics.append(Metric('GWP100a - Carbon capture credit', lambda: lca.GWP_carbon_capture_credit, 'kg-CO2-eq/kg', 'LCA'))

    # Regulatory-method comparison. This is a foreground replication of the
    # December 2025 45VH2-GREET biomass-gasification method; the official DOE
    # workbook remains the controlling tool for a section 45V filing.
    greet_category = 'LCA - 45VH2-GREET'
    metrics.extend((
        Metric(
            'Well-to-gate carbon intensity',
            lambda: lca_45vh2.GWP,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Corn stover upstream',
            lambda: lca_45vh2.feedstock_upstream_GWP,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Natural gas upstream',
            lambda: lca_45vh2.natural_gas_upstream_GWP,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Grid electricity',
            lambda: lca_45vh2.electricity_GWP,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Direct facility emissions',
            lambda: lca_45vh2.direct_facility_GWP,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Secure CO2 sequestration credit',
            lambda: -lca_45vh2.carbon_capture_credit,
            'kg-CO2-eq/kg H2', greet_category,
        ),
        Metric(
            'Net purchased electricity at 300 psia',
            lambda: lca_45vh2.net_grid_electricity,
            'kWh/kg H2', greet_category,
        ),
        Metric(
            '300-psia pressure adjustment',
            lambda: lca_45vh2.pressure_adjustment_electricity,
            'kWh/kg H2', greet_category,
        ),
        Metric(
            'Electricity carbon intensity',
            lambda: lca_45vh2.electricity_CI,
            'kg-CO2-eq/kWh', greet_category,
        ),
        Metric(
            'Product H2 purity',
            lambda: 100.0 * lca_45vh2.hydrogen_purity,
            'mol%', greet_category,
        ),
    ))

    # Prospective consequential method. A negative net impact (or positive
    # mitigation) means that the GCAM Bio-H2 deployment scenario reduces GHGs
    # relative to its paired counterfactual. NaN is returned until a paired,
    # prospectively GREET-characterized GCAM results table is supplied.
    consequential_category = 'LCA - Consequential Bio-H2 deployment'
    metrics.extend((
        Metric(
            'BioSTEAM technology year',
            lambda: technology_year,
            'year', consequential_category,
        ),
        Metric(
            'GCAM reporting year',
            lambda: gcam_year,
            'year', consequential_category,
        ),
        Metric(
            'BioSTEAM foreground carbon intensity',
            lambda: lca_consequential.foreground_GWP,
            'kg-CO2-eq/kg H2', consequential_category,
        ),
        Metric(
            'GCAM biomass-H2 deployment',
            lambda: lca_consequential.bio_h2_deployment,
            'EJ LHV/yr', consequential_category,
        ),
        Metric(
            'Counterfactual lifecycle emissions',
            lambda: lca_consequential.counterfactual_GWP,
            'Mt CO2-eq/yr', consequential_category,
        ),
        Metric(
            'Deployment lifecycle emissions',
            lambda: lca_consequential.deployment_GWP,
            'Mt CO2-eq/yr', consequential_category,
        ),
        Metric(
            'Net consequential impact',
            lambda: lca_consequential.net_GWP,
            'Mt CO2-eq/yr', consequential_category,
        ),
        Metric(
            'Net consequential impact intensity',
            lambda: lca_consequential.net_GWP_intensity,
            'kg-CO2-eq/kg H2', consequential_category,
        ),
        Metric(
            'GHG mitigation',
            lambda: lca_consequential.mitigation,
            'Mt CO2-eq/yr', consequential_category,
        ),
        Metric(
            'GHG mitigation intensity',
            lambda: lca_consequential.mitigation_intensity,
            'kg-CO2-eq/kg H2', consequential_category,
        ),
        Metric(
            'Cumulative GHG mitigation over paired years',
            lambda: lca_consequential.cumulative_mitigation,
            'Mt CO2-eq', consequential_category,
        ),
    ))


    # =============================================================================
    # Model setup
    # =============================================================================
    # Generate the required namespace
    namespace_dict = {}
    exclude_from_globals = [
        'search',
        'register',
        'register_safely',
        'discard',
        'clear',
        'mark_safe_to_replace',
        'unmark_safe_to_replace']

    namespace_dict.update({k:s.__getitem__(k) for k in s.__dir__() if not k in exclude_from_globals})
    namespace_dict.update({k:u.__getitem__(k) for k in u.__dir__() if not k in exclude_from_globals})
    namespace_dict['feedstock'] = s.feedstock

    namespace_dict['tea'] = tea
    namespace_dict['lca'] = lca
    namespace_dict['lca_45vh2'] = lca_45vh2
    namespace_dict['lca_consequential'] = lca_consequential

    def set_gasifier_sb_ratio(x):
        u.H101.specifications[0].args = (float(x),)

    def set_feedstock_parameter(index, x):
        specification = u.U101.specifications[0]
        args = list(specification.args)
        args[int(index)] = float(x)
        specification.args = tuple(args)
        if int(index) == 0:
            dry_feed_tpd = float(x) * 24.0 / 907.185
            tea.labor_cost = (
                _LABOR_COST_REFERENCE_USD_YR
                * dry_feed_tpd / _DRY_FEED_REFERENCE_TPD
            )

    def set_shift_steam_ratio(x):
        u.M401.specifications[0].args = (float(x),)

    def set_tar_steam_excess_ratio(x):
        u.H301.specifications[0].args = (float(x),)

    def set_shift_catalyst_ratio(index, x):
        specification = u.C501.specifications[0]
        args = list(specification.args)
        args[int(index)] = float(x)
        specification.args = tuple(args)

    def set_gasifier_temperature(x):
        u.R202.T = float(x) + 273.15

    def set_co2_capture_recovery(x):
        # A401 is the single recovery specification. S901 reads this value
        # directly for BT flue capture whenever CCS is enabled.
        u.A401.CO2_recovery = float(x)

    namespace_dict.update({
        'set_feedstock_parameter': set_feedstock_parameter,
        'set_gasifier_sb_ratio': set_gasifier_sb_ratio,
        'set_gasifier_temperature': set_gasifier_temperature,
        'set_shift_steam_ratio': set_shift_steam_ratio,
        'set_tar_steam_excess_ratio': set_tar_steam_excess_ratio,
        'set_shift_catalyst_ratio': set_shift_catalyst_ratio,
        'set_co2_capture_recovery': set_co2_capture_recovery,
    })

    PowerUtility = bst.PowerUtility
    namespace_dict['PowerUtility'] = PowerUtility

    namespace = system.flowsheet.to_dict() | namespace_dict
    
    model = bst.Model(system=system, indicators=metrics)
    
    distributions = pd.read_excel(full_parameter_distributions_filepath)
    model.load_parameter_distributions(
        _biorefinery_gate_parameter_rows(distributions), namespace)

    # Retain the user's feedstock parameters. Only align process operating
    # conditions that are explicitly represented by the DFBR design.
    for parameter in model.parameters:
        baseline = _WU_REFERENCE_PARAMETER_BASELINES.get(parameter.name.lower())
        if baseline is not None:
            parameter.baseline = baseline

    patched_ccs = _patch_ccs_only_parameters(model, ccs_enabled)
    if patched_ccs:
        warnings.warn(
            'Removed fixed or inactive-scenario parameter inputs:\n  - '
            + '\n  - '.join(patched_ccs),
            RuntimeWarning,
        )

    if technology_case == 'improved':
        _apply_improved_process_state(model, ccs_enabled)

    # Apply this after the engineering technology case so a FOAK plant always
    # retains the explicitly documented FOAK availability basis.
    if tea_basis == 'foak':
        _apply_foak_uncertainty_state(model)

    if technology_baseline_overrides:
        parameters_by_name = {p.name: p for p in model.parameters if p.active}
        unknown = sorted(
            set(technology_baseline_overrides) - set(parameters_by_name)
        )
        if unknown:
            available = ', '.join(sorted(parameters_by_name))
            raise ValueError(
                'Unknown technology baseline override(s): '
                + ', '.join(unknown)
                + '. Available active parameters: '
                + available
            )
        for name, value in technology_baseline_overrides.items():
            parameters_by_name[name].baseline = float(value)

    # Fail clearly on stale/invalid spreadsheet expressions. Silent no-op
    # parameters invalidate uncertainty results while appearing successful.
    bad_params = []
    for p in model.parameters:
        if not p.active:
            continue
        try:
            p.setter(p.baseline)
        except Exception as err:
            bad_params.append((p.name, str(err)))
    if bad_params:
        lines = "\n".join([f"  - {name}: {msg}" for name, msg in bad_params])
        raise RuntimeError(
            "Invalid parameter setter(s) in parameter-distributions_full.xlsx:\n"
            + lines
        )
    
    # =============================================================================
    # Bugfix barrage
    # =============================================================================
    def reset_and_reload():
        print('Resetting cache and emptying recycles ...')
        system.reset_cache()
        system.empty_recycles()
    def reset_and_switch_solver(solver_ID):
        system.reset_cache()
        system.empty_recycles()
        system.converge_method = solver_ID
        print(f"Trying {solver_ID} ...")
    def run_bugfix_barrage():
        try:
            reset_and_reload()
            system.simulate()
        except Exception as e:
            print(str(e))
            try:
                reset_and_switch_solver('fixedpoint')
                system.simulate()
            except Exception as e:
                print(str(e))
                try:
                    reset_and_switch_solver('aitken')
                    system.simulate()
                except Exception as e:
                    print(str(e))
                    # print(_yellow_text+"Bugfix barrage failed.\n"+_reset_text)
                    print("Bugfix barrage failed.\n")
                    # breakpoint()
                    raise e

    def model_specification():
        try:
            system.simulate()
        except Exception as e:
            str_e = str(e).lower()
            print('Error in model spec: %s'%str_e)
            run_bugfix_barrage()
            
    model.specification = model_specification
    _MODEL_TECHNOLOGY_CASES[id(model)] = technology_case
    _MODEL_TEA_BASES[id(model)] = tea_basis
    if isinstance(gcam_results, pd.DataFrame):
        gcam_identity = hashlib.sha256(
            pd.util.hash_pandas_object(gcam_results).to_numpy().tobytes()
        ).hexdigest()
    elif gcam_results is not None:
        gcam_identity = hashlib.sha256(Path(gcam_results).read_bytes()).hexdigest()
    else:
        gcam_identity = None
    _MODEL_RUN_CONFIGS[id(model)] = dict(
        scenario=scenario, oxidant=combustor_oxidant, year=technology_year,
        overrides=technology_baseline_overrides,
        greet=(greet_electricity_region, greet_electricity_CI),
        gcam=(gcam_identity, gcam_year, gcam_counterfactual_scenario,
              gcam_deployment_scenario, gcam_totals_include_foreground),
        workbook=hashlib.sha256(
            Path(full_parameter_distributions_filepath).read_bytes()
        ).hexdigest(),
    )
    # global PARAMETER_NAMESPACE
    # PARAMETER_NAMESPACE = namespace
    return model

#%% Run model
from datetime import datetime

model = create_model()


def _run_case_label(model):
    units = tuple(model.system.units)
    ccs_label = 'ccs' if any(i.ID == 'A401' for i in units) else 'noccs'
    BT = next((i for i in units if i.ID == 'BT'), None)
    if BT is None:
        raise ValueError("Cannot name results because the model has no 'BT' unit.")
    bt_label = str(bool(BT.satisfy_system_electricity_demand)).lower()
    config = _MODEL_RUN_CONFIGS.get(id(model), {})
    scenario = config.get('scenario', 2 if ccs_label == 'ccs' else 1)
    oxidant = config.get('oxidant', 'o2')
    year = config.get('year', 2025)
    technology = _MODEL_TECHNOLOGY_CASES.get(id(model), 'current')
    case_label = '_imp' if technology == 'improved' else ''
    tea_label = _MODEL_TEA_BASES.get(id(model), 'foak')
    override_label = ''
    if config.get('overrides'):
        encoded = json.dumps(config['overrides'], sort_keys=True, default=str)
        override_label = '_' + hashlib.sha256(encoded.encode()).hexdigest()[:10]
    return (
        f's{scenario}_{ccs_label}{case_label}_{tea_label}_{oxidant}_'
        f'{year}_bt-{bt_label}{override_label}'
    )


def _results_filename(model, N, timestamp):
    return f'bioh2_{_run_case_label(model)}_{timestamp:%Y%m%d-%H%M%S-%f}_n{int(N)}.xlsx'


def _checkpoint_filename(model, N, samples):
    """Resume only the same model revision, case, parameters and samples."""
    samples = np.ascontiguousarray(samples)
    metadata = (
        _MODEL_REVISION, _MODEL_RUN_CONFIGS.get(id(model), {}),
        [(p.name, p.baseline) for p in model.parameters],
        samples.shape, samples.dtype.str,
    )
    fingerprint = hashlib.sha256(json.dumps(
        metadata, sort_keys=True, default=str,
    ).encode())
    fingerprint.update(samples.tobytes())
    return os.path.join(
        H2_results_filepath,
        f'.bioh2_{_run_case_label(model)}_n{int(N)}_'
        f'{fingerprint.hexdigest()[:20]}.checkpoint.pkl',
    )


def _default_run_gcam_output(model, ccs):
    """Keep legacy Scenario 1/2 names for the standard GCAM inputs only."""
    path = default_gcam_addon_path(ccs=ccs)
    canonical = 's2_ccs_foak_o2_2025_bt-true' if ccs else 's1_noccs_foak_o2_2025_bt-true'
    label = _run_case_label(model)
    return path if label == canonical else path.with_name(
        f'{path.stem}_{label}{path.suffix}'
    )


def _find_result_label(labels, element, name):
    """Return a two-level result label, ignoring units and letter case."""
    element = element.casefold()
    name = name.casefold()
    for label in labels:
        if not isinstance(label, tuple) or len(label) < 2:
            continue
        label_element = str(label[0]).strip().casefold()
        label_name = str(label[1]).strip().casefold()
        if label_element == element and label_name.startswith(name):
            return label
    return None


def _distribution_endpoint(distribution, endpoint):
    value = getattr(distribution, endpoint, None)
    if value is None:
        return np.nan
    values = np.asarray(value, dtype=float).reshape(-1)
    return float(values[0]) if values.size else np.nan



def run_model(
        N=1000, notify_runs=10, model=model, export_gcam=True,
        gcam_output=None, gcam_quantile=0.50, gcam_ccs=None):
    """Evaluate uncertainty, save results, and optionally transfer P50 to GCAM.

    The transfer writes a GCAM XML add-on but never launches GCAM. Set
    ``gcam_ccs`` only to override automatic detection of an A401 CCS train.
    """
    dateTimeObj = datetime.now()

    np.random.seed(1234)

    print('\n\nLoading samples ...')
    samples = model.sample(N=N, rule='L')
    model.load_samples(samples)
    print('\nLoaded samples.')

    model.exception_hook = 'warn'

    print('\n\nSimulating baseline ...')
    baseline_initial = model.metrics_at_baseline()
    baseline = pd.DataFrame(
        data=np.array([[i for i in baseline_initial.values]]),
        columns=baseline_initial.keys(),
    )

    print('\n\nSimulating uncertainty ...')
    checkpoint = _checkpoint_filename(model, N, samples)
    if os.path.isfile(checkpoint):
        print(f'Resuming from checkpoint: {checkpoint}')
    else:
        print(f'Checkpointing every {max(1, int(notify_runs))} samples: {checkpoint}')
    model.evaluate(
        notify=notify_runs,
        file=checkpoint,
        autosave=max(1, int(notify_runs)),
        autoload=True,
    )

    percentiles = [0.05, 0.25, 0.50, 0.75, 0.95]
    percentiles_df = model.table.quantile(q=percentiles)

    df_rho, df_p = model.spearman_r(filter='omit nan')
    target_indicators = ['Minimum selling price', 'Total gwp100a']
    sig_params = biorefinery.get_significant_params(
        rho_df=df_rho,
        p_df=df_p,
        indicator_filter=target_indicators,
    )
    gcam_sensitivity = biorefinery.get_significant_params(
        rho_df=df_rho,
        p_df=df_p,
        indicator_filter=GCAM_SENSITIVITY_METRICS,
    ).rename(columns={
        'indicator': 'input_parameter',
        'parameter': 'GCAM_metric',
    })
    

    file_to_save = os.path.join(
        H2_results_filepath,
        _results_filename(model, N, dateTimeObj),
    )
    with pd.ExcelWriter(file_to_save) as writer:
        baseline.to_excel(writer, sheet_name='Baseline')
        percentiles_df.to_excel(writer, sheet_name='Percentile results')
        sig_params.to_excel(writer, sheet_name='Significant parameters')
        gcam_sensitivity.to_excel(writer, sheet_name='GCAM sensitivity')
        df_rho.to_excel(writer, sheet_name='df_rho')
        df_p.to_excel(writer, sheet_name='df_p')
        model.table.to_excel(writer, sheet_name='Raw data')

    gcam_xml = None
    if export_gcam:
        if gcam_ccs is None:
            gcam_ccs = any(unit.ID == 'A401' for unit in model.system.units)
        gcam_xml = export_static_gcam_xml(
            model,
            output_path=gcam_output if gcam_output is not None
            else _default_run_gcam_output(model, bool(gcam_ccs)),
            ccs=bool(gcam_ccs),
            quantile=gcam_quantile,
        )
        print(f'\nWrote GCAM P{100 * gcam_quantile:g} XML: {gcam_xml}')

    if os.path.isfile(checkpoint):
        os.remove(checkpoint)

    return {'results': file_to_save, 'gcam_xml': gcam_xml}


def _improvement_fraction(year, full_improvement_year=2045):
    """Return linear progress from the current 2025 design to the target."""
    year = _validate_model_year(year, 'year')
    full_improvement_year = _validate_model_year(
        full_improvement_year, 'full_improvement_year')
    if full_improvement_year <= _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR:
        raise ValueError('full_improvement_year must be later than 2025.')
    return min(
        1.0,
        max(
            0.0,
            (year - _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR)
            / (full_improvement_year - _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR),
        ),
    )


def _interpolated_improved_overrides(
        current_model, year, full_improvement_year=2045):
    """Return year-specific central process targets for one BioSTEAM model."""
    fraction = _improvement_fraction(year, full_improvement_year)
    parameters = {
        p.name.casefold(): p for p in current_model.parameters if p.active
    }
    overrides = {}
    for name, configuration in IMPROVED_PROCESS_STATE.items():
        parameter = parameters.get(name.casefold())
        if parameter is None:
            continue
        current = float(parameter.baseline)
        target = float(configuration['baseline'])
        overrides[parameter.name] = current + fraction * (target - current)
    return overrides


def _gcam_values_at_baseline(model, *, ccs):
    """Evaluate one deterministic BioSTEAM vintage in GCAM-native units."""
    baseline = model.metrics_at_baseline()
    table = pd.DataFrame(
        [baseline.to_numpy()],
        columns=baseline.index,
    )
    return extract_gcam_quantile(table, quantile=0.50, ccs=ccs)


def export_yearly_improved_gcam_addon(
        *, ccs, full_improvement_year=2045, output_path=None):
    """Simulate and export a gradual process trajectory at every GCAM period.

    GCAM uses five-year model periods rather than calendar-year vintages. The
    central process targets progress linearly from the current 2025 design to
    the full improved state, then remain constant. BioSTEAM evaluates every
    milestone through the full-improvement year; later GCAM periods reuse the
    fully improved result.
    """
    ccs = bool(ccs)
    full_improvement_year = _validate_model_year(
        full_improvement_year, 'full_improvement_year')
    if full_improvement_year <= _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR:
        raise ValueError('full_improvement_year must be later than 2025.')

    scenario = 2 if ccs else 1
    current_model = create_model(scenario=scenario)
    trajectory = {}
    full_values = None
    for year in sorted(_GCAM_MODEL_YEARS):
        if year > full_improvement_year:
            trajectory[year] = dict(full_values)
            continue
        if year == _BIOSTEAM_REFERENCE_TECHNOLOGY_YEAR:
            vintage_model = current_model
        else:
            overrides = _interpolated_improved_overrides(
                current_model,
                year,
                full_improvement_year=full_improvement_year,
            )
            vintage_model = create_model(
                scenario=scenario,
                technology_year=year,
                technology_case='current',
                technology_baseline_overrides=overrides,
            )
        values = _gcam_values_at_baseline(vintage_model, ccs=ccs)
        trajectory[year] = values
        if year == full_improvement_year:
            full_values = dict(values)

    if output_path is None:
        output_path = default_gcam_addon_path(ccs=ccs, improving=True)
    return write_gcam_addon_xml(
        trajectory,
        output_path,
        ccs=ccs,
        source=(
            'deterministic BioSTEAM process trajectory; current in 2025; '
            f'linear target progress; full improvement in '
            f'{full_improvement_year}'
        ),
    )


def run_improved_case(
        *, ccs, N=10, notify_runs=10, technology_year=2045,
        export_gcam=True, gcam_output=None, gcam_quantile=0.50):
    """Run one improved uncertainty case and its central GCAM trajectory.

    ``technology_year`` is the year when the full improved process state is
    reached. The exported add-on progresses through BioSTEAM-evaluated GCAM
    vintages from the current 2025 design to that endpoint.
    """
    ccs = bool(ccs)
    technology_year = _validate_model_year(
        technology_year, 'technology_year')
    improved_model = create_model(
        scenario=2 if ccs else 1,
        technology_case='improved',
        technology_year=technology_year,
    )
    result = run_model(
        N=N,
        notify_runs=notify_runs,
        model=improved_model,
        export_gcam=False,
        gcam_quantile=gcam_quantile,
    )
    if export_gcam:
        if gcam_output is None:
            gcam_output = default_gcam_addon_path(
                ccs=ccs, improving=True)
        result['gcam_xml'] = export_yearly_improved_gcam_addon(
            ccs=ccs,
            full_improvement_year=technology_year,
            output_path=gcam_output,
        )
        print(
            '\nWrote BioSTEAM-evaluated improving GCAM XML: '
            f"{result['gcam_xml']}"
        )
    return result


def run_improved_noccs(**kwargs):
    """Run the improved biomass-to-H2 uncertainty case without CCS."""
    return run_improved_case(ccs=False, **kwargs)


def run_improved_ccs(**kwargs):
    """Run the improved biomass-to-H2 uncertainty case with CCS."""
    return run_improved_case(ccs=True, **kwargs)


if __name__ == '__main__':
    run_model()


    
    
   
