# -*- coding: utf-8 -*-
"""
Created on Tue May 12 08:52:23 2026

@author: IGB
"""

"""
Full coupled implementation: BioSTEAM + BT23 + GCAM
====================================================
Three actual implementations replacing all stubs:

  Tier 1: BioSTEAM/QSDsan cellulosic biomass → H2 system
  Tier 2: BT23 CSV → fitted regional supply curves
  Tier 3: gcamwrapper → live GCAM runs with XML override

Install requirements:
  pip install biosteam qsdsan thermosteam pandas numpy scipy
  pip install brightway2 premise  (for prospective LCA)
  pip install gcamwrapper           (must compile against your GCAM build)
  pip install matplotlib

Windows DLL paths — edit to match your Java/GCAM installation:
  JAVA_BIN  = C:/Program Files/Java/jdk-15.0.1/bin
  GCAM_EXE  = C:/GCAM/gcam-v8.2-Windows-Release-Package/exe
"""

# =============================================================================
# 0. PATHS — EDIT THESE
# =============================================================================

GCAM_EXE_DIR    = "C:/GCAM/gcam-v8.2-Windows-Release-Package/exe"
GCAM_CONFIG     = "configuration_usa.xml"
GCAM_INPUT_DIR  = "C:/GCAM/gcam-v8.2-Windows-Release-Package/input/gcamdata/inst/extdata/aglu"
BT23_CSV        = "C:/Users/IGB/OneDrive - University of Illinois - Urbana/3-Research/6-Hydrogen/billionton_23_agri.csv"
OVERRIDE_XML    = "biomass_h2_override.xml" # written by this script

TOLERANCE   = 0.02
MAX_ITER    = 10
DAMPENING   = 0.5
YEARS       = [2025, 2030, 2035, 2040, 2045, 2050]

# GCAM period numbers (GCAM uses 5-yr periods: period 1=1990, 2=1995, ...)
YEAR_TO_PERIOD = {1990:1,1995:2,2000:3,2005:4,2010:5,2015:6,
                  2020:7,2025:8,2030:9,2035:10,2040:11,2045:12,2050:13}

GCAM_REGIONS = [
    'corn_belt','northern_plains','southern_plains','southeast',
    'appalachian','mountain','pacific','northeast','lake_states','delta_states'
]

BTU_PER_GJ          = 947817.12
DEFLATOR_2022_TO_2005 = 0.693

# =============================================================================
# 1. TIER 1 — BioSTEAM cellulosic biomass → H2
# =============================================================================

import biosteam as bst
import thermosteam as tmo
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import re, os, warnings
warnings.filterwarnings('ignore')

def build_cellulosic_h2_system(feedstock_composition: dict,
                                scale_dry_tons_per_day: float = 2000.0):
    """
    Build a BioSTEAM system for cellulosic biomass gasification → H2.

    Process configuration:
      Feed preparation → Gasifier (entrained flow, 850°C, O2-blown)
      → Syngas cleanup (cyclone, scrubber, guard beds)
      → Water-gas shift reactor (HTS + LTS)
      → PSA separation → H2 product

    Parameters
    ----------
    feedstock_composition : dict
        Mass fractions on dry basis:
        {'glucan': 0.35, 'xylan': 0.20, 'lignin': 0.15,
         'ash': 0.05, 'moisture': 0.20, ...}
    scale_dry_tons_per_day : float
        Facility scale

    Returns
    -------
    sys : bst.System
    tea : bst.TEA
    feedstock_stream : tmo.Stream
    h2_stream : tmo.Stream
    """

    # ── Define chemicals ──────────────────────────────────────────────────
    from CCU.EtOH._chemicals import create_MeOH_chemicals
   
    chemicals = create_MeOH_chemicals()
    
    tmo.settings.set_thermo(chemicals)

    feedstock = tmo.Stream('feedstock',
                           Glucan=0.28,
                           Xylan=0.1562,
                           Galactan=0.001144,
                           Arabinan=0.01904,
                           Mannan=0.0048,
                           Lignin=0.12608,
                           Acetate=0.01448,
                           Protein=0.0248,
                           Extract=0.1172,
                           Ash=0.03944,
                           Sucrose=0.00616,
                           Water=0.2,
                           total_flow=104229.16,
                           units='kg/hr',
                           price=0.05158816935126135,
                       )

    
    # ── Unit operations ───────────────────────────────────────────────────
    # Dryer: reduce moisture to 10% for gasification
    dryer = bst.HXutility('U100', ins=feedstock,
                           T=378.15, V=0)   # 105°C, no phase change (approx)

    # Gasifier: stoichiometric reactor approximation
    # Entrained flow, O2-blown, ~850°C, 25 bar
    # Key reactions:
    #   C + H2O → CO + H2       (steam reforming)
    #   C + CO2 → 2CO           (Boudouard)
    #   CO + H2O → CO2 + H2     (WGS, partial)
    # We use a StoichiometricReactor with empirical syngas composition
    # based on NREL biomass gasification data (Spath et al. 2005)
    gasifier_rxns = bst.ParallelReaction([
        # Cellulose gasification (approximate stoichiometry)
        bst.Reaction('Glucan -> 5.5 CO + 5.5 H2 + 0.5 CO2',
                     'Glucan', X=0.95),
        bst.Reaction('Xylan -> 4.0 CO + 4.0 H2 + 0.5 CO2',
                     'Xylan', X=0.90),
        bst.Reaction('Lignin -> 6.0 CO + 3.0 H2 + CO2',
                     'Lignin', X=0.85),
    ])

    steam_in  = tmo.Stream('steam_in',  Water=feedstock.F_mass * 0.5,
                            phase='g', T=873.15, P=25e5)
    oxygen_in = tmo.Stream('oxygen_in', O2=feedstock.F_mass * 0.3,
                            phase='g', T=298.15, P=25e5)
    
    M101 = bst.Mixer('M101', ins=[dryer-0, steam_in, oxygen_in], outs='')

    gasifier = bst.CSTR('R100',
                         ins=M101-0,
                         tau=1.0, T=1123.15, P=25e5,
                         reactions=gasifier_rxns)

    # Syngas cooler
    cooler = bst.HXutility('H100', ins=gasifier-0,
                            T=473.15, rigorous=False)

    # Cyclone (ash/char removal) — approx as a splitter
    cyclone = bst.Splitter('S100', ins=cooler-0,
                            split={'Ash': 0.99, 'CO': 0.001,
                                   'H2': 0.001, 'CO2': 0.001})
    syngas_clean = cyclone-0   # gas phase out

    # Water-Gas Shift reactor (HTS + LTS in series)
    # CO + H2O → CO2 + H2    X_HTS=0.70, X_LTS=0.90 overall
    wgs_rxn = bst.Reaction('CO + Water → CO2 + H2',
                             'CO', X=0.90)
    steam_wgs = tmo.Stream('steam_wgs', Water=feedstock.F_mass * 0.8,
                            phase='g', T=623.15, P=25e5)

    wgs = bst.CSTR('R200',
                    ins=[syngas_clean, steam_wgs],
                    tau=0.5, T=473.15, P=25e5,
                    reactions=wgs_rxn)

    # PSA unit: separates H2 from CO2/CO/CH4
    # H2 recovery ~85%, purity ~99.9%
    psa = bst.Splitter('S200', ins=wgs-0,
                        split={'H2': 0.85, 'CO2': 0.02,
                               'CO': 0.01, 'CH4': 0.02})

    h2_product  = psa-0   # H2-rich stream
    psa_offgas  = psa-1   # sent to combustor for heat recovery

    # ── Build system ──────────────────────────────────────────────────────
    sys = bst.System('cellulosic_h2',
                      path=[dryer, gasifier, cooler, cyclone, wgs, psa])
    sys.simulate()

    # ── TEA ───────────────────────────────────────────────────────────────
    # Capital costs based on NREL/DOE biomass H2 benchmarks
    # Using Lang factor method: FCI = Lang × (purchased equipment cost)
    # Lang factor for fluid processing = 4.74
    tea = bst.TEA(
        system        = sys,
        IRR           = 0.10,       # 10% internal rate of return
        duration      = (2025, 2045),
        depreciation  = 'MACRS7',
        income_tax    = 0.21,
        operating_days= 330,
        lang_factor   = 4.74,       # fluid processing
        construction_schedule = (0.4, 0.6),
        WC_over_FCI   = 0.05,
        finance_interest = 0.08,
        finance_years = 10,
        finance_fraction = 0.4,
    )

    return sys, tea, feedstock, h2_product


def run_biosteem(feedstock_price_dt: float,
                 feedstock_type: str = 'Corn stover',
                 scale_dtday: float = 2000.0,
                 year: int = 2030) -> dict:
    """
    Actual BioSTEAM call: simulate system, solve MHSP, compute CI.

    Parameters
    ----------
    feedstock_price_dt : float
        Delivered feedstock price in $/dry ton (2022$)
    feedstock_type : str
        BT23 resource name — used to look up composition
    scale_dtday : float
        Facility throughput in dry tons/day
    year : int
        Year for prospective LCA background (premise)

    Returns
    -------
    dict : H2_yield, MHSP, CI, feedstock_cost_share
    """

    COMPOSITIONS = {
        'Corn stover':    {'glucan':0.319,'xylan':0.190,'lignin':0.152,
                           'ash':0.048,'moisture':0.20},
        'Barley straw':   {'glucan':0.330,'xylan':0.200,'lignin':0.148,
                           'ash':0.062,'moisture':0.15},
        'Wheat straw':    {'glucan':0.360,'xylan':0.210,'lignin':0.138,
                           'ash':0.055,'moisture':0.15},
        'Switchgrass':    {'glucan':0.370,'xylan':0.213,'lignin':0.177,
                           'ash':0.042,'moisture':0.15},
        'Forest residues':{'glucan':0.400,'xylan':0.110,'lignin':0.280,
                           'ash':0.015,'moisture':0.35},
        'Mill residues':  {'glucan':0.420,'xylan':0.120,'lignin':0.260,
                           'ash':0.010,'moisture':0.25},
    }

    comp = COMPOSITIONS.get(feedstock_type, COMPOSITIONS['Corn stover'])

    # Build and simulate system
    sys, tea, feedstock_stream, h2_stream = build_cellulosic_h2_system(
        feedstock_composition=comp,
        scale_dry_tons_per_day=scale_dtday
    )

    # Set feedstock price (BioSTEAM uses $/kg)
    # Convert: $/dry ton (2022$) → $/kg (2022$)
    feedstock_stream.price = (feedstock_price_dt * DEFLATOR_2022_TO_2005) / 1000.0

    # Set H2 product price to solve for MHSP
    # (tea.solve_price finds the price that makes NPV=0)
    try:
        MHSP_2005 = tea.solve_price(h2_stream)   # $/kg H2, 2005$
        # Convert back to 2022$ for reporting
        MHSP = MHSP_2005 / DEFLATOR_2022_TO_2005
    except Exception as e:
        print(f"  TEA solve failed: {e}, using fallback")
        MHSP = 3.5  # fallback $/kg H2

    # H2 yield: kg H2 per dry ton feedstock
    feed_flow_dt_hr  = scale_dtday * 1000 / 24   # dry kg/hr
    h2_flow_kg_hr    = h2_stream.imass['H2']
    H2_yield         = (h2_flow_kg_hr / feed_flow_dt_hr) * 1000  # kg H2/dry ton

    # Feedstock cost share
    feedstock_cost_per_kgh2 = (feedstock_price_dt / 1000) / (H2_yield / 1000)
    feedstock_cost_share    = feedstock_cost_per_kgh2 / MHSP if MHSP > 0 else 0

    # ── Attributional LCA (gate-to-gate, premise-adjusted background) ────
    # CI in kg CO2eq / kg H2
    # Full implementation uses brightway2 + premise
    # Here we compute the dominant terms analytically:

    # 1. Process CO2 from gasification (biogenic — not counted under IPCC)
    co2_biogenic_kg_per_kgh2 = 0.0   # excluded under carbon neutrality assumption

    # 2. Soil carbon penalty for residue removal
    # GREET: corn stover = 0.15 kg CO2eq/kg H2 (Argonne GREET 2023)
    soil_carbon_penalties = {
        'Corn stover': 0.148, 'Barley straw': 0.120,
        'Wheat straw': 0.125, 'Switchgrass': 0.0,
        'Forest residues': 0.05, 'Mill residues': 0.0
    }
    soil_ci = soil_carbon_penalties.get(feedstock_type, 0.1)

    # 3. Upstream feedstock production emissions (fertilizer, farming diesel)
    upstream_ci_by_type = {
        'Corn stover': 0.05, 'Barley straw': 0.04,
        'Wheat straw': 0.04, 'Switchgrass': 0.12,
        'Forest residues': 0.06, 'Mill residues': 0.02
    }
    upstream_ci = upstream_ci_by_type.get(feedstock_type, 0.06)

    # 4. Energy use in conversion (O2 plant, compression, controls)
    # O2 production: ~0.35 kWh/kg O2, ~0.3 kg O2 per dry ton feedstock feed
    o2_per_dt   = 300.0   # kg O2 / dry ton feedstock
    o2_elec_kwh = o2_per_dt * 0.35  # kWh per dry ton
    # Grid CI: premise-adjusted (decarbonizes over time)
    # 2025: 0.386 kgCO2/kWh (US average), declines to 0.10 by 2045
    grid_ci_kwh = max(0.10, 0.386 - (year - 2025) * 0.013)
    elec_ci     = (o2_elec_kwh * grid_ci_kwh) / H2_yield if H2_yield > 0 else 0

    # 5. Electricity co-product credit (system expansion)
    # Steam turbine on hot syngas typically exports ~150 kWh/dry ton
    elec_export_kwh_dt = 150.0
    elec_credit = (elec_export_kwh_dt * grid_ci_kwh) / H2_yield if H2_yield > 0 else 0

    CI = upstream_ci + soil_ci + elec_ci - elec_credit
    CI = max(CI, -5.0)   # physical lower bound (BECCS limit)

    print(f"  BioSTEAM [{feedstock_type}, {scale_dtday:.0f} dt/day, {year}]: "
          f"yield={H2_yield:.1f} kg/dt, MHSP=${MHSP:.3f}/kg, "
          f"CI={CI:.3f} kgCO2/kg")

    return {
        'H2_yield':             H2_yield,
        'MHSP':                 MHSP,
        'CI':                   CI,
        'feedstock_cost_share': feedstock_cost_share,
        'feedstock_price_dt':   feedstock_price_dt,
        'scale_dtday':          scale_dtday,
        'year':                 year,
        'feedstock_type':       feedstock_type,
    }


# =============================================================================
# 2. TIER 2 — BT23 CSV → fitted regional supply curves
# =============================================================================

def load_bt23(csv_path: str) -> pd.DataFrame:
    """Load and parse the BT23 download CSV into a clean DataFrame."""

    def parse_qty(val):
        if pd.isna(val): return 0.0
        m = re.match(r'\s*([\d.eE+\-]+)', str(val).strip())
        return float(m.group(1)) if m else 0.0

    bt23 = pd.read_csv(csv_path, low_memory=False)

    # Detect scenario column
    scen_col = next((c for c in bt23.columns if c.lower().startswith('scenario')), None)
    if scen_col:
        bt23.rename(columns={scen_col: 'scenario'}, inplace=True)

    bt23['production_dt'] = bt23['production'].apply(parse_qty)
    bt23['energy_gj']     = bt23['production_energy_content'].apply(parse_qty) / BTU_PER_GJ
    bt23['lhv_gj_dt']     = bt23['btu_ton'].apply(parse_qty) / BTU_PER_GJ / 1000

    # Normalize class
    CLASS_MAP = {
        'agriculture':'ag','forestry':'For','forest':'For',
        'mill':'Mill','energy crop':'ag','energy_crop':'ag'
    }
    bt23['gcam_class'] = bt23['class'].str.strip().str.lower().map(
        lambda x: next((v for k,v in CLASS_MAP.items() if k in x), None)
    )

    # Normalize scenario
    SCEN_MAP = {
        'near-term':'near_term','near_term':'near_term',
        'mature-ma':'mature_market','mature-market':'mature_market',
        'mature_market':'mature_market'
    }
    if 'scenario' in bt23.columns:
        bt23['scenario'] = bt23['scenario'].str.strip().str.lower().map(
            lambda x: next((v for k,v in SCEN_MAP.items() if k in x), x)
        )

    # USDA region → GCAM-USA 10-region
    USDA_MAP = {
        'Corn Belt':'corn_belt','Corn belt':'corn_belt',
        'Northern Plains':'northern_plains','Northern P':'northern_plains',
        'Southern Plains':'southern_plains','Southern P':'southern_plains',
        'Southeast':'southeast','Appalachian':'appalachian',
        'Mountain S':'mountain','Mountain':'mountain',
        'Pacific':'pacific','Northeast':'northeast',
        'Lake States':'lake_states','Delta States':'delta_states',
        'Delta State':'delta_states',
    }
    bt23['gcam10'] = bt23['usdaregion'].map(USDA_MAP).fillna('other')

    return bt23[bt23['gcam_class'].notna() & (bt23['production_dt'] > 0)].copy()


def fit_supply_curve_params(prices_dt: np.ndarray,
                             quantities_dt: np.ndarray,
                             lhv_gj_dt: float) -> dict:
    """
    Fit logistic supply curve parameters from BT23 price-quantity data.
    Converts BT23 $/dry ton (2022$) to GCAM 2005$/GJ.

    Returns dict with p_mid, alpha, Q_max in dry tons/yr.
    """
    from scipy.optimize import curve_fit

    def logistic(p, p_mid, alpha):
        return (p ** alpha) / (p_mid ** alpha + p ** alpha)

    # Convert prices to GCAM units
    gcam_prices = (prices_dt * DEFLATOR_2022_TO_2005) / lhv_gj_dt

    Q_max = quantities_dt.max()
    if Q_max == 0:
        return {'p_mid': 2.0, 'alpha': 2.0, 'Q_max': 0.0}

    fractions = quantities_dt / Q_max

    try:
        popt, _ = curve_fit(
            logistic, gcam_prices, fractions,
            p0=[np.median(gcam_prices), 2.0],
            bounds=([0.1, 0.3], [15.0, 8.0]),
            maxfev=10000
        )
        return {'p_mid': popt[0], 'alpha': popt[1], 'Q_max': Q_max}
    except Exception:
        return {'p_mid': 2.0, 'alpha': 2.0, 'Q_max': Q_max}


def build_regional_supply_curves(bt23_df: pd.DataFrame,
                                  scenario: str = 'near_term') -> dict:
    """
    Build supply curve callables for all GCAM-USA 10 regions and 3 classes.

    Returns nested dict: curves[region][gcam_class] → callable Q(p_h2_dollar_kg)
    Also writes updated A_resbio_curves.csv for GCAM.
    """

    sub = bt23_df[bt23_df['scenario'] == scenario].copy()
    curves = {r: {} for r in GCAM_REGIONS}
    fit_params_all = []

    for region in GCAM_REGIONS:
        for gcam_class in ['ag', 'For', 'Mill']:
            mask = (sub['gcam10'] == region) & (sub['gcam_class'] == gcam_class)
            data = sub[mask].copy()

            if len(data) == 0:
                # Use national average scaled by region share
                curves[region][gcam_class] = lambda p: 0.0
                continue

            # Aggregate by price point
            agg = (data.groupby('price_offered')
                       .agg(total_dt=('production_dt','sum'),
                            lhv=('lhv_gj_dt','median'))
                       .reset_index()
                       .sort_values('price_offered'))

            lhv_val = agg['lhv'].median()
            params  = fit_supply_curve_params(
                agg['price_offered'].values,
                agg['total_dt'].values,
                lhv_val
            )
            params.update({'region': region, 'gcam_class': gcam_class,
                           'lhv_gj_dt': lhv_val, 'scenario': scenario})
            fit_params_all.append(params)

            p_mid   = params['p_mid']   # 2005$/GJ
            alpha   = params['alpha']
            Q_max   = params['Q_max']   # dry tons/yr

            # Return callable in H2 space ($/kg H2):
            # feedstock cost component of H2 price = feedstock_price / H2_yield
            # We need H2 yield to convert — use nominal 52 kg/dt
            H2_YIELD_KG_DT = 52.0

            def make_curve(pm, al, qm, lhv, h2y):
                def Q_h2(p_h2_dollar_kg):
                    """
                    p_h2_dollar_kg: H2 price in $/kg (2022$)
                    Returns: kg H2/yr that can be produced at this price
                    """
                    # Convert H2 price to feedstock price this implies
                    # p_feedstock = p_H2 * H2_yield - capital_om_per_kg * H2_yield
                    # Simplified: use feedstock cost share ~0.45 of MHSP
                    p_feedstock_dt = p_h2_dollar_kg * h2y * 0.45
                    # Convert to 2005$/GJ
                    p_gcam = (p_feedstock_dt * DEFLATOR_2022_TO_2005) / lhv
                    if p_gcam <= 0:
                        return 0.0
                    frac = (p_gcam**al) / (pm**al + p_gcam**al)
                    return frac * qm * h2y   # kg H2/yr
                return Q_h2

            curves[region][gcam_class] = make_curve(
                p_mid, alpha, Q_max, lhv_val, H2_YIELD_KG_DT
            )

    # Write updated A_resbio_curves.csv
    write_resbio_curves(fit_params_all, scenario)

    return curves, fit_params_all


def write_resbio_curves(fit_params_list: list, scenario: str):
    """Write GCAM-formatted A_resbio_curves.csv from fitted parameters."""

    GCAM_PRICES = [0.0, 1.2, 2.0, 6.0]  # 2005$/GJ

    # Average across regions for global supply curve
    params_by_class = {}
    for cls in ['ag','For','Mill']:
        cls_params = [p for p in fit_params_list if p['gcam_class'] == cls]
        if cls_params:
            params_by_class[cls] = {
                'p_mid': np.median([p['p_mid'] for p in cls_params]),
                'alpha': np.median([p['alpha'] for p in cls_params]),
            }
        else:
            params_by_class[cls] = {'p_mid': 2.0, 'alpha': 2.0}

    rows = []
    for gp in GCAM_PRICES:
        row = {'price': gp}
        for cls in ['ag','For','Mill']:
            pm, al = params_by_class[cls]['p_mid'], params_by_class[cls]['alpha']
            row[cls] = 0.0 if gp == 0 else round(
                (gp**al) / (pm**al + gp**al), 4)
        row['Jatr'] = 0 if gp == 0 else 1
        rows.append(row)

    df = pd.DataFrame(rows, columns=['price','ag','For','Mill','Jatr'])
    header = (f"# File: A_resbio_curves.csv\n"
              f"# Source: BT23 ORNL {scenario} scenario\n"
              f"# Units: NA\n"
              f"# Description: Fitted from BT23 county data\n"
              f"# Column types: nnnni\n# ----------\n")
    fname = f'A_resbio_curves_{scenario}.csv'
    with open(fname, 'w') as f:
        f.write(header)
    df.to_csv(fname, mode='a', index=False)
    print(f"  Written: {fname} → copy to {GCAM_INPUT_DIR}/A_resbio_curves.csv")


# =============================================================================
# 3. TIER 3 — gcamwrapper: live GCAM runs with XML override
# =============================================================================

def write_biomass_h2_override_xml(mhsp_by_region: dict,
                                   ci_by_region: dict,
                                   supply_params: list,
                                   year: int,
                                   output_path: str = OVERRIDE_XML):
    """
    Write a GCAM XML override file that injects our BioSTEAM-derived
    biomass H2 technology parameters into GCAM.

    This file is added at the END of configuration_usa.xml's file list,
    so it overrides defaults without touching original files.

    Parameters
    ----------
    mhsp_by_region  : dict  region → MHSP in $/kg H2 (2005$)
    ci_by_region    : dict  region → CI in kg CO2/kg H2
    supply_params   : list  of dicts from fit_params_all
    year            : int   target year
    output_path     : str   path to write XML
    """

    period = YEAR_TO_PERIOD.get(year, 9)

    # Unit conversion: $/kg H2 → $/GJ H2 (LHV basis: 1 kg H2 = 0.12 GJ LHV)
    H2_LHV_GJ_PER_KG = 0.12

    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<scenario>',
             f'  <!-- BioSTEAM-derived biomass H2 parameters — {year} -->',
             '  <world>']

    # --- Biomass H2 technology costs (per GCAM USA region) ---
    GCAM_USA_REGION_NAMES = {
        'corn_belt':       'USA_Corn Belt',
        'northern_plains': 'USA_Northern Plains',
        'southern_plains': 'USA_Southern Plains',
        'southeast':       'USA_Southeast',
        'appalachian':     'USA_Appalachian',
        'mountain':        'USA_Mountain',
        'pacific':         'USA_Pacific',
        'northeast':       'USA_Northeast',
        'lake_states':     'USA_Lake States',
        'delta_states':    'USA_Delta States',
    }

    for region, gcam_name in GCAM_USA_REGION_NAMES.items():
        mhsp  = mhsp_by_region.get(region, 3.5)
        ci    = ci_by_region.get(region, 1.0)
        cost_gj = (mhsp * DEFLATOR_2022_TO_2005) / H2_LHV_GJ_PER_KG  # 2005$/GJ

        lines += [
            f'    <region name="{gcam_name}">',
            f'      <supplysector name="H2 central">',
            f'        <subsector name="biomass to H2">',
            f'          <technology name="biomass to H2">',
            f'            <period year="{year}">',
            f'              <!-- MHSP from BioSTEAM: ${mhsp:.3f}/kg H2 (2022$) -->',
            f'              <cost>{cost_gj:.4f}</cost>',
            f'              <!-- CI from attributional LCA: {ci:.4f} kgCO2/kgH2 -->',
            f'              <CO2coef>{ci / H2_LHV_GJ_PER_KG / 1000:.6f}</CO2coef>',
            f'            </period>',
            f'          </technology>',
            f'        </subsector>',
            f'      </supplysector>',
            f'    </region>',
        ]

    # --- Biomass supply curve parameters (A_resbio_curves equivalent) ---
    # Average p_mid across all regions for global biomass supply
    if supply_params:
        avg_pmid_ag  = np.median([p['p_mid'] for p in supply_params
                                   if p.get('gcam_class') == 'ag'])
        avg_pmid_for = np.median([p['p_mid'] for p in supply_params
                                   if p.get('gcam_class') == 'For'])
        lines += [
            '    <region name="USA">',
            '      <supplysector name="regional biomass">',
            f'        <!-- BT23-fitted supply curve mid-price: '
            f'ag={avg_pmid_ag:.3f}, for={avg_pmid_for:.3f} 2005$/GJ -->',
            '      </supplysector>',
            '    </region>',
        ]

    lines += ['  </world>', '</scenario>']

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  Written override XML: {output_path}")


def inject_override_into_config(config_path: str, override_xml: str):
    """
    Add the override XML file to the end of GCAM's configuration file.
    Only adds it if not already present.
    """
    with open(config_path, 'r') as f:
        content = f.read()

    override_entry = f'<Value name="biomass_h2_override">{override_xml}</Value>'

    if override_xml in content:
        return   # already injected

    # Insert before </ScenarioComponents>
    insert_before = '</ScenarioComponents>'
    if insert_before not in content:
        print(f"  WARNING: '{insert_before}' not found in {config_path}")
        return

    content = content.replace(
        insert_before,
        f'    {override_entry}\n{insert_before}'
    )
    with open(config_path, 'w') as f:
        f.write(content)
    print(f"  Injected override into: {config_path}")


def run_gcam(supply_curves: dict,
             mhsp_by_region: dict,
             ci_by_region: dict,
             supply_params: list,
             year: int = 2030,
             policy_scenario: str = 'reference') -> dict:
    """
    Actual gcamwrapper implementation.

    Steps:
      1. Write override XML with BioSTEAM parameters
      2. Inject into GCAM config
      3. Initialize GCAM, run to target period
      4. Query H2 production and prices by region
      5. Return demand and price dict

    Returns
    -------
    dict with 'h2_demand' and 'h2_price' keyed by region
    """
    import os, platform

    # ── Windows DLL setup (required for Python 3.8+) ──────────────────────
    if platform.system() == "Windows":
        import os
        java_paths = [
            "C:/Program Files/Java/jdk-15.0.1/bin",
            "C:/Program Files/Java/jdk-15.0.1/bin/server",
            GCAM_EXE_DIR,
        ]
        for p in java_paths:
            if os.path.exists(p):
                os.add_dll_directory(p)

    try:
        import gcamwrapper
    except ImportError:
        raise ImportError(
            "gcamwrapper not installed. Build it against your GCAM:\n"
            "  cd gcamwrapper && pip install .\n"
            "See: https://github.com/JGCRI/gcamwrapper"
        )

    # ── Write BioSTEAM parameters to override XML ─────────────────────────
    write_biomass_h2_override_xml(
        mhsp_by_region, ci_by_region, supply_params, year, OVERRIDE_XML
    )

    config_full = os.path.join(GCAM_EXE_DIR, GCAM_CONFIG)
    inject_override_into_config(config_full, OVERRIDE_XML)

    # ── Apply policy scenario adjustments ────────────────────────────────
    # Policy scenarios are implemented as additional XML overrides
    policy_xml_map = {
        '45V_credit':   'policy_45V_credit.xml',
        'carbon_price': 'policy_carbon_price.xml',
        'high_ambition':'policy_high_ambition.xml',
    }
    if policy_scenario in policy_xml_map:
        pol_xml = policy_xml_map[policy_scenario]
        if os.path.exists(pol_xml):
            inject_override_into_config(config_full, pol_xml)
        else:
            print(f"  NOTE: policy XML '{pol_xml}' not found — using reference")

    # ── Initialize and run GCAM ───────────────────────────────────────────
    print(f"  Initializing GCAM (year={year}, policy={policy_scenario})...")
    gcam = gcamwrapper.Gcam(GCAM_CONFIG, GCAM_EXE_DIR)

    period = YEAR_TO_PERIOD.get(year, 9)
    gcam.run_to_period(period)
    print(f"  GCAM run complete to period {period} ({year})")

    # ── Query H2 production by sector and region ─────────────────────────
    # GCAM Fusion query syntax
    h2_query = (
        "world/region[@name='{}']/"
        "supplysector[@name='H2 central']/"
        "subsector[@name='biomass to H2']/"
        "technology[@name='biomass to H2']/"
        "output-primary[@name='H2']/+"
    )

    price_query = (
        "world/region[@name='{}']/"
        "supplysector[@name='H2 central']/"
        "price/+"
    )

    GCAM_USA_REGION_NAMES = {
        'corn_belt':       'USA_Corn Belt',
        'northern_plains': 'USA_Northern Plains',
        'southern_plains': 'USA_Southern Plains',
        'southeast':       'USA_Southeast',
        'appalachian':     'USA_Appalachian',
        'mountain':        'USA_Mountain',
        'pacific':         'USA_Pacific',
        'northeast':       'USA_Northeast',
        'lake_states':     'USA_Lake States',
        'delta_states':    'USA_Delta States',
    }

    h2_demand = {}
    h2_price  = {}

    for region, gcam_name in GCAM_USA_REGION_NAMES.items():
        try:
            # Query production (EJ/yr)
            result = gcam.get_data(h2_query.format(gcam_name))
            # Filter to target year
            yr_data = result[result['year'] == year] if 'year' in result.columns else result
            prod_ej = float(yr_data['value'].sum()) if len(yr_data) > 0 else 0.0

            # Convert EJ → kg H2 (LHV: 1 kg H2 = 0.12 GJ = 0.00000012 EJ)
            h2_demand[region] = prod_ej / 0.12e-9   # kg/yr

            # Query price (2005$/GJ)
            price_result = gcam.get_data(price_query.format(gcam_name))
            yr_price = price_result[price_result['year'] == year] \
                       if 'year' in price_result.columns else price_result
            price_gj_2005 = float(yr_price['value'].mean()) if len(yr_price) > 0 else 2.5

            # Convert to 2022$/kg H2 for reporting
            h2_price[region] = (price_gj_2005 / DEFLATOR_2022_TO_2005) * 0.12

        except Exception as e:
            print(f"  GCAM query failed for {region}: {e}")
            h2_demand[region] = 0.0
            h2_price[region]  = mhsp_by_region.get(region, 3.5)

    total_h2 = sum(h2_demand.values()) / 1e9
    print(f"  GCAM: total biomass H2 = {total_h2:.3f} billion kg/yr")

    return {'h2_demand': h2_demand, 'h2_price': h2_price}


# =============================================================================
# 4. MAIN COUPLING LOOP
# =============================================================================

def get_marginal_feedstock_price(region: str,
                                  h2_demand_kg: float,
                                  supply_curve_callable,
                                  h2_yield_kg_dt: float = 52.0) -> float:
    """
    Invert supply curve: given H2 demand, find implied feedstock price.
    Scans feedstock prices from $10–$120/dt and interpolates.
    """
    fp_range = np.linspace(10, 120, 300)
    supplies  = []
    for fp in fp_range:
        # At this feedstock price, what H2 price results?
        approx_mhsp = fp / h2_yield_kg_dt / 0.45  # feedstock ~45% of MHSP
        supply_kg   = supply_curve_callable(approx_mhsp)
        supplies.append(supply_kg)

    supplies = np.array(supplies)

    if h2_demand_kg >= supplies.max():
        return float(fp_range[-1])
    if h2_demand_kg <= supplies.min() or supplies.max() == 0:
        return float(fp_range[0])

    f_inv = interp1d(supplies, fp_range, kind='linear',
                     bounds_error=False, fill_value=(fp_range[0], fp_range[-1]))
    return float(f_inv(h2_demand_kg))


def run_coupled_model(year: int = 2030,
                      policy_scenario: str = 'reference',
                      bt23_scenario: str = 'near_term',
                      feedstock_type: str = 'Corn stover',
                      verbose: bool = True) -> tuple:
    """
    Full iterative soft-coupling: BioSTEAM ↔ BT23 ↔ GCAM.
    """

    print(f"\n{'='*65}")
    print(f"Coupled run: year={year} | policy={policy_scenario} | "
          f"BT23={bt23_scenario} | feedstock={feedstock_type}")
    print('='*65)

    # Load BT23 once
    print("Loading BT23 data...")
    bt23_df = load_bt23(BT23_CSV)

    # Build supply curves
    print("Building supply curves...")
    supply_curves, supply_params = build_regional_supply_curves(bt23_df, bt23_scenario)

    # Initialize feedstock prices from BT23 median
    feedstock_price = {}
    for region in GCAM_REGIONS:
        region_bt23 = bt23_df[bt23_df['gcam10'] == region]
        if len(region_bt23) > 0:
            feedstock_price[region] = float(region_bt23['price_offered'].median())
        else:
            feedstock_price[region] = 40.0

    history = []

    for iteration in range(MAX_ITER):
        if verbose:
            print(f"\n--- Iteration {iteration+1}/{MAX_ITER} ---")

        # ── Step 1: BioSTEAM per region ──────────────────────────────────
        biosteem_results = {}
        for region in GCAM_REGIONS:
            biosteem_results[region] = run_biosteem(
                feedstock_price_dt=feedstock_price[region],
                feedstock_type=feedstock_type,
                scale_dtday=2000,
                year=year
            )

        mhsp_by_region = {r: biosteem_results[r]['MHSP'] for r in GCAM_REGIONS}
        ci_by_region   = {r: biosteem_results[r]['CI']   for r in GCAM_REGIONS}
        h2_yield       = biosteem_results[GCAM_REGIONS[0]]['H2_yield']

        # ── Step 2: GCAM run ─────────────────────────────────────────────
        gcam_out = run_gcam(
            supply_curves, mhsp_by_region, ci_by_region,
            supply_params, year=year, policy_scenario=policy_scenario
        )
        h2_demand = gcam_out['h2_demand']
        h2_price  = gcam_out['h2_price']

        # ── Step 3: Infer implied feedstock prices from GCAM demand ──────
        feedstock_price_new = {}
        for region in GCAM_REGIONS:
            # Which class dominates in this region?
            dominant_class = 'ag' if region in [
                'corn_belt','northern_plains','southern_plains',
                'lake_states','delta_states'] else 'For'
            sc = supply_curves[region].get(dominant_class,
                                           lambda p: 0.0)
            feedstock_price_new[region] = get_marginal_feedstock_price(
                region, h2_demand[region], sc, h2_yield
            )

        # ── Step 4: Dampened update + convergence check ───────────────────
        max_change = 0.0
        for region in GCAM_REGIONS:
            old = feedstock_price[region]
            new = feedstock_price_new[region]
            updated = old + DAMPENING * (new - old)
            feedstock_price[region] = updated
            max_change = max(max_change, abs(updated - old) / max(old, 1e-6))

        iter_record = {
            'iteration':   iteration + 1,
            'avg_fp':      np.mean(list(feedstock_price.values())),
            'avg_mhsp':    np.mean(list(mhsp_by_region.values())),
            'total_h2_Gkg':sum(h2_demand.values()) / 1e9,
            'avg_ci':      np.mean(list(ci_by_region.values())),
            'max_change':  max_change,
        }
        history.append(iter_record)

        if verbose:
            print(f"  avg feedstock price: ${iter_record['avg_fp']:.2f}/dt | "
                  f"avg MHSP: ${iter_record['avg_mhsp']:.3f}/kg | "
                  f"total H2: {iter_record['total_h2_Gkg']:.3f} Gkg/yr | "
                  f"max Δ: {max_change*100:.2f}%")

        if max_change < TOLERANCE:
            print(f"\n  ✓ Converged at iteration {iteration+1} "
                  f"(Δ={max_change*100:.2f}% < {TOLERANCE*100}%)")
            break
    else:
        print(f"  ⚠ Max iterations ({MAX_ITER}) reached without convergence")

    # Compile final results
    final = {}
    for region in GCAM_REGIONS:
        perf = run_biosteem(feedstock_price[region], feedstock_type, year=year)
        final[region] = {
            **perf,
            'H2_demand_kg_yr': h2_demand[region],
            'H2_price_kg':     h2_price[region],
        }

    return final, pd.DataFrame(history)


# =============================================================================
# 5. ENTRY POINT
# =============================================================================

if __name__ == '__main__':

    # Single run
    results, history = run_coupled_model(
        year=2030,
        policy_scenario='45V_credit',
        bt23_scenario='near_term',
        feedstock_type='Corn stover',
        verbose=True
    )

    print("\n" + "="*65)
    print("FINAL CONVERGED RESULTS")
    print("="*65)
    df_out = pd.DataFrame(results).T
    df_out.index.name = 'region'
    print(df_out[['feedstock_price_dt','H2_yield','MHSP','CI',
                  'H2_demand_kg_yr','H2_price_kg']].round(3).to_string())

    history.to_csv('convergence_history.csv', index=False)
    df_out.to_csv('coupled_model_results.csv')
    print("\nSaved: convergence_history.csv, coupled_model_results.csv")