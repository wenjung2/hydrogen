"""
BT23 → GCAM Biomass Supply Curve Integration (v3 - multi-scenario)
==================================================================
Handles BT23 data with mixed scenarios (near-term, mature-market low/med/high)
Generates separate A_resbio_curves files per scenario for sensitivity analysis.

BT23 column structure (confirmed from data):
  class, subclass, resource, fips, county, state_name,
  usdaregion, CountySqmi, model_name, scenario_n (or scenario_name),
  price_offered, production (e.g. "26839 dt"), production_unit,
  btu_ton, production_energy_content (e.g. "3.99E+11 BTU"),
  energy_content_unit, production (landside?), landso...

Requirements: pip install pandas numpy scipy matplotlib
Usage: python bt23_to_gcam_biomass_v3.py
"""

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import re, os, warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. CONFIGURATION — adjust these to match your file
# =============================================================================

BT23_FILE = "C:/Users/IGB/OneDrive - University of Illinois - Urbana/3-Research/6-Hydrogen/billionton_23_agri.csv"      # ← your BT23 download filename

# Scenario name mapping — BT23 uses truncated names in CSVs
# Keys = what appears in your 'scenario_n' column (partial match ok)
SCENARIO_MAP = {
    'near-term':        'near_term',
    'near_term':        'near_term',
    'mature-ma':        'mature_market',   # truncated in your file
    'mature-market':    'mature_market',
    'mature_market':    'mature_market',
    'mature-market low':'mature_market_low',
    'mature-market med':'mature_market_med',
    'mature-market high':'mature_market_high',
}

# BT23 class → GCAM biomass category
CLASS_MAP = {
    'agriculture': 'ag',
    'forestry':    'For',
    'forest':      'For',
    'mill':        'Mill',
    'energy crop': 'ag',   # dedicated energy crops → ag bucket in GCAM
    'energy_crop': 'ag',
    'waste':       'Mill', # waste streams → mill approximation
}

# GCAM output price breakpoints (2005$/GJ) for A_resbio_curves.csv
GCAM_PRICE_POINTS = [0.0, 1.2, 2.0, 6.0]

# Unit conversion
BTU_PER_GJ          = 947817.12
DEFLATOR_2022_TO_2005 = 0.693   # GDP deflator 2022→2005

# GCAM total US residue potential (denominators for A_bio_frac_prod_R fractions)
# These are approximate — replace with GCAM reference scenario output if available
GCAM_USA_TOTAL_DT = {'ag': 500e6, 'For': 250e6, 'Mill': 30e6}

# Output directory
OUT_DIR = 'gcam_biomass_outputs'
os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# 2. LOAD DATA
# =============================================================================

print(f"Loading: {BT23_FILE}")
bt23 = pd.read_csv(BT23_FILE, low_memory=False)
print(f"  Shape: {bt23.shape}")

# Detect scenario column name (could be 'scenario_n' or 'scenario_name')
scen_col = next((c for c in bt23.columns if c.lower().startswith('scenario')), None)
if scen_col is None:
    raise ValueError("No scenario column found. Expected 'scenario_n' or 'scenario_name'.")
print(f"  Scenario column: '{scen_col}'")
print(f"  Unique scenarios: {bt23[scen_col].unique()}")
print(f"  Price points: {sorted(bt23['price_offered'].unique())}")
print(f"  Classes: {bt23['class'].unique()}")

# =============================================================================
# 3. PARSE AND CLEAN
# =============================================================================

def parse_qty(val):
    """Extract float from '26839 dt', '3.99E+11 BTU', '0 dt', etc."""
    if pd.isna(val):
        return 0.0
    m = re.match(r'\s*([\d.eE+\-]+)', str(val).strip())
    return float(m.group(1)) if m else 0.0

bt23['production_dt'] = bt23['production'].apply(parse_qty)
bt23['energy_gj']     = bt23['production_energy_content'].apply(parse_qty) / BTU_PER_GJ

# Normalize scenario names
bt23['scenario_clean'] = bt23[scen_col].str.strip().str.lower()
bt23['scenario_clean'] = bt23['scenario_clean'].map(
    lambda x: next((v for k, v in SCENARIO_MAP.items() if k in x), x)
)

# Map class to GCAM category
bt23['gcam_class'] = bt23['class'].str.strip().str.lower().map(
    lambda x: next((v for k, v in CLASS_MAP.items() if k in x), None)
)

# Filter valid rows
bt23 = bt23[bt23['gcam_class'].notna() & (bt23['production_dt'] > 0)].copy()
print(f"\n  Non-zero production rows: {len(bt23):,}")
print(f"  Cleaned scenarios: {bt23['scenario_clean'].unique()}")

# =============================================================================
# 4. COMPUTE LHV PER CLASS FROM btu_ton FIELD
# =============================================================================

lhv = (bt23
    .groupby('gcam_class')['btu_ton']
    .median()
    .apply(lambda x: x / BTU_PER_GJ)
)
print(f"\nLHV by class (GJ/dry ton, from btu_ton field):")
for cls, val in lhv.items():
    print(f"  {cls}: {val:.3f} GJ/dt")

def to_gcam_price(price_dt_2022, cls):
    lhv_val = lhv.get(cls, 16.0)
    return (price_dt_2022 * DEFLATOR_2022_TO_2005) / lhv_val

# =============================================================================
# 5. PROCESS EACH SCENARIO
# =============================================================================

def gcam_curve(p, p_mid, alpha):
    return (p ** alpha) / (p_mid ** alpha + p ** alpha)

def fit_curve(prices, fractions):
    """Fit logistic supply curve, return (p_mid, alpha)."""
    mask = prices > 0
    p, f = prices[mask], fractions[mask]
    if len(p) < 2:
        return 1.5, 2.0
    try:
        popt, _ = curve_fit(gcam_curve, p, f,
                            p0=[np.median(p), 2.0],
                            bounds=([0.1, 0.3], [15.0, 8.0]),
                            maxfev=10000)
        return float(popt[0]), float(popt[1])
    except Exception:
        return 1.5, 2.0

scenarios = bt23['scenario_clean'].unique()
all_results  = {}   # scenario → fitted params
all_curves   = {}   # scenario → DataFrame for A_resbio_curves
regional_all = []   # for regional breakdown

print(f"\nProcessing {len(scenarios)} scenario(s): {scenarios}")

for scenario in sorted(scenarios):
    print(f"\n{'='*55}")
    print(f"SCENARIO: {scenario}")
    print('='*55)

    sub = bt23[bt23['scenario_clean'] == scenario].copy()

    # --- USA totals by class and price ---
    usa = (sub
        .groupby(['gcam_class', 'price_offered'])
        .agg(total_dt=('production_dt','sum'),
             total_gj=('energy_gj','sum'),
             n_counties=('fips','nunique'))
        .reset_index()
    )

    max_dt = usa.groupby('gcam_class')['total_dt'].max().rename('max_dt')
    usa = usa.merge(max_dt, on='gcam_class')
    usa['fraction']   = usa['total_dt'] / usa['max_dt']
    usa['gcam_price'] = usa.apply(
        lambda r: to_gcam_price(r['price_offered'], r['gcam_class']), axis=1
    )

    # --- Print supply totals ---
    print(f"\n  Supply totals (million dry tons/yr):")
    for cls in ['ag','For','Mill']:
        cls_data = usa[usa['gcam_class']==cls].sort_values('price_offered')
        if len(cls_data) == 0:
            print(f"    {cls}: no data")
            continue
        pts = " | ".join(
            f"${r.price_offered}/dt→{r.total_dt/1e6:.1f}Mt ({r.fraction:.2f})"
            for _, r in cls_data.iterrows()
        )
        print(f"    {cls}: {pts}")

    # --- Fit curves ---
    params = {}
    for cls in ['ag', 'For', 'Mill']:
        cls_data = usa[usa['gcam_class']==cls].sort_values('gcam_price')
        if len(cls_data) == 0:
            params[cls] = {'p_mid':1.5,'alpha':2.0,'max_dt':0,'max_gj':0}
            continue
        prices    = np.concatenate([[0.0], cls_data['gcam_price'].values])
        fractions = np.concatenate([[0.0], cls_data['fraction'].values])
        p_mid, alpha = fit_curve(prices, fractions)
        params[cls] = {
            'p_mid':  p_mid,
            'alpha':  alpha,
            'max_dt': float(cls_data['max_dt'].iloc[0]),
            'max_gj': float(cls_data['total_gj'].max())
        }
        print(f"\n  {cls} fit: p_mid={p_mid:.3f} $/GJ, alpha={alpha:.3f} "
              f"| max={params[cls]['max_dt']/1e6:.1f} Mt/yr")

    all_results[scenario] = params

    # --- Build A_resbio_curves rows ---
    rows = []
    for gp in GCAM_PRICE_POINTS:
        row = {'price': gp}
        for cls in ['ag', 'For', 'Mill']:
            if gp == 0.0:
                row[cls] = 0.0
            else:
                row[cls] = round(gcam_curve(gp,
                                            params[cls]['p_mid'],
                                            params[cls]['alpha']), 4)
        row['Jatr'] = 0 if gp == 0.0 else 1
        rows.append(row)

    df_curve = pd.DataFrame(rows, columns=['price','ag','For','Mill','Jatr'])
    all_curves[scenario] = df_curve
    print(f"\n  A_resbio_curves for {scenario}:")
    print(df_curve.to_string(index=False))

    # --- Write file ---
    fname = os.path.join(OUT_DIR, f'A_resbio_curves_{scenario}.csv')
    header = (
        f"# File: A_resbio_curves.csv\n"
        f"# Original source: BT23 ORNL Billion-Ton Report 2023\n"
        f"# Title: A_resbio_curves\n"
        f"# Units: NA\n"
        f"# Description: Residue biomass fraction by price — BT23 {scenario} scenario\n"
        f"# GDP deflator 2022->2005: {DEFLATOR_2022_TO_2005}\n"
        f"# LHV source: btu_ton field in BT23 data\n"
        f"# Column types: nnnni\n"
        f"# ----------\n"
    )
    with open(fname, 'w') as f:
        f.write(header)
    df_curve.to_csv(fname, mode='a', index=False)
    print(f"  Written: {fname}")

    # --- Regional breakdown ---
    reg = (sub
        .groupby(['usdaregion', 'gcam_class', 'price_offered'])
        .agg(total_dt=('production_dt','sum'), total_gj=('energy_gj','sum'))
        .reset_index()
    )
    reg_max = reg.groupby(['usdaregion','gcam_class'])['total_dt'].max().rename('max_dt')
    reg = reg.merge(reg_max, on=['usdaregion','gcam_class'])
    reg['fraction']   = reg['total_dt'] / reg['max_dt']
    reg['gcam_price'] = reg.apply(
        lambda r: to_gcam_price(r['price_offered'], r['gcam_class']), axis=1
    )
    reg['scenario'] = scenario
    regional_all.append(reg)

# =============================================================================
# 6. SCENARIO COMPARISON TABLE
# =============================================================================

print(f"\n{'='*55}")
print("SCENARIO COMPARISON — fractions at each GCAM price point")
print('='*55)

for cls in ['ag', 'For', 'Mill']:
    print(f"\n  {cls} residues:")
    header_row = f"  {'price':>6}" + "".join(f"  {s:>18}" for s in sorted(all_curves.keys()))
    print(header_row)
    for gp in GCAM_PRICE_POINTS:
        row_str = f"  {gp:>6.1f}"
        for scen in sorted(all_curves.keys()):
            val = all_curves[scen][all_curves[scen]['price']==gp][cls].values
            row_str += f"  {val[0]:>18.4f}" if len(val) else f"  {'N/A':>18}"
        print(row_str)

# =============================================================================
# 7. A_bio_frac_prod_R UPDATE SUMMARY
# =============================================================================

print(f"\n{'='*55}")
print("A_bio_frac_prod_R.csv — GCAM region 1 (USA) updates")
print('='*55)
print(f"  {'Scenario':<25} {'ag':>8} {'For':>8} {'Mill':>8}")
print(f"  {'GCAM default':<25} {'0.2619':>8} {'0.6000':>8} {'0.8000':>8}")
print()
for scen in sorted(all_results.keys()):
    params = all_results[scen]
    row = f"  {scen:<25}"
    for cls in ['ag', 'For', 'Mill']:
        max_dt   = params[cls]['max_dt']
        new_frac = min(max_dt / GCAM_USA_TOTAL_DT[cls], 0.99) if max_dt > 0 else 0.0
        row += f" {new_frac:>8.4f}"
    print(row)

# =============================================================================
# 8. WRITE REGIONAL SUPPLY CURVES
# =============================================================================

if regional_all:
    df_regional = pd.concat(regional_all, ignore_index=True)
    out_reg = os.path.join(OUT_DIR, 'bt23_regional_supply_curves_all_scenarios.csv')
    df_regional.to_csv(out_reg, index=False)
    print(f"\nRegional breakdown written: {out_reg}")
    print(f"  Columns: {list(df_regional.columns)}")

# =============================================================================
# 9. INSTRUCTIONS
# =============================================================================

print(f"""
{'='*55}
NEXT STEPS
{'='*55}
1. Choose scenario for your reference GCAM run:
     near_term       → conservative, near-term deployment
     mature_market   → central estimate for long-run scenarios

2. Copy chosen file to GCAM:
     {OUT_DIR}/A_resbio_curves_<scenario>.csv
     → input/gcamdata/inst/extdata/aglu/A_resbio_curves.csv

3. Edit A_bio_frac_prod_R.csv row where GCAM_region==1
   using the fractions printed in section 7 above.

4. Rebuild gcamdata XML (in R):
     setwd('C:/GCAM/gcam-v8.2-Windows-Release-Package/input/gcamdata')
     library(gcamdata)
     driver()

5. For uncertainty analysis:
     Run GCAM once per scenario file (near_term, mature_market)
     to bracket supply-side uncertainty in your H2 results.

Output files in: ./{OUT_DIR}/
""")
