"""Deterministic BioSTEAM plant-scale sweep and GCAM add-on generation.

The representative plant size is varied in BioSTEAM while all other process
assumptions remain at their named central state. GCAM then receives one
technology definition per scale. GCAM does not optimize individual plant size;
it chooses the aggregate deployment of each representative technology.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pandas as pd

from ._gcam import GCAM_MODEL_YEARS, extract_gcam_quantile, write_gcam_addon_xml
from .model import create_model

__all__ = (
    'CORE_SCALE_DRY_SHORT_TPD',
    'dry_short_tpd_to_dry_kg_h',
    'evaluate_scale_point',
    'run_scale_sweep',
    'write_scale_sweep_batch',
    'write_scale_sweep_configuration',
    'write_scale_sweep_launcher',
)


# DOE/NREL report a 500-dry-short-ton/day first-of-a-kind assessment and
# approximately 2,000-2,205 dry ton/day central-design cases. Values above
# 2,205 are retained as clearly labeled engineering extrapolations.
CORE_SCALE_DRY_SHORT_TPD = (
    500.0,
    750.0,
    1000.0,
    1250.0,
    1500.0,
    1750.0,
    2000.0,
    2205.0,
    2500.0,
    3000.0,
)

KG_PER_DRY_SHORT_TON = 907.18474
REFERENCE_SCALE_DRY_SHORT_TPD = 2205.0

GCAM_ROOT = Path(r'C:\GCAM\gcam-v8.2-Windows-Release-Package')
DEFAULT_ADDON_DIRECTORY = GCAM_ROOT / 'input' / 'gcamdata' / 'add_ons' / 'scale_sweep'
DEFAULT_RESULTS_DIRECTORY = (
    Path(__file__).resolve().parent / 'analyses' / 'results' / 'scale_sweep'
)
DEFAULT_BATCH_TEMPLATE = (
    GCAM_ROOT / 'exe' / 'batch_SSP2_BioSTEAM_US_cap_six_scenarios.xml'
)
DEFAULT_BATCH_PATH = (
    GCAM_ROOT / 'exe' / 'batch_SSP2_BioSTEAM_US_scale_sweep.xml'
)
DEFAULT_CONFIGURATION_TEMPLATE = (
    GCAM_ROOT / 'exe' / 'configuration_biosteam_US_cap_six_scenarios.xml'
)
DEFAULT_CONFIGURATION_PATH = (
    GCAM_ROOT / 'exe' / 'configuration_biosteam_US_scale_sweep.xml'
)
DEFAULT_LAUNCHER_TEMPLATE = (
    GCAM_ROOT / 'exe' / 'run-biosteam-US-cap-six-scenarios.bat'
)
DEFAULT_LAUNCHER_PATH = (
    GCAM_ROOT / 'exe' / 'run-biosteam-US-scale-sweep.bat'
)


def dry_short_tpd_to_dry_kg_h(value):
    """Convert dry short tons/day to dry kg/hour."""
    value = float(value)
    if value <= 0.0:
        raise ValueError('Plant scale must be positive.')
    return value * KG_PER_DRY_SHORT_TON / 24.0


def _find_metric(series, element, name):
    element = element.casefold()
    name = name.casefold()
    matches = [
        label for label in series.index
        if isinstance(label, tuple)
        and len(label) >= 2
        and str(label[0]).strip().casefold() == element
        and str(label[1]).strip().casefold().startswith(name)
    ]
    if len(matches) != 1:
        raise KeyError(
            f'Expected one metric beginning with {element!r}/{name!r}; '
            f'found {len(matches)}.')
    return float(series.loc[matches[0]])


def _scale_label(scale_dry_short_tpd):
    rounded = round(float(scale_dry_short_tpd))
    if abs(float(scale_dry_short_tpd) - rounded) > 1e-9:
        raise ValueError('GCAM scale labels require whole dry short tons/day.')
    return f'{rounded:04d}tpd'


def evaluate_scale_point(
        scale_dry_short_tpd, *, ccs=True, technology_case='current',
        technology_year=2025):
    """Evaluate one central BioSTEAM plant-size case."""
    if not ccs:
        raise NotImplementedError(
            'The first threshold experiment is intentionally CCS-only.')
    scale_dry_kg_h = dry_short_tpd_to_dry_kg_h(scale_dry_short_tpd)
    model = create_model(
        scenario=2,
        technology_case=technology_case,
        technology_year=technology_year,
        technology_baseline_overrides={
            'Feedstock dry flow': scale_dry_kg_h,
        },
    )
    baseline = model.metrics_at_baseline()
    table = pd.DataFrame([baseline.to_numpy()], columns=baseline.index)
    gcam = extract_gcam_quantile(table, quantile=0.50, ccs=True)

    return model, baseline, gcam, {
        'scale_label': _scale_label(scale_dry_short_tpd),
        'scale_class': (
            'core evidence range'
            if float(scale_dry_short_tpd) <= REFERENCE_SCALE_DRY_SHORT_TPD
            else 'exploratory extrapolation'
        ),
        'dry_feed_capacity_short_ton_per_day': float(scale_dry_short_tpd),
        'dry_feed_capacity_kg_per_h': scale_dry_kg_h,
        'technology_case': technology_case,
        'technology_year': int(technology_year),
        'minimum_selling_price_USD_per_kg_H2': _find_metric(
            baseline, 'TEA', 'Minimum selling price'),
        'H2_nameplate_million_kg_per_year': _find_metric(
            baseline, 'TEA', 'Production rate (nameplate)'),
        'total_capital_investment_million_USD': _find_metric(
            baseline, 'TEA', 'Total capital investment'),
        'installed_equipment_cost_million_USD': _find_metric(
            baseline, 'TEA', 'Total installed equipment cost'),
        'annual_operating_cost_million_USD_per_year': _find_metric(
            baseline, 'TEA',
            'Annual operating cost (incl. electricity credit)'),
        'fixed_operating_cost_million_USD_per_year': _find_metric(
            baseline, 'TEA', 'Fixed operating cost'),
        'carbon_balance': _find_metric(baseline, 'Carbon', 'Carbon balance'),
        'GWP100_kg_CO2e_per_kg_H2': _find_metric(
            baseline, 'LCA', 'Total GWP100a'),
        'GREET45V_CI_kg_CO2e_per_kg_H2': _find_metric(
            baseline, 'LCA - 45VH2-GREET',
            'Well-to-gate carbon intensity'),
        'gcam_biomass_GJ_per_GJ_H2': gcam['regional_biomass'],
        'gcam_natural_gas_GJ_per_GJ_H2': gcam['regional_natural_gas'],
        'gcam_electricity_GJ_per_GJ_H2': gcam['electricity'],
        'gcam_water_withdrawal_m3_per_GJ_H2': gcam['water_withdrawal'],
        'gcam_water_consumption_m3_per_GJ_H2': gcam['water_consumption'],
        'gcam_remove_fraction': gcam['remove_fraction'],
        'gcam_nonenergy_2016_USD_per_GJ_H2': gcam['nonenergy_2016'],
        'gcam_nonenergy_1975_USD_per_GJ_H2': gcam['nonenergy_1975'],
    }


def run_scale_sweep(
        scales: Iterable[float] = CORE_SCALE_DRY_SHORT_TPD, *,
        technology_case='current', technology_year=2025,
        addon_directory=DEFAULT_ADDON_DIRECTORY,
        results_directory=DEFAULT_RESULTS_DIRECTORY):
    """Run the CCS scale sweep and write static GCAM technology add-ons."""
    scales = tuple(float(i) for i in scales)
    if not scales:
        raise ValueError('At least one plant scale is required.')
    if len(set(scales)) != len(scales):
        raise ValueError('Plant scales must be unique.')
    if any(i <= 0.0 for i in scales):
        raise ValueError('Plant scales must be positive.')

    addon_directory = Path(addon_directory)
    results_directory = Path(results_directory)
    addon_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)

    rows = []
    xml_paths = {}
    for scale in sorted(scales):
        _, _, gcam, row = evaluate_scale_point(
            scale,
            ccs=True,
            technology_case=technology_case,
            technology_year=technology_year,
        )
        label = row['scale_label']
        xml_path = addon_directory / (
            f'biosteam_bioh2_ccs_scale-{label}_{technology_case}.xml'
        )
        trajectory = {year: dict(gcam) for year in GCAM_MODEL_YEARS}
        write_gcam_addon_xml(
            trajectory,
            xml_path,
            ccs=True,
            source=(
                'deterministic BioSTEAM representative plant-scale sweep; '
                f'{scale:g} dry short ton/day; {technology_case} process; '
                f'technology year {technology_year}'
            ),
        )
        row['gcam_addon_xml'] = str(xml_path.resolve())
        rows.append(row)
        xml_paths[scale] = xml_path
        print(
            f'Completed {scale:g} dry short ton/day: '
            f'MSP={row["minimum_selling_price_USD_per_kg_H2"]:.4f} USD/kg, '
            f'GCAM non-energy cost='
            f'{row["gcam_nonenergy_1975_USD_per_GJ_H2"]:.4f} 1975 USD/GJ'
        )

    results = pd.DataFrame(rows).sort_values(
        'dry_feed_capacity_short_ton_per_day')
    result_path = results_directory / (
        f'bioh2_ccs_scale_sweep_{technology_case}_{technology_year}.csv'
    )
    results.to_csv(result_path, index=False)
    return results, result_path, xml_paths


def write_scale_sweep_batch(
        xml_paths, *, template_path=DEFAULT_BATCH_TEMPLATE,
        output_path=DEFAULT_BATCH_PATH,
        fixed_unabated_addon='biosteam_bioh2_p50.xml',
        include_cap_only=True):
    """Create a GCAM batch with cap-only and scale-specific CCS scenarios."""
    template_path = Path(template_path)
    output_path = Path(output_path)
    text = template_path.read_text(encoding='utf-8')
    marker = '<ComponentSet name="BioSTEAM US energy-CO2-cap six-scenario experiment">'
    start = text.find(marker)
    if start < 0:
        raise ValueError(f'Experiment component set was not found in {template_path}.')
    end = text.find('</ComponentSet>', start)
    if end < 0:
        raise ValueError(f'Experiment component set is incomplete in {template_path}.')
    end += len('</ComponentSet>')

    lines = [
        '<ComponentSet name="BioSTEAM CCS representative plant-scale sweep">',
        '  <!-- Common USA energy-CO2 cap; no hydrogen production incentive. -->',
    ]
    if include_cap_only:
        lines.extend((
            '  <FileSet name="_US_scale_cap_only">',
            '    <Value name="USA-energy-CO2-cap">../input/policy/bioh2_usa_energy_co2_cap.xml</Value>',
            '  </FileSet>',
        ))
    addon_root = GCAM_ROOT / 'input' / 'gcamdata' / 'add_ons'
    for scale, xml_path in sorted(xml_paths.items()):
        label = _scale_label(scale)
        relative = Path(xml_path).resolve().relative_to(addon_root.resolve())
        relative_text = relative.as_posix()
        lines.extend((
            f'  <FileSet name="_US_scale_{label}">',
            f'    <Value name="BioSTEAM-unabated">../input/gcamdata/add_ons/{fixed_unabated_addon}</Value>',
            f'    <Value name="BioSTEAM-CCS-scale-{label}">../input/gcamdata/add_ons/{relative_text}</Value>',
            '    <Value name="USA-energy-CO2-cap">../input/policy/bioh2_usa_energy_co2_cap.xml</Value>',
            '  </FileSet>',
        ))
    lines.append('</ComponentSet>')
    replacement = '\n'.join(lines)
    updated = text[:start] + replacement + text[end:]
    output_path.write_text(updated, encoding='utf-8')
    ET.parse(output_path)
    return output_path


def write_scale_sweep_configuration(
        *, template_path=DEFAULT_CONFIGURATION_TEMPLATE,
        output_path=DEFAULT_CONFIGURATION_PATH,
        batch_path=DEFAULT_BATCH_PATH,
        database_name='database_bioh2_us_scale_sweep'):
    """Create the GCAM configuration that executes the scale-sweep batch."""
    template_path = Path(template_path)
    output_path = Path(output_path)
    batch_path = Path(batch_path)
    text = template_path.read_text(encoding='utf-8')
    text, n_batch = re.subn(
        r'(<Value name="BatchFileName">)[^<]+(</Value>)',
        rf'\g<1>{batch_path.name}\g<2>',
        text,
        count=1,
    )
    text, n_database = re.subn(
        r'(<Value write-output="1" append-scenario-name="0" '
        r'name="xmldb-location">)\.\./output/[^<]+(</Value>)',
        rf'\g<1>../output/{database_name}\g<2>',
        text,
        count=1,
    )
    if n_batch != 1 or n_database != 1:
        raise ValueError(
            f'Could not update batch and database paths in {template_path}.')
    output_path.write_text(text, encoding='utf-8')
    ET.parse(output_path)
    return output_path


def write_scale_sweep_launcher(
        *, template_path=DEFAULT_LAUNCHER_TEMPLATE,
        output_path=DEFAULT_LAUNCHER_PATH,
        configuration_path=DEFAULT_CONFIGURATION_PATH,
        database_name='database_bioh2_us_scale_sweep'):
    """Create a double-clickable Windows launcher for the GCAM scale sweep."""
    template_path = Path(template_path)
    output_path = Path(output_path)
    configuration_path = Path(configuration_path)
    text = template_path.read_text(encoding='utf-8')
    text = text.replace(
        'Running six US-focused BioSTEAM-GCAM scenarios...',
        'Running US BioSTEAM-GCAM representative plant-scale sweep...',
    )
    text = re.sub(
        r'echo Output database: \.\.\\output\\[^\r\n]+',
        lambda match: f'echo Output database: ..\\output\\{database_name}',
        text,
        count=1,
    )
    text, n_config = re.subn(
        r'gcam\.exe -C [^\r\n]+',
        f'gcam.exe -C {configuration_path.name}',
        text,
        count=1,
    )
    text = text.replace(
        'All requested scenarios finished.',
        'All plant-scale scenarios finished.',
    )
    if n_config != 1:
        raise ValueError(f'Could not update GCAM command in {template_path}.')
    output_path.write_text(text, encoding='utf-8')
    return output_path
