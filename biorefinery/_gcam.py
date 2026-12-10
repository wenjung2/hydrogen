"""Validated BioSTEAM uncertainty-output to GCAM XML transfer.

The exporter deliberately stops at writing a GCAM add-on XML file. It does
not launch GCAM; GCAM scenarios remain separate, reproducible model runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET

import pandas as pd

__all__ = (
    'GCAM_1975_USD_PER_2016_USD',
    'GCAM_MODEL_YEARS',
    'extract_gcam_quantile',
    'load_biosteam_raw_results',
    'write_gcam_addon_xml',
    'export_static_gcam_xml',
    'export_trajectory_gcam_xml',
    'default_gcam_addon_path',
)


# 2016-to-1975 currency-year ratio used by the project's existing GCAM add-ons
# (7.339085525 2016 USD/GJ = 2.00022343 1975 USD/GJ). GCAM technology
# ``input-cost`` is expressed in 1975 USD/GJ; see references/TEA_cost_basis.md.
GCAM_1975_USD_PER_2016_USD = 0.272543959759891
GCAM_MODEL_YEARS = tuple(range(2025, 2101, 5))
# Legacy uncertainty workbooks predate carbon-coefficient metrics. Their feed
# composition is fixed by U101 and their natural-gas inputs are pure CH4.
# Prefer the measured metrics in newly generated workbooks.
NOMINAL_BIOMASS_C_KG_PER_GJ = 28.241319335846313
NOMINAL_NATURAL_GAS_C_KG_PER_GJ = 14.965728568797582

_GCAM_ADDON_DIRECTORY = Path(
    r'C:\GCAM\gcam-v8.2-Windows-Release-Package\input\gcamdata\add_ons'
)

_METRIC_PREFIXES = {
    'regional_biomass': 'regional biomass coefficient',
    'regional_natural_gas': 'regional natural gas coefficient',
    'electricity': 'elect td ind coefficient',
    'water_withdrawal': 'water td ind w coefficient',
    'water_consumption': 'water td ind c coefficient',
    'remove_fraction': 'standard-capture-component remove-fraction',
    'nonenergy_2016': (
        'non-energy input cost excluding energy, water, and co2 t&s'
    ),
}
_CARBON_METRIC_PREFIXES = {
    'biomass_co2_coef': 'regional biomass co2 coefficient',
    'natural_gas_co2_coef': 'regional natural gas co2 coefficient',
    'fuel_input_carbon': 'fuel input carbon intensity',
    'stored_carbon': 'stored carbon intensity',
}


def _normalize(value):
    text = str(value).strip().casefold().replace('₂', '2')
    text = re.sub(r'\s+', ' ', text)
    return text


def _metric_label(column):
    if isinstance(column, tuple):
        return str(column[-1])
    return str(column)


def _interface_columns(table):
    columns = table.columns
    if isinstance(columns, pd.MultiIndex):
        selected = [
            column for column in columns
            if _normalize(column[0]) == 'gcam interface'
        ]
    else:
        selected = list(columns)
    if not selected:
        raise ValueError("No 'GCAM interface' columns were found.")
    return selected


def _find_metric_columns(table):
    interface_columns = _interface_columns(table)
    found = {}
    for key, prefix in _METRIC_PREFIXES.items():
        matches = [
            column for column in interface_columns
            if _normalize(_metric_label(column)).startswith(prefix)
        ]
        if len(matches) != 1:
            raise ValueError(
                f'Expected one GCAM metric beginning with {prefix!r}; '
                f'found {len(matches)}.'
            )
        found[key] = matches[0]
    return found


def _find_carbon_metric_columns(table):
    interface_columns = _interface_columns(table)
    found = {}
    for key, prefix in _CARBON_METRIC_PREFIXES.items():
        matches = [
            column for column in interface_columns
            if _normalize(_metric_label(column)).startswith(prefix)
        ]
        if len(matches) > 1:
            raise ValueError(f'Duplicate GCAM carbon metric: {prefix!r}.')
        if matches:
            found[key] = matches[0]
    if found and len(found) != len(_CARBON_METRIC_PREFIXES):
        raise ValueError('GCAM carbon metrics must be present as a complete set.')
    return found


def _validate_parameters(values, *, ccs):
    for key, value in values.items():
        if key == 'carbon_basis':
            continue
        if not math.isfinite(float(value)):
            raise ValueError(f'GCAM parameter {key!r} is not finite: {value!r}.')
        if float(value) < 0.0:
            raise ValueError(f'GCAM parameter {key!r} cannot be negative.')
    remove_fraction = float(values['remove_fraction'])
    if remove_fraction > 1.0:
        raise ValueError('GCAM remove fraction must be between zero and one.')
    if not ccs and remove_fraction > 1e-12:
        raise ValueError(
            'A non-CCS technology cannot have a positive remove fraction.'
        )
    if values['water_consumption'] > values['water_withdrawal'] + 1e-12:
        raise ValueError('Water consumption cannot exceed water withdrawal.')
    for key in ('biomass_co2_coef', 'natural_gas_co2_coef'):
        if float(values[key]) <= 0.0:
            raise ValueError(f'{key} must be positive.')
    fuel_carbon = (
        float(values['regional_biomass']) * float(values['biomass_co2_coef'])
        + float(values['regional_natural_gas'])
        * float(values['natural_gas_co2_coef'])
    )
    if 'stored_carbon' in values:
        stored = float(values['stored_carbon'])
        if stored > fuel_carbon + 1e-8:
            raise ValueError('Stored carbon exceeds modeled fuel-input carbon.')
        if abs(stored - float(values['remove_fraction']) * fuel_carbon) > 1e-8:
            raise ValueError('Capture fraction does not match stored carbon.')


def extract_gcam_quantile(table, quantile=0.50, *, ccs=False):
    """Return GCAM-native parameters from a BioSTEAM uncertainty table.

    The quantile is calculated only after rows with any required GCAM value
    missing are removed, so every transferred metric uses the same population
    of successful simulations. Cost is converted from 2016 to 1975 USD/GJ H2.
    """
    quantile = float(quantile)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError('quantile must be between zero and one.')
    columns = _find_metric_columns(table)
    carbon_columns = _find_carbon_metric_columns(table)
    selected = list(columns.values()) + list(carbon_columns.values())
    required = table.loc[:, selected].apply(
        pd.to_numeric, errors='coerce'
    )
    if carbon_columns:
        gas_carbon_column = carbon_columns['natural_gas_co2_coef']
        required[gas_carbon_column] = required[gas_carbon_column].astype(float)
        required.loc[
            required[columns['regional_natural_gas']] == 0.0,
            gas_carbon_column,
        ] = NOMINAL_NATURAL_GAS_C_KG_PER_GJ
    valid = required.dropna(axis=0, how='any')
    if valid.empty:
        raise ValueError('No complete successful BioSTEAM simulations remain.')
    q = valid.quantile(quantile)
    values = {key: float(q[column]) for key, column in columns.items()}
    if carbon_columns:
        values.update({
            key: float(q[column]) for key, column in carbon_columns.items()
        })
        # Zero-use rows may carry zero as a placeholder for an undefined
        # composition. Do not let those rows bias the measured gas factor.
        gas_used = valid[columns['regional_natural_gas']] > 0.0
        values['natural_gas_co2_coef'] = (
            float(valid.loc[gas_used, carbon_columns['natural_gas_co2_coef']].quantile(quantile))
            if gas_used.any() and values['regional_natural_gas'] > 0.0
            else NOMINAL_NATURAL_GAS_C_KG_PER_GJ
        )
        values['carbon_basis'] = 'measured BioSTEAM stream carbon'
        fuel_carbon = (
            values['regional_biomass'] * values['biomass_co2_coef']
            + values['regional_natural_gas'] * values['natural_gas_co2_coef']
        )
        values['remove_fraction'] = (
            values['stored_carbon'] / fuel_carbon if fuel_carbon > 0 else 0.0
        )
    else:
        values['biomass_co2_coef'] = NOMINAL_BIOMASS_C_KG_PER_GJ
        values['natural_gas_co2_coef'] = NOMINAL_NATURAL_GAS_C_KG_PER_GJ
        values['carbon_basis'] = 'legacy nominal fixed feed composition and CH4'
    values['nonenergy_1975'] = (
        values['nonenergy_2016'] * GCAM_1975_USD_PER_2016_USD
    )
    values['quantile'] = quantile
    values['valid_samples'] = int(len(valid))
    values['total_samples'] = int(len(table))
    _validate_parameters(values, ccs=ccs)
    return values


def load_biosteam_raw_results(path):
    """Load the ``Raw data`` sheet written by ``model.run_model``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_excel(
        path,
        sheet_name='Raw data',
        header=[0, 1],
        index_col=0,
    )


def _format_number(value):
    value = float(value)
    if abs(value) < 5e-15:
        return '0'
    return format(value, '.12g')


def _add_energy_input(period, name, value, *, co2_coef=None):
    energy_input = ET.SubElement(period, 'minicam-energy-input', {'name': name})
    ET.SubElement(energy_input, 'coefficient').text = _format_number(value)
    if co2_coef is not None:
        ET.SubElement(energy_input, 'co2-coef').text = _format_number(co2_coef)


def _sanitize_comment(text):
    return str(text).replace('--', '—').strip()


def _default_ccs_share_weight(year):
    """Return GCAM's default phase-in for biomass-to-H2 CCS availability."""
    if year == 2025:
        return 0.0
    if year == 2030:
        return 0.5
    return 1.0


def write_gcam_addon_xml(
        trajectory: Mapping[int, Mapping[str, float]], output_path, *,
        ccs=False, source='BioSTEAM uncertainty analysis', region='USA',
        supplysector='H2 central production', subsector='biomass',
        storage_market='carbon-storage'):
    """Write a GCAM add-on XML from year-indexed GCAM-native parameters."""
    if not trajectory:
        raise ValueError('trajectory cannot be empty.')
    normalized = {}
    for year, values in trajectory.items():
        year = int(year)
        if year not in GCAM_MODEL_YEARS:
            raise ValueError(f'{year} is not a supported GCAM model year.')
        values = dict(values)
        if float(values['regional_natural_gas']) == 0.0:
            values['natural_gas_co2_coef'] = NOMINAL_NATURAL_GAS_C_KG_PER_GJ
        _validate_parameters(values, ccs=ccs)
        normalized[year] = values

    technology = 'biomass to H2 CCS' if ccs else 'biomass to H2'
    root = ET.Element('scenario')
    availability_note = (
        ' Default GCAM CCS availability is retained: share-weight 0 in 2025, '
        '0.5 in 2030, and 1 from 2035 onward.'
        if ccs else ''
    )
    root.append(ET.Comment(_sanitize_comment(
        f'Automatically transferred from {source}. '
        'Physical coefficients use H2 LHV output; input-cost is 1975 USD/GJ H2. '
        'Biomass, natural gas, water, and electricity are excluded from '
        'non-energy input-cost to avoid GCAM double counting. CO2 transport '
        'and storage is represented by the GCAM carbon-storage market.'
        f'{availability_note}'
    )))
    world = ET.SubElement(root, 'world')
    region_node = ET.SubElement(world, 'region', {'name': region})
    sector = ET.SubElement(region_node, 'supplysector', {'name': supplysector})
    subsector_node = ET.SubElement(sector, 'subsector', {'name': subsector})
    stub = ET.SubElement(subsector_node, 'stub-technology', {'name': technology})

    for year in sorted(normalized):
        values = normalized[year]
        period = ET.SubElement(stub, 'period', {'year': str(year)})
        _add_energy_input(
            period, 'regional biomass', values['regional_biomass'],
            co2_coef=values['biomass_co2_coef'],
        )
        _add_energy_input(period, 'elect_td_ind', values['electricity'])
        _add_energy_input(
            period, 'regional natural gas', values['regional_natural_gas'],
            co2_coef=values['natural_gas_co2_coef'],
        )
        _add_energy_input(period, 'water_td_ind_W', values['water_withdrawal'])
        _add_energy_input(period, 'water_td_ind_C', values['water_consumption'])
        nonenergy = ET.SubElement(
            period, 'tracking-non-energy-input', {'name': 'non-energy'}
        )
        ET.SubElement(nonenergy, 'input-cost').text = _format_number(
            values['nonenergy_1975']
        )
        if ccs:
            ET.SubElement(period, 'share-weight').text = _format_number(
                _default_ccs_share_weight(year)
            )
            capture = ET.SubElement(period, 'standard-capture-component')
            ET.SubElement(capture, 'remove-fraction').text = _format_number(
                values['remove_fraction']
            )
            ET.SubElement(capture, 'storage-market').text = storage_market

    tree = ET.ElementTree(root)
    ET.indent(tree, space='  ')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + '.tmp')
    tree.write(temporary, encoding='utf-8', xml_declaration=True)
    ET.parse(temporary)  # Refuse to replace the target with malformed XML.
    if output_path.exists():
        shutil.copy2(
            output_path,
            output_path.with_suffix(output_path.suffix + '.bak'),
        )
    temporary.replace(output_path)
    return output_path


def default_gcam_addon_path(*, ccs=False, improving=False, gcam_root=None):
    """Return the conventional destination in the configured GCAM package."""
    if gcam_root is None:
        gcam_root = os.environ.get('GCAM_ROOT')
    if gcam_root:
        addon_directory = (
            Path(gcam_root) / 'input' / 'gcamdata' / 'add_ons'
        )
    else:
        addon_directory = _GCAM_ADDON_DIRECTORY
    if ccs:
        filename = (
            'biosteam_bioh2_ccs_improving.xml' if improving
            else 'biosteam_bioh2_ccs_current_static.xml'
        )
    else:
        filename = (
            'biosteam_bioh2_improving.xml' if improving
            else 'biosteam_bioh2_p50.xml'
        )
    return addon_directory / filename


def export_static_gcam_xml(
        source, output_path=None, *, ccs=False, quantile=0.50,
        years: Sequence[int] = GCAM_MODEL_YEARS):
    """Export one BioSTEAM P50 technology and hold it static by GCAM year."""
    if isinstance(source, (str, os.PathLike, Path)):
        table = load_biosteam_raw_results(source)
        source_label = str(Path(source).resolve())
    elif hasattr(source, 'table'):
        table = source.table
        source_label = 'in-memory BioSTEAM model.table'
    else:
        table = source
        source_label = 'in-memory BioSTEAM uncertainty table'
    values = extract_gcam_quantile(table, quantile, ccs=ccs)
    trajectory = {int(year): dict(values) for year in years}
    if output_path is None:
        output_path = default_gcam_addon_path(ccs=ccs, improving=False)
    return write_gcam_addon_xml(
        trajectory, output_path, ccs=ccs,
        source=(
            f'{source_label}; P{100.0 * quantile:g}; '
            f'{values["valid_samples"]}/{values["total_samples"]} valid samples'
        ),
    )


def export_trajectory_gcam_xml(
        sources_by_year: Mapping[int, object], output_path=None, *,
        ccs=False, quantile=0.50):
    """Export independently evaluated BioSTEAM P50 vintages to one GCAM XML."""
    trajectory = {}
    provenance = []
    for year, source in sorted(sources_by_year.items()):
        if isinstance(source, (str, os.PathLike, Path)):
            table = load_biosteam_raw_results(source)
            label = str(Path(source).resolve())
        elif hasattr(source, 'table'):
            table = source.table
            label = f'in-memory BioSTEAM model for {year}'
        else:
            table = source
            label = f'in-memory BioSTEAM table for {year}'
        values = extract_gcam_quantile(table, quantile, ccs=ccs)
        trajectory[int(year)] = values
        provenance.append(
            f'{year}: {label} '
            f'({values["valid_samples"]}/{values["total_samples"]} valid)'
        )
    if output_path is None:
        output_path = default_gcam_addon_path(ccs=ccs, improving=True)
    return write_gcam_addon_xml(
        trajectory, output_path, ccs=ccs,
        source=f'P{100.0 * quantile:g}; ' + '; '.join(provenance),
    )
