"""Year-specific, attributional well-to-gate accounting for bio-H2.

The foreground inventory comes from BioSTEAM. Upstream factors are supplied
separately, so a future plant design is never confused with a future supply
chain. This is a research calculation, not a 45V eligibility determination.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite

from ._lca import (
    GREET45VH2_BIOMASS_UPSTREAM_CI,
    GREET45VH2_ELECTRICITY_CI,
    GREET45VH2_NG_UPSTREAM_CI,
)


@dataclass(frozen=True)
class BackgroundFactors:
    biomass_kg_co2e_per_mmbtu: float
    natural_gas_kg_co2e_per_mmbtu: float
    electricity_kg_co2e_per_kwh: float
    source: str
    status: str

    def __post_init__(self):
        for name in (
            'biomass_kg_co2e_per_mmbtu',
            'natural_gas_kg_co2e_per_mmbtu',
            'electricity_kg_co2e_per_kwh',
        ):
            value = getattr(self, name)
            if value is None or not isinstance(value, (int, float)):
                raise ValueError(f'{name} requires a numeric sourced value')
            if not isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not self.source.strip() or not self.status.strip():
            raise ValueError('Background factors require source and status')
        if self.status == 'missing' or self.source.startswith('REQUIRED:'):
            raise ValueError('Background factor provenance is incomplete')


def held_2025_background(region='U.S. Total'):
    """Explicit constant-background comparator, not a future projection."""
    return BackgroundFactors(
        GREET45VH2_BIOMASS_UPSTREAM_CI,
        GREET45VH2_NG_UPSTREAM_CI,
        GREET45VH2_ELECTRICITY_CI[region],
        '45VH2-GREET Rev. December 2025; biorefinery._lca constants',
        'held_2025_background',
    )


def inventory_from_metric_values(values, *, reference_background):
    """Extract physical intensities and direct emissions per kg pure H2.

    `values` maps BioSTEAM metric names in the ``LCA - 45VH2-GREET`` group
    to their values. The reference factors must be the factors used when those
    metric values were simulated. No downstream background credit is implied.
    """
    biomass = values['Corn stover upstream'] / reference_background.biomass_kg_co2e_per_mmbtu
    natural_gas = values['Natural gas upstream'] / reference_background.natural_gas_kg_co2e_per_mmbtu
    electricity = values['Net purchased electricity at 300 psia']
    direct = values['Direct facility emissions']
    capture = -values['Secure CO2 sequestration credit']
    inventory = {
        'biomass_mmbtu_per_kg_h2': biomass,
        'natural_gas_mmbtu_per_kg_h2': natural_gas,
        'grid_kwh_per_kg_h2': electricity,
        'direct_kg_co2e_per_kg_h2': direct,
        'stored_co2_kg_per_kg_h2': capture,
    }
    if any(not isfinite(v) or v < -1e-9 for v in inventory.values()):
        raise ValueError(f'Invalid BioSTEAM inventory: {inventory}')
    reconstructed = characterize(inventory, reference_background)['total_kg_co2e_per_kg_h2']
    reported = values['Well-to-gate carbon intensity']
    if not isclose(reconstructed, reported, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(
            f'LCA decomposition does not reconcile: {reconstructed} vs {reported}'
        )
    return inventory


def characterize(inventory, background):
    """Characterize a BioSTEAM inventory with one operating-year background."""
    components = {
        'biomass_upstream_kg_co2e_per_kg_h2': (
            inventory['biomass_mmbtu_per_kg_h2'] * background.biomass_kg_co2e_per_mmbtu
        ),
        'natural_gas_upstream_kg_co2e_per_kg_h2': (
            inventory['natural_gas_mmbtu_per_kg_h2'] * background.natural_gas_kg_co2e_per_mmbtu
        ),
        'grid_kg_co2e_per_kg_h2': (
            inventory['grid_kwh_per_kg_h2'] * background.electricity_kg_co2e_per_kwh
        ),
        'direct_kg_co2e_per_kg_h2': inventory['direct_kg_co2e_per_kg_h2'],
        'storage_credit_kg_co2e_per_kg_h2': -inventory['stored_co2_kg_per_kg_h2'],
    }
    components['total_kg_co2e_per_kg_h2'] = sum(components.values())
    return components


def research_credit_tier(ci):
    """Existing project 45V-style prevailing-wage tier, USD/kg H2."""
    if not isfinite(ci):
        raise ValueError('CI must be finite')
    if ci > 4.0:
        return 0.0
    if ci >= 2.5:
        return 0.60
    if ci >= 1.5:
        return 0.75
    if ci >= 0.45:
        return 1.00
    return 3.00
