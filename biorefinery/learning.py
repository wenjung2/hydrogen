"""Component-level cost learning utilities for the BioH2 process.

The functions in this module are deliberately independent of BioSTEAM.  A
deterministic BioSTEAM run supplies the baseline component costs; this module
then applies one-factor experience curves without changing process yields,
energy use, or commodity prices.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Iterable, Mapping

import pandas as pd


COMPONENT_ORDER = (
    "biomass handling and drying",
    "gasification and reforming",
    "air separation",
    "syngas cleanup and conditioning",
    "shift conversion",
    "PSA and H2 compression",
    "power and steam generation",
    "CO2 capture",
    "CO2 compression",
    "other facilities and balance of plant",
)


@dataclass(frozen=True)
class LearningRate:
    """Fractional cost reduction after each doubling of cumulative capacity."""

    capital: float
    fixed_om: float = 0.0


# Ranges reproduce Wu, Zhai and Holubnyak (2024), Table 2, for the coal-
# gasification-with-CCS analogues.  Biomass handling inherits the gasification
# block and shift conversion inherits syngas cleanup (Supplementary Table 4).
DEFAULT_LEARNING_RATES: dict[str, dict[str, LearningRate]] = {
    "low": {
        "biomass handling and drying": LearningRate(0.07, 0.05),
        "gasification and reforming": LearningRate(0.07, 0.05),
        "air separation": LearningRate(0.05, 0.00),
        "syngas cleanup and conditioning": LearningRate(0.05, 0.05),
        "shift conversion": LearningRate(0.05, 0.05),
        "PSA and H2 compression": LearningRate(0.05, 0.00),
        "power and steam generation": LearningRate(0.03, 0.00),
        "CO2 capture": LearningRate(0.06, 0.10),
        "CO2 compression": LearningRate(0.00),
        "other facilities and balance of plant": LearningRate(0.00),
    },
    "central": {
        "biomass handling and drying": LearningRate(0.14, 0.12),
        "gasification and reforming": LearningRate(0.14, 0.12),
        "air separation": LearningRate(0.10, 0.05),
        "syngas cleanup and conditioning": LearningRate(0.10, 0.10),
        "shift conversion": LearningRate(0.10, 0.10),
        "PSA and H2 compression": LearningRate(0.11, 0.00),
        "power and steam generation": LearningRate(0.05, 0.00),
        "CO2 capture": LearningRate(0.11, 0.22),
        "CO2 compression": LearningRate(0.00, 0.00),
        "other facilities and balance of plant": LearningRate(0.00),
    },
    "high": {
        "biomass handling and drying": LearningRate(0.21, 0.20),
        "gasification and reforming": LearningRate(0.21, 0.20),
        "air separation": LearningRate(0.15, 0.10),
        "syngas cleanup and conditioning": LearningRate(0.10, 0.10),
        "shift conversion": LearningRate(0.10, 0.10),
        "PSA and H2 compression": LearningRate(0.17, 0.00),
        "power and steam generation": LearningRate(0.09, 0.00),
        "CO2 capture": LearningRate(0.17, 0.30),
        "CO2 compression": LearningRate(0.10, 0.10),
        "other facilities and balance of plant": LearningRate(0.00),
    },
}


# Initial global experience bases from Wu, Zhai and Holubnyak (2024), Table 2.
# BioH2 components not separated in their coal-gasification plant inherit the
# closest subsystem analogue.  Balance-of-plant is held constant.
DEFAULT_INITIAL_CAPACITY_GWTH = {
    "biomass handling and drying": 173.0,       # Gasification block analogue
    "gasification and reforming": 173.0,
    "air separation": 125.0,
    "syngas cleanup and conditioning": 173.0,
    "shift conversion": 173.0,                 # Syngas-cleanup analogue
    "PSA and H2 compression": 411.0,
    "power and steam generation": 600.0,
    "CO2 capture": 0.9,
    "CO2 compression": 25.0,
    "other facilities and balance of plant": float("inf"),
}

H2_HHV_GJ_PER_KG = 39.41 * 0.0036
BIOH2_CAPACITY_FACTOR = 330.0 / 365.0
SECONDS_PER_YEAR = 365.0 * 24.0 * 60.0 * 60.0


def learning_exponent(learning_rate: float) -> float:
    """Return ``b`` in ``C/C0 = (K/K0)**b``."""
    learning_rate = float(learning_rate)
    if not 0.0 <= learning_rate < 1.0:
        raise ValueError("learning_rate must be in [0, 1)")
    return log(1.0 - learning_rate) / log(2.0)


def learning_multiplier(
    cumulative_capacity: float,
    reference_capacity: float,
    learning_rate: float,
) -> float:
    """Return cost relative to the reference state for a capacity level."""
    cumulative_capacity = float(cumulative_capacity)
    reference_capacity = float(reference_capacity)
    if cumulative_capacity <= 0.0 or reference_capacity <= 0.0:
        raise ValueError("capacities must be positive")
    return (cumulative_capacity / reference_capacity) ** learning_exponent(
        learning_rate
    )


def h2_capacity_mt_per_year_to_gwth(
    capacity_mt_per_year: float,
    h2_hhv_gj_per_kg: float = H2_HHV_GJ_PER_KG,
    capacity_factor: float = BIOH2_CAPACITY_FACTOR,
) -> float:
    """Convert annual H2 output capacity to equivalent HHV thermal GW."""
    capacity_mt_per_year = float(capacity_mt_per_year)
    if capacity_mt_per_year < 0.0:
        raise ValueError("capacity_mt_per_year cannot be negative")
    if not 0.0 < capacity_factor <= 1.0:
        raise ValueError("capacity_factor must be in (0, 1]")
    return (
        capacity_mt_per_year * 1e9 * h2_hhv_gj_per_kg
        / (SECONDS_PER_YEAR * capacity_factor)
    )


def validate_learning_rates(
    rates: Mapping[str, Mapping[str, LearningRate]],
) -> None:
    """Validate that every case defines every component exactly once."""
    expected = set(COMPONENT_ORDER)
    for case, case_rates in rates.items():
        missing = expected - set(case_rates)
        extra = set(case_rates) - expected
        if missing or extra:
            raise ValueError(
                f"invalid component mapping for {case!r}; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        for component, rate in case_rates.items():
            learning_exponent(rate.capital)
            learning_exponent(rate.fixed_om)


def learning_adjusted_costs(
    component_costs: pd.DataFrame,
    additional_capacity_mt_per_year_by_component: Mapping[str, float],
    learning_case: str,
    baseline_msp_usd_per_kg: float,
    baseline_nonenergy_usd_per_gj: float,
    h2_lhv_gj_per_kg: float,
    rates: Mapping[str, Mapping[str, LearningRate]] = DEFAULT_LEARNING_RATES,
    initial_capacity_gwth: Mapping[str, float] = DEFAULT_INITIAL_CAPACITY_GWTH,
) -> dict[str, float]:
    """Evaluate costs for component-specific deployment experience.

    This supports lagged GCAM coupling: shared conversion components can learn
    from total bio-H2 deployment while capture-specific components learn only
    from deployment of the CCS pathway.
    """
    validate_learning_rates(rates)
    if learning_case not in rates:
        raise ValueError(f"unknown learning case: {learning_case!r}")
    if set(additional_capacity_mt_per_year_by_component) != set(COMPONENT_ORDER):
        raise ValueError("deployment mapping must define every component")
    if set(initial_capacity_gwth) != set(COMPONENT_ORDER):
        raise ValueError("initial_capacity_gwth must define every component")

    baseline_capital_msp = component_costs[
        "allocated_capital_msp_usd_per_kg"
    ].sum()
    baseline_fom_msp = component_costs[
        "allocated_fixed_om_msp_usd_per_kg"
    ].sum()
    learned_capital_msp = 0.0
    learned_fom_msp = 0.0
    for row in component_costs.to_dict("records"):
        component = row["component"]
        deployment_gwth = h2_capacity_mt_per_year_to_gwth(
            additional_capacity_mt_per_year_by_component[component]
        )
        initial_gwth = float(initial_capacity_gwth[component])
        experience_ratio = (
            1.0 if initial_gwth == float("inf")
            else (initial_gwth + deployment_gwth) / initial_gwth
        )
        rate = rates[learning_case][component]
        learned_capital_msp += (
            row["allocated_capital_msp_usd_per_kg"]
            * experience_ratio ** learning_exponent(rate.capital)
        )
        learned_fom_msp += (
            row["allocated_fixed_om_msp_usd_per_kg"]
            * experience_ratio ** learning_exponent(rate.fixed_om)
        )
    delta_msp = (
        learned_capital_msp + learned_fom_msp
        - baseline_capital_msp - baseline_fom_msp
    )
    return {
        "capital_msp_usd_per_kg": learned_capital_msp,
        "fixed_om_msp_usd_per_kg": learned_fom_msp,
        "learning_adjusted_msp_usd_per_kg": baseline_msp_usd_per_kg + delta_msp,
        "learning_adjusted_nonenergy_2016_usd_per_gj_h2": max(
            0.0, baseline_nonenergy_usd_per_gj + delta_msp / h2_lhv_gj_per_kg
        ),
        "nonenergy_cost_multiplier": max(
            0.0,
            (baseline_nonenergy_usd_per_gj + delta_msp / h2_lhv_gj_per_kg)
            / baseline_nonenergy_usd_per_gj,
        ),
    }


def build_learning_tables(
    component_costs: pd.DataFrame,
    additional_capacities_mt_per_year: Iterable[float],
    baseline_msp_usd_per_kg: float,
    baseline_nonenergy_usd_per_gj: float,
    h2_lhv_gj_per_kg: float,
    rates: Mapping[str, Mapping[str, LearningRate]] = DEFAULT_LEARNING_RATES,
    initial_capacity_gwth: Mapping[str, float] = DEFAULT_INITIAL_CAPACITY_GWTH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return component-level and plant-level deterministic learning curves.

    Capital-related and fixed-O&M MSP contributions must already be allocated
    among components in ``component_costs``.  All other plant costs are held at
    their deterministic baseline values.
    """
    validate_learning_rates(rates)
    required = {
        "component",
        "installed_cost_2016_musd",
        "allocated_fixed_om_2016_musd_per_year",
        "allocated_capital_msp_usd_per_kg",
        "allocated_fixed_om_msp_usd_per_kg",
    }
    missing = required - set(component_costs.columns)
    if missing:
        raise ValueError(f"component_costs is missing columns: {sorted(missing)}")
    if set(component_costs["component"]) != set(COMPONENT_ORDER):
        raise ValueError("component_costs must contain each defined component once")
    if h2_lhv_gj_per_kg <= 0.0:
        raise ValueError("h2_lhv_gj_per_kg must be positive")

    if set(initial_capacity_gwth) != set(COMPONENT_ORDER):
        raise ValueError("initial_capacity_gwth must define every component")
    capacities = [float(i) for i in additional_capacities_mt_per_year]
    if not capacities or any(i < 0.0 for i in capacities):
        raise ValueError(
            "additional_capacities_mt_per_year must contain non-negative values"
        )

    component_rows = []
    plant_rows = []
    for case, case_rates in rates.items():
        for capacity in capacities:
            additional_capacity_gwth = h2_capacity_mt_per_year_to_gwth(capacity)
            learned_capital_msp = 0.0
            learned_fom_msp = 0.0
            for row in component_costs.to_dict("records"):
                component = row["component"]
                rate = case_rates[component]
                initial_gwth = float(initial_capacity_gwth[component])
                if initial_gwth == float("inf"):
                    experience_ratio = 1.0
                elif initial_gwth <= 0.0:
                    raise ValueError(
                        f"initial capacity for {component!r} must be positive"
                    )
                else:
                    experience_ratio = (
                        initial_gwth + additional_capacity_gwth
                    ) / initial_gwth
                capital_multiplier = experience_ratio ** learning_exponent(
                    rate.capital
                )
                fixed_om_multiplier = experience_ratio ** learning_exponent(
                    rate.fixed_om
                )
                capital_msp = (
                    row["allocated_capital_msp_usd_per_kg"]
                    * capital_multiplier
                )
                fixed_om_msp = (
                    row["allocated_fixed_om_msp_usd_per_kg"]
                    * fixed_om_multiplier
                )
                learned_capital_msp += capital_msp
                learned_fom_msp += fixed_om_msp
                component_rows.append({
                    "learning_case": case,
                    "additional_bioh2_capacity_mt_per_year": capacity,
                    "additional_capacity_gwth_hhv": additional_capacity_gwth,
                    "component": component,
                    "initial_global_component_capacity_gwth": initial_gwth,
                    "component_experience_ratio": experience_ratio,
                    "capital_learning_rate": rate.capital,
                    "fixed_om_learning_rate": rate.fixed_om,
                    "capital_cost_multiplier": capital_multiplier,
                    "fixed_om_cost_multiplier": fixed_om_multiplier,
                    "learned_installed_cost_2016_musd": (
                        row["installed_cost_2016_musd"] * capital_multiplier
                    ),
                    "learned_fixed_om_2016_musd_per_year": (
                        row["allocated_fixed_om_2016_musd_per_year"]
                        * fixed_om_multiplier
                    ),
                    "learned_capital_msp_usd_per_kg": capital_msp,
                    "learned_fixed_om_msp_usd_per_kg": fixed_om_msp,
                })

            baseline_capital_msp = component_costs[
                "allocated_capital_msp_usd_per_kg"
            ].sum()
            baseline_fom_msp = component_costs[
                "allocated_fixed_om_msp_usd_per_kg"
            ].sum()
            delta_msp = (
                learned_capital_msp
                + learned_fom_msp
                - baseline_capital_msp
                - baseline_fom_msp
            )
            plant_rows.append({
                "learning_case": case,
                "additional_bioh2_capacity_mt_per_year": capacity,
                "additional_capacity_gwth_hhv": additional_capacity_gwth,
                "co2_capture_number_of_doublings": log(
                    (initial_capacity_gwth["CO2 capture"]
                     + additional_capacity_gwth)
                    / initial_capacity_gwth["CO2 capture"],
                    2,
                ),
                "capital_msp_usd_per_kg": learned_capital_msp,
                "fixed_om_msp_usd_per_kg": learned_fom_msp,
                "learning_adjusted_msp_usd_per_kg": (
                    baseline_msp_usd_per_kg + delta_msp
                ),
                "learning_adjusted_nonenergy_2016_usd_per_gj_h2": max(
                    0.0,
                    baseline_nonenergy_usd_per_gj
                    + delta_msp / h2_lhv_gj_per_kg,
                ),
            })
    return pd.DataFrame(component_rows), pd.DataFrame(plant_rows)
