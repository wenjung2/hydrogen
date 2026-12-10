# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 09:31:08 2025

@author: IGB
"""

import csv
import os
from math import ceil, isfinite, log

from biorefineries.lca.lca import LCA


# Exact GHG factors cached in the official 45VH2-GREET (Rev. December 2025)
# package. Fuel factors are upstream-only; direct fossil carbon is closed with
# the process carbon balance below. The grid factors include generation and
# upstream fuel supply and are reported by the model in kg CO2e/kWh.
# Model and methodology:
# https://www.energy.gov/cmei/greet
# https://www.energy.gov/sites/default/files/2025-12/45vh2-greet-manual_december-2025.pdf
GREET45VH2_ELECTRICITY_CI = {
    'California': 0.2324114240611962,
    'Delta': 0.4381295598698261,
    'Florida': 0.4343736147603140,
    'Mid-Atlantic': 0.4064238073565291,
    'Midwest': 0.5791785722862096,
    'Mountain': 0.6222672612977672,
    'New England': 0.3095160320511670,
    'New York': 0.2757079047387825,
    'Northwest': 0.1597742976118004,
    'Plains': 0.4636441512274750,
    'Southeast': 0.3722073840910009,
    'Southwest': 0.3926609156419782,
    'Texas': 0.3954524719207134,
    'Alaska': 0.5664097893881922,
    'Hawaii': 0.7600677073295805,
    'U.S. Total': 0.4108054053321697,
}

GREET45VH2_BIOMASS_UPSTREAM_CI = 1.9878817700294185  # kg CO2e/MMBtu LHV
GREET45VH2_NG_UPSTREAM_CI = 9.402103355660294  # kg CO2e/MMBtu LHV

_KJ_PER_MMBTU = 1_055_055.85262
_PA_PER_PSIA = 6_894.757293168
_GREET_H2_REFERENCE_PRESSURE = 300.0 * _PA_PER_PSIA


class create_hydrogen_lca(LCA):
    
    GWP_key = 'GWP_100'
    
    def __init__(self, 
                 system,
                 CFs,
                 feedstock,  # Stream
                 input_biogenic_carbon_streams, # List of Stream objects
                 carbon_capture_stream,
                 feedstock_ID,
                 boiler, # Boiler facility unit object
                 main_product, # Stream
                 main_product_chemical_IDs, # List of String objects
                 by_products=[], # List of Stream objects
                 feedstock_mass_kind='wet', 
                 cooling_tower=None, 
                 chilled_water_processing_units=[],
                 has_turbogenerator=None, 
                 functional_unit='1 kg', # '1 kg', '1 metric ton', '1 MJ (by LHV)', '1 MJ (by HHV)'
                 add_EOL_GWP=True, # Boolean. Add end-of-life impacts of products (main and by-products) to total GWP.
                 **kwargs):
        
        complex_feeds = {feedstock_ID: (feedstock, feedstock_mass_kind)}
        
        LCA.__init__(self, 
                     system=system,
                     CFs=CFs,
                     input_biogenic_carbon_streams=input_biogenic_carbon_streams,
                     main_product=main_product, main_product_chemical_IDs=main_product_chemical_IDs,
                     by_products=by_products,
                     boiler=boiler,
                     complex_feeds=complex_feeds,
                     cooling_tower=cooling_tower,
                     chilled_water_processing_units=chilled_water_processing_units,
                     has_turbogenerator=has_turbogenerator,
                     functional_unit=functional_unit,
                     add_EOL_GWP=add_EOL_GWP,
                     **kwargs)
        
        self.feedstock_ID = feedstock_ID
        self.feedstock_mass_kind = feedstock_mass_kind
        self.carbon_capture_stream = carbon_capture_stream
        
    # 100-year global warming potential (GWP_100)
    
    @property
    def emissions(self):
        emissions = list(self.system.products)
        for i in self.products: 
            if i in emissions:
                emissions.remove(i)
        return emissions

    @property
    def material_GWP(self): 
        return self.get_material_impact(self.GWP_key)

    @property
    def material_GWP_breakdown(self):
        return self.get_material_impact_breakdown(self.GWP_key)
    
    @property
    def FGHTP_GWP(self):
        return self.get_complex_feed_impact_by_ID(self.GWP_key, self.feedstock_ID)/ self.functional_quantity_per_h
    
    @property
    def net_electricity_GWP(self): 
        return self.get_net_electricity_impact(self.GWP_key)
    
    @property
    def GWP(self): 
        return self.get_total_impact(self.GWP_key) - self.GWP_byproduct_credit_total() - self.GWP_carbon_capture_credit

    def GWP_byproduct_credit(self, index):
        if index >= len(self.by_products):
            raise IndexError(f"Index {index} is out of bounds for by-products list.")
        stream = self.by_products[index]
        try:
            GWP_value = self.CFs[self.GWP_key][stream.ID]
        except KeyError:
            raise ValueError(f"No GWP factor found for stream '{index}' in CFs for '{self.GWP_key}'.")
        credit = GWP_value * stream.get_total_flow('kg/hr') / self.functional_quantity_per_h
        return credit
    
    def GWP_byproduct_credit_total(self):
        return sum(self.GWP_byproduct_credit(i) for i in range(len(self.by_products)))
    
    @property
    def GWP_carbon_capture_credit(self):
        stream = self.carbon_capture_stream
        # Credit only CO2 physically delivered to the modeled storage product.
        # Using total carbon would incorrectly credit any CO/CH4 impurity as if
        # it had already been oxidized and securely stored as CO2.
        credit = float(stream.imass['CO2']) / self.functional_quantity_per_h
        return credit


class GREET45VH2LCA:
    """45VH2-GREET-aligned well-to-gate GHG accounting for biomass H2.

    This is a transparent BioSTEAM-side replication of the foreground
    accounting used by 45VH2-GREET (Rev. December 2025), not a replacement for
    the official macro-enabled workbook for a section 45V filing. It keeps the
    official biomass-gasification boundary: corn stover, natural gas, imported
    electricity, direct facility GHGs, purified H2, and securely sequestered
    CO2. Water, catalysts, cleaning chemicals, construction, end-of-life, and
    electricity-export credits are outside this method.
    """

    GWP_CH4 = 28.0
    GWP_N2O = 265.0

    def __init__(
            self, system, feedstock, main_product, carbon_capture_stream,
            natural_gas_streams=(), electricity_region='U.S. Total',
            electricity_CI=None, biomass_upstream_CI=None,
            natural_gas_upstream_CI=None, normalize_hydrogen_pressure=True,
            hydrogen_reference_pressure=_GREET_H2_REFERENCE_PRESSURE,
            hydrogen_compressibility=1.0):
        self.system = system
        self.feedstock = feedstock
        self.main_product = main_product
        self.carbon_capture_stream = carbon_capture_stream
        self.natural_gas_streams = tuple(natural_gas_streams)
        self.electricity_region = electricity_region
        self._electricity_CI = electricity_CI
        self.biomass_upstream_CI = (
            GREET45VH2_BIOMASS_UPSTREAM_CI
            if biomass_upstream_CI is None else float(biomass_upstream_CI)
        )
        self.natural_gas_upstream_CI = (
            GREET45VH2_NG_UPSTREAM_CI
            if natural_gas_upstream_CI is None
            else float(natural_gas_upstream_CI)
        )
        self.normalize_hydrogen_pressure = bool(normalize_hydrogen_pressure)
        self.hydrogen_reference_pressure = float(hydrogen_reference_pressure)
        self.hydrogen_compressibility = float(hydrogen_compressibility)

    @property
    def hydrogen_mass_flow(self):
        """Pure-H2 production rate [kg/h], the 45VH2 functional quantity."""
        return float(self.main_product.imass['H2'])

    @property
    def hydrogen_purity(self):
        """Hydrogen mole fraction in the final, purified product gas."""
        total = float(self.main_product.F_mol)
        return float(self.main_product.imol['H2']) / total if total > 0.0 else 0.0

    @property
    def electricity_CI(self):
        if self._electricity_CI is not None:
            return float(self._electricity_CI)
        try:
            return GREET45VH2_ELECTRICITY_CI[self.electricity_region]
        except KeyError as err:
            regions = ', '.join(GREET45VH2_ELECTRICITY_CI)
            raise ValueError(
                f"Unknown 45VH2-GREET electricity region "
                f"{self.electricity_region!r}; choose one of: {regions}."
            ) from err

    @electricity_CI.setter
    def electricity_CI(self, value):
        self._electricity_CI = None if value is None else float(value)

    @property
    def feedstock_LHV_input(self):
        """Corn-stover energy entering the plant [MMBtu LHV/h]."""
        return max(0.0, float(self.feedstock.LHV)) / _KJ_PER_MMBTU

    @property
    def natural_gas_LHV_input(self):
        """All fossil natural-gas energy entering the plant [MMBtu LHV/h]."""
        return sum(max(0.0, float(i.LHV)) for i in self.natural_gas_streams) / _KJ_PER_MMBTU

    @property
    def feedstock_upstream_GWP(self):
        return self._per_kg_h2(
            self.feedstock_LHV_input * self.biomass_upstream_CI)

    @property
    def natural_gas_upstream_GWP(self):
        return self._per_kg_h2(
            self.natural_gas_LHV_input * self.natural_gas_upstream_CI)

    @staticmethod
    def _compression_work(P_low, P_high, z=1.0):
        """45VH2-GREET H2 compression electricity [kWh/kg H2]."""
        if P_high <= P_low or P_low <= 0.0:
            return 0.0
        pressure_ratio = P_high / P_low
        stages = max(1, ceil(log(pressure_ratio) / log(2.1)))
        k = 1.4
        T = (70.0 - 32.0) / 1.8 + 273.15
        adiabatic_efficiency = 0.80
        motor_efficiency = 0.95
        theoretical = (
            z * 8.3144 / 2.0 * T * stages * k / (k - 1.0)
            * (pressure_ratio ** ((k - 1.0) / (stages * k)) - 1.0)
            / 3600.0
        )
        return theoretical / adiabatic_efficiency / motor_efficiency

    @property
    def pressure_adjustment_electricity(self):
        """Signed electricity adjustment to the 300-psia functional unit."""
        if not self.normalize_hydrogen_pressure:
            return 0.0
        actual = float(self.main_product.P)
        reference = self.hydrogen_reference_pressure
        if actual < reference:
            return self._compression_work(
                actual, reference, self.hydrogen_compressibility)
        if actual > reference:
            return -self._compression_work(
                reference, actual, self.hydrogen_compressibility)
        return 0.0

    @property
    def net_grid_electricity(self):
        """Purchased electricity [kWh/kg H2]; exports receive no credit."""
        hours = float(self.system.operating_hours)
        if hours <= 0.0:
            return 0.0
        net_import_kW = max(
            0.0,
            (
                self.system.get_electricity_consumption()
                - self.system.get_electricity_production()
            ) / hours,
        )
        return max(
            0.0,
            self._per_kg_h2(net_import_kW)
            + self.pressure_adjustment_electricity,
        )

    @property
    def electricity_GWP(self):
        return self.net_grid_electricity * self.electricity_CI

    @property
    def natural_gas_carbon(self):
        """Fossil carbon entering with natural gas [kmol C/h]."""
        return sum(float(i.get_atomic_flow('C')) for i in self.natural_gas_streams)

    @property
    def input_carbon(self):
        return self.natural_gas_carbon + float(self.feedstock.get_atomic_flow('C'))

    @property
    def fossil_carbon_fraction(self):
        total = self.input_carbon
        return self.natural_gas_carbon / total if total > 0.0 else 0.0

    @property
    def emissions(self):
        excluded = (self.main_product, self.carbon_capture_stream)
        return tuple(i for i in self.system.products if i not in excluded)

    @staticmethod
    def _component_mass(streams, ID):
        total = 0.0
        for stream in streams:
            # Facility pseudo-streams may use a reduced chemical set. Test the
            # set explicitly because ThermoSTEAM raises UndefinedChemicalAlias,
            # rather than KeyError, when the requested component is absent.
            if ID in stream.chemicals.IDs:
                total += float(stream.imass[ID])
        return total

    @property
    def direct_CH4_GWP(self):
        return self._per_kg_h2(
            self._component_mass(self.emissions, 'CH4') * self.GWP_CH4)

    @property
    def direct_N2O_GWP(self):
        return self._per_kg_h2(
            self._component_mass(self.emissions, 'N2O') * self.GWP_N2O)

    @property
    def direct_fossil_CO2_GWP(self):
        """Fossil-carbon CO2 after carbon retained in H2-stream impurities."""
        fossil_CO2 = self.natural_gas_carbon * 44.0
        impurity_CO2 = (
            float(self.main_product.get_atomic_flow('C')) * 44.0
            * self.fossil_carbon_fraction
        )
        # Fossil carbon emitted as CH4 is counted with the CH4 GWP, not again
        # as CO2. Source attribution follows the process input carbon ratio.
        emitted_CH4 = self._component_mass(self.emissions, 'CH4')
        fossil_CH4_CO2_equivalent = (
            emitted_CH4 / 16.0 * 44.0 * self.fossil_carbon_fraction
        )
        return self._per_kg_h2(max(
            0.0,
            fossil_CO2 - impurity_CO2 - fossil_CH4_CO2_equivalent,
        ))

    @property
    def direct_facility_GWP(self):
        return (
            self.direct_fossil_CO2_GWP
            + self.direct_CH4_GWP
            + self.direct_N2O_GWP
        )

    @property
    def carbon_capture_credit(self):
        """Securely sequestered CO2 credit [kg CO2/kg H2]."""
        captured_CO2 = float(self.carbon_capture_stream.imass['CO2'])
        return self._per_kg_h2(captured_CO2)

    @property
    def GWP(self):
        return (
            self.feedstock_upstream_GWP
            + self.natural_gas_upstream_GWP
            + self.electricity_GWP
            + self.direct_facility_GWP
            - self.carbon_capture_credit
        )

    @property
    def excluded_materials_GWP(self):
        """Always zero: catalysts/chemicals are outside 45VH2-GREET."""
        return 0.0

    def _per_kg_h2(self, hourly_quantity):
        hydrogen = self.hydrogen_mass_flow
        return float(hourly_quantity) / hydrogen if hydrogen > 0.0 else 0.0


class ConsequentialBioH2LCA:
    """Prospective consequential LCA linked to paired GCAM scenarios.

    BioSTEAM supplies the biomass-H2 plant foreground. GCAM supplies the
    prospective market response through a *paired* counterfactual and
    deployment scenario. The GCAM energy-flow inventories must first be
    characterized with the selected prospective GREET factors; this class does
    not treat GCAM's direct CO2 output as a complete life-cycle inventory.

    The results table is intentionally read once. During BioSTEAM uncertainty
    runs, market deployment is held at the selected GCAM solution and only the
    plant foreground is updated. Run additional paired GCAM cases when market
    response itself is uncertain.

    Required CSV columns
    --------------------
    scenario
        Unique GCAM scenario name.
    year
        GCAM model year.
    lifecycle_ghg_Mt_CO2e_per_yr
        Economy/assessment-boundary GWP100 after the GCAM energy inventory has
        been characterized with prospective GREET factors [Mt CO2e/yr].
    bio_h2_EJ_per_yr
        Biomass-H2 production in the scenario [EJ LHV/yr]. This is normally
        zero in the counterfactual and positive in the deployment case.

    Optional CSV column
    -------------------
    foreground_ci_kg_CO2e_per_kg_H2
        BioSTEAM foreground CI used when characterizing the deployment row.
        Providing it lets each BioSTEAM sample update the scenario total
        without double counting the foreground.
    """

    _GHG_COLUMN = 'lifecycle_ghg_Mt_CO2e_per_yr'
    _H2_COLUMN = 'bio_h2_EJ_per_yr'
    _FOREGROUND_COLUMN = 'foreground_ci_kg_CO2e_per_kg_H2'
    _REQUIRED_COLUMNS = ('scenario', 'year', _GHG_COLUMN, _H2_COLUMN)

    def __init__(
            self, foreground_lca, gcam_results=None, year=2030,
            counterfactual_scenario='GCAM_SSP2',
            deployment_scenario='GCAM_SSP2_BioSTEAM_p50',
            hydrogen_lhv_GJ_per_kg=0.120,
            totals_include_foreground=True):
        self.foreground_lca = foreground_lca
        self.year = int(year)
        self.counterfactual_scenario = str(counterfactual_scenario)
        self.deployment_scenario = str(deployment_scenario)
        self.hydrogen_lhv_GJ_per_kg = float(hydrogen_lhv_GJ_per_kg)
        if self.hydrogen_lhv_GJ_per_kg <= 0.0:
            raise ValueError('hydrogen_lhv_GJ_per_kg must be positive.')
        self.totals_include_foreground = bool(totals_include_foreground)
        self.results_path = None
        self._rows = {}
        if gcam_results is not None:
            self.load_gcam_results(gcam_results)

    @staticmethod
    def _as_float(record, name, row_number):
        try:
            value = float(record[name])
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(
                f"Invalid {name!r} in GCAM results row {row_number}."
            ) from err
        if not isfinite(value):
            raise ValueError(
                f"Non-finite {name!r} in GCAM results row {row_number}."
            )
        return value

    def load_gcam_results(self, source):
        """Load a paired, prospectively characterized GCAM results table."""
        if hasattr(source, 'to_dict'):
            records = source.to_dict(orient='records')
            self.results_path = None
        else:
            path = os.fspath(source)
            with open(path, newline='', encoding='utf-8-sig') as file:
                reader = csv.DictReader(file)
                missing = set(self._REQUIRED_COLUMNS).difference(
                    reader.fieldnames or ()
                )
                if missing:
                    raise ValueError(
                        'GCAM consequential-LCA results are missing columns: '
                        + ', '.join(sorted(missing))
                    )
                records = list(reader)
            self.results_path = os.path.abspath(path)

        rows = {}
        for number, record in enumerate(records, 2):
            missing = set(self._REQUIRED_COLUMNS).difference(record)
            if missing:
                raise ValueError(
                    f'GCAM results row {number} is missing columns: '
                    + ', '.join(sorted(missing))
                )
            scenario = str(record['scenario']).strip()
            if not scenario:
                raise ValueError(
                    f'GCAM results row {number} has an empty scenario name.'
                )
            raw_year = self._as_float(record, 'year', number)
            year = int(raw_year)
            if raw_year != year:
                raise ValueError(
                    f'GCAM results row {number} has a non-integer year.'
                )
            ghg = self._as_float(record, self._GHG_COLUMN, number)
            bio_h2 = self._as_float(record, self._H2_COLUMN, number)
            if bio_h2 < 0.0:
                raise ValueError(
                    f'GCAM results row {number} has negative biomass-H2 output.'
                )
            raw_reference = record.get(self._FOREGROUND_COLUMN, '')
            reference_ci = (
                self.foreground_GWP
                if raw_reference in ('', None) or raw_reference != raw_reference
                else self._as_float(record, self._FOREGROUND_COLUMN, number)
            )
            key = (scenario, year)
            if key in rows:
                raise ValueError(
                    f'Duplicate GCAM scenario/year row: {scenario!r}, {year}.'
                )
            rows[key] = {
                self._GHG_COLUMN: ghg,
                self._H2_COLUMN: bio_h2,
                self._FOREGROUND_COLUMN: reference_ci,
            }
        self._rows = rows
        # Fail at load time instead of silently returning a mismatched pair.
        self._pair(self.year)
        return self

    @property
    def configured(self):
        return bool(self._rows)

    def _pair(self, year=None):
        if not self._rows:
            return None, None
        year = self.year if year is None else int(year)
        counterfactual_key = (self.counterfactual_scenario, year)
        deployment_key = (self.deployment_scenario, year)
        missing = [
            key for key in (counterfactual_key, deployment_key)
            if key not in self._rows
        ]
        if missing:
            available = ', '.join(
                f'{scenario}:{yr}' for scenario, yr in sorted(self._rows)
            )
            requested = ', '.join(
                f'{scenario}:{yr}' for scenario, yr in missing
            )
            raise ValueError(
                f'Missing paired GCAM result(s): {requested}. '
                f'Available rows: {available}.'
            )
        return self._rows[counterfactual_key], self._rows[deployment_key]

    @property
    def foreground_GWP(self):
        """Current BioSTEAM supply CI [kg CO2e/kg H2]."""
        return float(self.foreground_lca.GWP)

    @property
    def bio_h2_deployment(self):
        """GCAM biomass-H2 deployment [EJ LHV/yr]."""
        _, deployment = self._pair()
        return float('nan') if deployment is None else deployment[self._H2_COLUMN]

    @property
    def bio_h2_mass(self):
        """GCAM biomass-H2 deployment [10^9 kg H2/yr]."""
        # 1 EJ = 10^9 GJ, so EJ/(GJ/kg) is 10^9 kg.
        return self.bio_h2_deployment / self.hydrogen_lhv_GJ_per_kg

    @property
    def counterfactual_GWP(self):
        """Counterfactual prospective life-cycle emissions [Mt CO2e/yr]."""
        counterfactual, _ = self._pair()
        return (
            float('nan') if counterfactual is None
            else counterfactual[self._GHG_COLUMN]
        )

    def _adjusted_deployment_GWP_for_year(self, year):
        _, deployment = self._pair(year)
        result = deployment[self._GHG_COLUMN]
        mass_billion_kg = (
            deployment[self._H2_COLUMN] / self.hydrogen_lhv_GJ_per_kg
        )
        if self.totals_include_foreground:
            reference_ci = deployment[self._FOREGROUND_COLUMN]
            result += (
                self.foreground_GWP - reference_ci
            ) * mass_billion_kg
        else:
            result += self.foreground_GWP * mass_billion_kg
        return result

    @property
    def deployment_GWP(self):
        """Deployment prospective life-cycle emissions [Mt CO2e/yr]."""
        if not self.configured:
            return float('nan')
        return self._adjusted_deployment_GWP_for_year(self.year)

    @property
    def net_GWP(self):
        """Deployment minus counterfactual [Mt CO2e/yr]; benefit is negative."""
        return self.deployment_GWP - self.counterfactual_GWP

    @property
    def net_GWP_intensity(self):
        """Net consequential impact [kg CO2e/kg deployed biomass H2]."""
        mass = self.bio_h2_mass
        return self.net_GWP / mass if mass > 0.0 else float('nan')

    @property
    def mitigation(self):
        """Avoided emissions [Mt CO2e/yr]; benefit is positive."""
        return -self.net_GWP

    @property
    def mitigation_intensity(self):
        """Avoided emissions [kg CO2e/kg deployed biomass H2]."""
        return -self.net_GWP_intensity

    @property
    def cumulative_mitigation(self):
        """Trapezoidal cumulative mitigation over paired years [Mt CO2e]."""
        if not self.configured:
            return float('nan')
        years = sorted({
            year for scenario, year in self._rows
            if scenario == self.counterfactual_scenario
            and (self.deployment_scenario, year) in self._rows
        })
        if len(years) < 2:
            return float('nan')
        annual = []
        for year in years:
            counterfactual, _ = self._pair(year)
            net = (
                self._adjusted_deployment_GWP_for_year(year)
                - counterfactual[self._GHG_COLUMN]
            )
            annual.append(-net)
        return sum(
            0.5 * (annual[i] + annual[i + 1])
            * (years[i + 1] - years[i])
            for i in range(len(years) - 1)
        )
