# -*- coding: utf-8 -*-
"""
Created on Thu Jun  5 14:27:18 2025

@author: IGB
"""

from functools import wraps

import numpy as np
import biosteam as bst
from thermosteam import MultiStream

__all__ = (
    'load_preferences_and_process_settings',
    'price',
    'CFs',
)

# %%
# =============================================================================
# System preferences and settings
# =============================================================================
def _install_fired_utility_stream_guard():
    """Keep multiphase aggregate streams out of fired utility calculations."""
    load_agent = bst.HeatUtility.load_agent
    if getattr(load_agent, '_bioh2_fired_stream_guard', False):
        return

    @wraps(load_agent)
    def guarded_load_agent(utility, agent):
        if agent.isfuel:
            # Aggregated/reversed utilities can leave a MultiStream in the
            # reuse pool. Its .mol is a read-only total, but HeatUtility
            # scales the fuel in place. Let BioSTEAM create a fresh triplet
            # if there are no compatible reusable streams.
            if utility.agent is agent and any(
                isinstance(stream, MultiStream) for stream in (
                    utility.inlet_utility_stream, utility.outlet_utility_stream,
                    utility.oxygen_rich_inlet,
                )
            ):
                utility.empty()
            pool = agent.utility_stream_dump
            while pool and any(isinstance(stream, MultiStream) for stream in pool[-1]):
                pool.pop()
        return load_agent(utility, agent)

    guarded_load_agent._bioh2_fired_stream_guard = True
    bst.HeatUtility.load_agent = guarded_load_agent


def load_preferences_and_process_settings(T,flow_units,N,P_units,CE,
                                          indicator,electricity_price,
                                          electricity_EI):
    bst.preferences.T = T
    bst.preferences.flow = flow_units
    bst.preferences.N = N
    bst.preferences.P = P_units
    bst.preferences.composition = True
    bst.preferences.light_mode()
    # Keep project-specific display preferences session-local. Persisting them
    # writes into the installed Thermosteam package and fails in read-only or
    # reproducible environments.
    bst.settings.CEPCI = CE
    bst.settings.define_impact_indicator(key=indicator, units='kg*CO2e')
    bst.settings.electricity_price = electricity_price
    bst.settings.set_electricity_CF(indicator,electricity_EI, basis='kWhr', units='kg*CO2e')
   
    lps = bst.HeatUtility.get_heating_agent('low_pressure_steam')
    mps = bst.HeatUtility.get_heating_agent('medium_pressure_steam')
    hps = bst.HeatUtility.get_heating_agent('high_pressure_steam')
    
    # hps.T = 266 + 273.15
    # hps.P = 44e5

    # Side steam in CHP not a heat utility, thus will cause problem in TEA utility
    # cost calculation if price not set to 0 here, costs for regeneration of heating
    # and cooling utilities will be considered as CAPEX and OPEX of CHP and CT, respectively
    for i in (lps, mps, hps):
        i.heat_transfer_price = i.regeneration_price = 0
    
    bst.settings.get_agent('cooling_water').regeneration_price = 0
    bst.settings.get_agent('chilled_water').heat_transfer_price = 0
    bst.settings.get_agent('chilled_brine').heat_transfer_price = 0
    bst.settings.get_agent('propane').heat_transfer_price = 0

# =============================================================================
# Prices for techno-economic analysis (TEA)
# Adjust price to 2016
# =============================================================================
_lb2kg = 0.453592
_ft3_per_m3 = 35.3147
_kgal_to_L = 3.785412 * 1000

# Producer price index (PPI) by Commodity: Chemicals and Allied Products, 
# from https://fred.stlouisfed.org/series/WPU06
PPI_2016 = 265.108 # Average 2016
PPI_2021 = 331.413 # Average 2021
PPI_2022 = 366.788 # Average 2022
PPI_2023 = 351.821 # Average 2023

_chemical_2021to2016 = PPI_2016/PPI_2021
_chemical_2022to2016 = PPI_2016/PPI_2022
_chemical_2023to2016 = PPI_2016/PPI_2023

# Producer Price Index by Industry: Utilities,
# from https://fred.stlouisfed.org/series/PCU221221
PPI_utility_2016 = 134.842 # Average 2016
PPI_utility_2017 = 141.042 # Average 2017
PPI_utility_2018 = 145.808 # Average 2018
PPI_utility_2019 = 146.767 # Average 2019
PPI_utility_2020 = 143.283 # Average 2020
PPI_utility_2021 = 174.764 # Average 2021
PPI_utility_2022 = 201.339 # Average 2022
PPI_utility_2023 = 187.203 # Average 2023

_utility_2021_to2016 = PPI_utility_2016/PPI_utility_2021

_GDP_2002to2016 = 98.238/75.514
_GDP_2007to2016 = 98.238/86.346 # https://fred.stlouisfed.org/series/GDPDEF

# Central plant-gate price in 2016 USD/kg as received. At 20 wt% moisture this
# is about 77.9 USD/dry short ton, consistent with an approximately 80 USD/dry
# ton design case. GCAM supplies the endogenous biomass market price; this TEA
# value is retained only for the standalone MSP and cash-flow audit.
cornstover_price = 0.068682

HTS_catalyst_price = 1.58 * _chemical_2022to2016 # Fe2O3, from Statista, 2022. 
# https://www.statista.com/statistics/881746/average-us-iron-oxide-price/
# 10.1016/j.resconrec.2022.106693

LTS_catalyst_price = 12 * _chemical_2022to2016 # CuO, from https://www.alibaba.com/showroom/copper-oxide-price.html%0A.
# https://www.statista.com/statistics/881746/average-us-iron-oxide-price/
# 10.1016/j.resconrec.2022.106693

# Wu et al. supplementary Table S3; converted from 2022 to 2016 dollars.
tar_Al2O3_price = 0.6 * _chemical_2022to2016
tar_NiO_price = 14.0 * _chemical_2022to2016

water_price = 3.86 / _kgal_to_L * _utility_2021_to2016 # $2021/kGal https://www.osti.gov/servlets/purl/1975260

NaOH_price = 0.86 * _chemical_2021to2016 # https://catcost.chemcatbio.org/materials-library accessed Mar 19

MEA_price = 1.44 * _chemical_2023to2016 # from https://businessanalytiq.com/procurementanalytics/index/monoethanolamine-price-index/

methanol_price = 0.2 * _chemical_2022to2016 # USD/kg; Rectisol makeup solvent; # 10.1016/j.resconrec.2022.106693

lime_price = 0.13514 * _chemical_2023to2016 # https://www.usgs.gov/media/files/lime-historical-statistics-data-series-140

boiler_chems_price = 809/55/9.1/_lb2kg * _chemical_2023to2016 # 55 gal cost $809 https://www.chemworld.com/ProductDetails.asp?ProductCode=CHEMWORLD%2D1394
                                       # density is 9.1 lb/gal, from pdf.on website accessed Jan 10 2024

CH4_V = 0.02442228247625229 # molar volume in m3/mol
CH4_MW = 16.04246
natural_gas_price_2016_to_2023 = [3.51,4.08,4.19,3.90,3.32,5.44,7.69,4.53] # https://www.eia.gov/dnav/ng/hist/n3035us3a.htm $/Mcf(thousand cubic feet)
natural_gas_price = np.mean(natural_gas_price_2016_to_2023)/1e3*_ft3_per_m3*CH4_V * (1e3/CH4_MW)

electricity_price_2016_to_2023 = [6.76,6.88,6.92,6.81,6.67,7.18,8.32,8.04]  # https://www.eia.gov/electricity/data/browser/#/topic/7?agg=2,0,1&geo=g&freq=M cents/Kwh
# EIA reports cents/kWh; BioSTEAM requires USD/kWh.
electricity_price = np.mean(electricity_price_2016_to_2023) / 100

ash_disposal_price = -1.41e6/(4279*7880)

cooling_tower_price = 519/55/9.7/_lb2kg * _chemical_2023to2016 # 55 gal cost $519 https://www.coolingtowerchemicals.com/ProductDetails.asp?ProductCode=CTC1334NM 
                                        # density is 9.70 lb/gal, from https://www.chemworld.com/v/vspfiles/assets/images/sds-ChemWorld1334.pdf accessed Jan 10 2024

# Mentioned in P53 of Humbird et al., not into any units, but a cashflow
# The original cost is $466,183 every 5 years, converted to per hour assuming 96% uptime
baghouse_bag_price = 466833 / 5 / (24*365*0.96) *_GDP_2007to2016

# NREL/TP-510-37408 Table 9.1: off-site wastewater, $2.07 per 100 ft3 (EBMUD, 2004)
# -> $/kg water (~1000 kg/m3)
wastewater_offsite_per_kg = -2.07 / 2.83168 / 1000 * _GDP_2007to2016

# All in 2016 $/kg
olivine_price = 0.2 * _GDP_2002to2016 # from NREL report which based on $2002
mgo_price = 0.4 * _GDP_2002to2016
# A system-product price is revenue-positive in BioSTEAM.  Disposal is a cost,
# so the waste product must carry a negative price.
solids_disposal_price = -28.86 / 907.185 * _GDP_2007to2016 # from Humbird in $2007

price = {
    'feedstock': cornstover_price,
    'HTS_catalyst': HTS_catalyst_price,
    'LTS_catalyst': LTS_catalyst_price,
    'tar_Al2O3_catalyst': tar_Al2O3_price,
    'tar_NiO_catalyst': tar_NiO_price,
    'makeup_process_water': water_price, # PWC makeup water
    'makeup_RO_water': water_price/27*56, # PWC makeup RO water
    'caustic': NaOH_price * 0.5, # 50% NaOH
    'FGD_lime': lime_price,
    'makeup_MEA': MEA_price * 0.3, # 30% MEA
    'makeup_methanol': methanol_price,
    'makeup_olivine': olivine_price,
    'makeup_MgO': mgo_price,
    'solids_disposal': solids_disposal_price,
    'boiler_chemicals': boiler_chems_price,
    'cooling_tower_chemicals': cooling_tower_price,
    'baghouse_bag': baghouse_bag_price,
    'ash': ash_disposal_price,
    'wastewater_offsite': wastewater_offsite_per_kg,
    'natural_gas': natural_gas_price,
    'electricity': electricity_price,}

for _name, _val in price.items():
    bst.stream_prices[_name] = _val



# %%

# =============================================================================
# Characterization factors (CFs) for life cycle analysis (LCA)
# =============================================================================
CFs = {}

# 100-year global warming potential (GWP) in kg CO2-eq/kg
GWP_CFs = {
    'cornstover': 0.10945, # Table S4 of the SI of Bhagwat et al. 2021
    'MEA': 3.18, # ecoinvent 3.8 market for monoethanolamine, global, IPCC 2013
    'CH3OH': 0.661, # ecoinvent 3.8 market for methanol, global, IPCC 2013
    
    'Fe2O3': 0.0899, # ecoinvent 3.8 market for iron pellet, global, IPCC 2013
    'CuO': 5.9, # ecoinvent 3.8 market for copper oxide, global, IPCC 2013
    # Wu et al. supplementary LCI mapping: aluminium oxide and nickel, 99.5%.
    # Ecoinvent 3.6 proxy values, kg CO2-eq/kg catalyst makeup.
    'Al2O3': 1.51, # ecoinvent 3.8 market for aluminium oxide, RoW, IPCC 2013
    'NiO': 18.7, # ecoinvent 3.8 market for Ni (Grade 1), global, IPCC 2013
    
    'MgO': 1.18, # ecoinvent 3.8 market for magnesium oxide, global, IPCC 2013
    # 'makeup_process_water': 0.00102, # ecoinvent 3.8 market for tap water (RoW, industrial or household), RoW
    # 'makeup_RO_water': 0.00587, # ecoinvent 3.8 market for water, ultrapure (RoW)
    'Lime': 1.29,
    'CH4': 0.40, # NA NG from shale and conventional recovery
    'Electricity': 0.435,} # in kg CO2-eq/kWh https://www.eia.gov/tools/faqs/faq.php?id=74&t=11

CFs['GWP_100'] = GWP_CFs
