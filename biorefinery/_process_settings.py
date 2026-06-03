# -*- coding: utf-8 -*-
"""
Created on Thu Jun  5 14:27:18 2025

@author: IGB
"""

import numpy as np
import biosteam as bst

__all__ = (
    'load_preferences_and_process_settings',
    'price',
    'CFs',
    'hydrogen_credit_45z',
    'carbon_credit_45q',
)

# %%
# =============================================================================
# System preferences and settings
# =============================================================================
def load_preferences_and_process_settings(T,flow_units,N,P_units,CE,
                                          indicator,electricity_price,
                                          electricity_EI):
    bst.preferences.T = T
    bst.preferences.flow = flow_units
    bst.preferences.N = N
    bst.preferences.P = P_units
    bst.preferences.composition = True
    bst.preferences.light_mode()
    bst.preferences.save()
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
# Adjust price to 2023
# =============================================================================
_lb2kg = 0.453592
_ft3_per_m3 = 35.3147
_kgal_to_L = 3.785412 * 1000
_gal_to_L = 3.785412
gasoline_density = 0.7489 # in kg/L
gasoline_price_conversion_index = 1 / _gal_to_L / gasoline_density # from $/gal to $/kg
diesel_density = 0.838 # in kg/L
diesel_price_conversion_index = 1 / _gal_to_L / diesel_density # from $/gal to $/kg

# Producer price index (PPI) by Commodity: Chemicals and Allied Products, 
# from https://fred.stlouisfed.org/series/WPU06
PPI_2016 = 265.108 # Average 2016
PPI_2017 = 280.825 # Average 2017
PPI_2018 = 295.150 # Average 2018
PPI_2019 = 289.125 # Average 2019
PPI_2021 = 331.413 # Average 2021
PPI_2022 = 366.788 # Average 2022
PPI_2023 = 351.821 # Average 2023
PPI_2024 = 346.560 # Average 2024

_chemical_2016to2023 = PPI_2023/PPI_2016
_chemical_2019to2023 = PPI_2023/PPI_2019
_chemical_2021to2023 = PPI_2023/PPI_2021
_chemical_2022to2023 = PPI_2023/PPI_2022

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
PPI_utility_2016_2023 = [PPI_utility_2016,
                         PPI_utility_2017,
                         PPI_utility_2018,
                         PPI_utility_2019,
                         PPI_utility_2020,
                         PPI_utility_2021,
                         PPI_utility_2022,
                         PPI_utility_2023]
                         
_utility_2016_2023_period_to2023 = PPI_utility_2023/np.mean(PPI_utility_2016_2023)
_utility_2021_to2023 = PPI_utility_2023/PPI_utility_2021

_GDP_2007to2023 = 122.254/86.346 # https://fred.stlouisfed.org/series/GDPDEF

cornstover_price = 0.068682 * _chemical_2016to2023 # from Sarang's 3HP

HTS_catalyst_price = 1.58 * _chemical_2022to2023 # Fe2O3, from Statista, 2022. 
# https://www.statista.com/statistics/881746/average-us-iron-oxide-price/
# 10.1016/j.resconrec.2022.106693

LTS_catalyst_price = 12 * _chemical_2022to2023 # CuO, from https://www.alibaba.com/showroom/copper-oxide-price.html%0A.
# https://www.statista.com/statistics/881746/average-us-iron-oxide-price/
# 10.1016/j.resconrec.2022.106693

water_price = 3.86 / _kgal_to_L * _utility_2021_to2023 # $2021/kGal https://www.osti.gov/servlets/purl/1975260

NaOH_price = 0.86 * _chemical_2021to2023 # https://catcost.chemcatbio.org/materials-library accessed Mar 19

MEA_price = 1.44 # from https://businessanalytiq.com/procurementanalytics/index/monoethanolamine-price-index/

lime_price = 0.13514 # https://www.usgs.gov/media/files/lime-historical-statistics-data-series-140

boiler_chems_price = 809/55/9.1/_lb2kg # 55 gal cost $809 https://www.chemworld.com/ProductDetails.asp?ProductCode=CHEMWORLD%2D1394
                                       # density is 9.1 lb/gal, from pdf.on website accessed Jan 10 2024

CH4_V = 0.02442228247625229 # molar volume in m3/mol
CH4_MW = 16.04246
natural_gas_price_2016_to_2023 = [3.51,4.08,4.19,3.90,3.32,5.44,7.69,4.53] # https://www.eia.gov/dnav/ng/hist/n3035us3a.htm $/Mcf(thousand cubic feet)
natural_gas_price = np.mean(natural_gas_price_2016_to_2023)/1e3*_ft3_per_m3*CH4_V * (1e3/CH4_MW) * _utility_2016_2023_period_to2023

electricity_price_2016_to_2023 = [6.76,6.88,6.92,6.81,6.67,7.18,8.32,8.04]  # https://www.eia.gov/electricity/data/browser/#/topic/7?agg=2,0,1&geo=g&freq=M cents/Kwh
electricity_price = np.mean(electricity_price_2016_to_2023) * _utility_2016_2023_period_to2023/100 # cents to $
electricity_price_low = 6.32 * _utility_2016_2023_period_to2023/100
electricity_price_high = 9.38 * _utility_2016_2023_period_to2023/100

ash_disposal_price = -1.41e6/(4279*7880) * _chemical_2016to2023

cooling_tower_price = 519/55/9.7/_lb2kg # 55 gal cost $519 https://www.coolingtowerchemicals.com/ProductDetails.asp?ProductCode=CTC1334NM 
                                        # density is 9.70 lb/gal, from https://www.chemworld.com/v/vspfiles/assets/images/sds-ChemWorld1334.pdf accessed Jan 10 2024

# Mentioned in P53 of Humbird et al., not into any units, but a cashflow
# The original cost is $466,183 every 5 years, converted to per hour assuming 96% uptime
baghouse_bag_price = 466833 / 5 / (24*365*0.96) *_GDP_2007to2023

# Defaults for HydrogenIncentivesTEA (45Q USD/tonne CO2, 45Z USD/kg H2)
hydrogen_credit_45z = 3.0
carbon_credit_45q = 85.0

# NREL/TP-510-37408 Table 9.1: off-site wastewater, $2.07 per 100 ft3 (EBMUD, 2004)
# -> $/kg water (~1000 kg/m3)
_wastewater_offsite_per_kg = -2.07 / (100.0 * _ft3_per_m3) * 1000.0 * _GDP_2007to2023

# All in 2023 $/kg
price = {
    'feedstock': cornstover_price,
    'HTS_catalyst': HTS_catalyst_price,
    'LTS_catalyst': LTS_catalyst_price,
    'makeup_process_water': water_price, # PWC makeup water
    'makeup_RO_water': water_price/27*56, # PWC makeup RO water
    'caustic': NaOH_price * 0.5, # 50% NaOH
    'FGD_lime': lime_price,
    'makeup_MEA': MEA_price * 0.3, # 30% MEA
    'boiler_chemicals': boiler_chems_price,
    'cooling_tower_chemicals': cooling_tower_price,
    'baghouse_bag': baghouse_bag_price,
    'ash': ash_disposal_price,
    'wastewater_offsite': _wastewater_offsite_per_kg,
    'natural_gas': natural_gas_price,
    'electricity': electricity_price,
    
        }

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
    'Fe2O3': 0.0899, # https://ecoquery.ecoinvent.org/3.8/cutoff/dataset/2127/impact_assessment
    'CuO': 5.9, # https://ecoquery.ecoinvent.org/3.8/cutoff/dataset/3248/impact_assessment
    # 'makeup_process_water': 0.00102, # ecoinvent 3.8 market for tap water (RoW, industrial or household), RoW
    # 'makeup_RO_water': 0.00587, # ecoinvent 3.8 market for water, ultrapure (RoW)
    'MEA': 3.4062, # ecoinvent 3.8 ethanolamine production, RoW [monoethanolamine]
    # 'NaOH': 2.11,
    'Lime': 1.29,
    'CalciumDihydroxide': 1.29/74*56,
    'CH4': 0.40, # NA NG from shale and conventional recovery
    'electricity': 0.435,} # in kg CO2-eq/kWh https://www.eia.gov/tools/faqs/faq.php?id=74&t=11

CFs['GWP_100'] = GWP_CFs