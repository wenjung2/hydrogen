# -*- coding: utf-8 -*-
"""
Created on Wed May 27 11:30:39 2026

@author: IGB
"""


import os
import numpy as np
import pandas as pd
import chaospy as cp
import biosteam as bst
from biosteam.process_tools import UnitGroup
from biosteam.evaluation import Model, Metric
from biosteam.evaluation._model import create_function
import biorefinery
from biorefinery import load_preferences_and_process_settings, price, CFs, HydrogenIncentivesTEA
from warnings import filterwarnings; filterwarnings('ignore')
#%%
system = biorefinery.system.sys_hydrogen

u = system.flowsheet.unit
s = system.flowsheet.stream

# Unit groups
handling_drying = UnitGroup('handling_drying', units = [i for i in system.units if \
                                                        i.ID[1] in ('1')])
    
gasification = UnitGroup('gasification', units = [i for i in system.units if \
                                                        i.ID[1] in ('2')])
    
carbon_capture = UnitGroup('fermentation', units = [i for i in system.units if \
                                                        i.ID[1] in ('3')])
    
psa = UnitGroup('psa', units = [i for i in system.units if \
                                                        i.ID[1] in ('4')])
    
facilities = UnitGroup('facilities', units = [i for i in system.units if \
                                              i.ID in ('BT','CWP', 'CT', 'PWC', 'ADP', 'CIP', 'FWT', 'HXN')])
                                              
BT = UnitGroup('BT', units = [i for i  in system.units if \
                              i.ID in ('BT')])

CT = UnitGroup('CT', units = [i for i  in system.units if \
                              i.ID in ('CT')])

HXN = UnitGroup('HXN', units = [i for i  in system.units if \
                                i.ID in ('HXN')])
                              
other_facilities = UnitGroup('other_facilities', units = [i for i in facilities if \
                                i.ID not in ('BT', 'CT', 'HXN')])

process_groups = [handling_drying, gasification, carbon_capture, psa,\
                  BT, CT, HXN, other_facilities]

process_groups_dict = {}
for i in range(len(process_groups)):
    group = process_groups[i]
    process_groups_dict[group.name] = group





load_preferences_and_process_settings(T='K',
                                      flow_units='kg/hr',
                                      N=100,
                                      P_units='Pa',
                                      CE=798, # Average 2023 https://toweringskills.com/financial-analysis/cost-indices/
                                      indicator='GWP100',
                                      electricity_EI=CFs['GWP_100']['Electricity'],
                                      electricity_price=price['electricity'],)

system.set_tolerance(rmol=1e-6, mol=1e-5, maxiter=400)

get_flow_tpd = lambda: (s.feedstock.F_mass-s.feedstock.imass['H2O'])*24/907.185

tea = HydrogenIncentivesTEA(system=system, IRR=0.10, duration=(2023, 2053),
                            depreciation='MACRS7', income_tax=0.35, operating_days=0.9*365,
                            lang_factor=None, construction_schedule=(0.08, 0.60, 0.32),
                            startup_months=3, startup_FOCfrac=1, startup_salesfrac=0.5,
                            startup_VOCfrac=0.75, WC_over_FCI=0.05, finance_interest=0.08,
                            finance_years=10, finance_fraction=0.6, 
                            OSBL_units=(u.BT, u.CT, u.CWP, u.PWC, u.ADP, u.CIP),
                            warehouse=0.04, site_development=0.09, additional_piping=0.045,
                            proratable_costs=0.10, field_expenses=0.10, construction=0.20,
                            contingency=0.10, other_indirect_costs=0.10, 
                            labor_cost=3651112*get_flow_tpd()/2205,
                            labor_burden=0.9, property_insurance=0.007, maintenance=0.03,
                            steam_power_depreciation='MACRS20', boiler_turbogenerator=u.BT,
                            carbon_credit=biorefinery.carbon_credit_45q,
                            carbon_credit_years=12,
                            hydrogen_credit=biorefinery.hydrogen_credit_45z,
                            hydrogen_credit_years=10)
                                     
system.operating_hours = tea.operating_days * 24
get_annual_factor = lambda: tea.operating_days * 24

feedstock_ID = 'cornstover'
product_stream = s.hydrogen_product
input_biogenic_carbon_streams = (s.feedstock, s.MEA_makeup)


lca = biorefinery.create_hydrogen_lca(system=system,
                                      CFs=CFs,
                                      feedstock=s.feedstock,
                                      feedstock_ID=feedstock_ID,
                                      main_product=product_stream,
                                      main_product_chemical_IDs=['Ethanol'],
                                      by_products=[],
                                      cooling_tower=u.CT,
                                      chilled_water_processing_units=u.CWP,
                                      boiler=u.BT, has_turbogenerator=True,
                                      add_EOL_GWP=True,
                                      input_biogenic_carbon_streams=input_biogenic_carbon_streams)

# metrics
# 0. TEA
def get_MSP():
    for i in range(3):
        product_price = tea.solve_price(product_stream)
    return product_price

get_yield = lambda: product_stream.F_mass * get_annual_factor() / 1e6 # in 1000 MT
get_purity = lambda: product_stream.imass['H2'] / product_stream.F_mass

# adjusted for purity
get_adjusted_MSP = lambda: get_MSP() / get_purity()
get_adjusted_yield = lambda: get_yield() / get_purity()

get_overall_TCI = lambda: tea.TCI / 1e6
get_overall_installed_cost = lambda: tea.installed_equipment_cost / 1e6

# annual operating cost
get_overall_AOC = lambda: tea.AOC / 1e6
get_material_cost = lambda: (tea.material_cost + abs(s.ash.F_mass * s.ash.price)) / 1e6
get_overall_FOC = lambda: tea.FOC / 1e6

get_NG_AOC = lambda: s.natural_gas.cost * get_annual_factor() / 1e6
# annual sale revenue from products, note that electricity credit is not included,
# but negative sales from waste disposal are included
# (i.e., wastes are products of negative selling price)
get_annual_sale = lambda: tea.sales / 1e6

# system power usage 
get_excess_electricity = lambda: system.get_electricity_production() - system.get_electricity_consumption() # kWh per year
get_electricity_revenue = lambda: get_excess_electricity() * bst.PowerUtility.price / 1e6 # 10^6 $ per year


metrics = [Metric('Minimum selling price', get_MSP, '$/kg', 'TEA'),
           Metric('Production rate', get_yield, '10^6 kg/yr', 'TEA'),
           Metric('Product purity', get_purity, '%', 'TEA'),
           Metric('Adjusted minimum selling price', get_adjusted_MSP, '$/kg', 'TEA'),
           Metric('Adjusted product yield', get_adjusted_yield, '10^6 kg/yr', 'TEA'),
           Metric('Total capital investment', get_overall_TCI, '10^6 $', 'TEA'),
           Metric('Total installed equipment cost', get_overall_installed_cost, '10^6 $', 'TEA'),
           Metric('Annual operating cost (incl. electricity credit)', get_overall_AOC, '10^6 $/yr', 'TEA'),
           Metric('Annual material cost (incl. boiler ash disposal)', get_material_cost, '10^6 $/yr', 'TEA'),
           Metric('Fixed operating cost', get_overall_FOC, '10^6 $/yr', 'TEA'),
           Metric('NG cost', get_NG_AOC, '10^6 $/yr', 'TEA'),
           Metric('Annual product sale (excl. electricity)', get_annual_sale, '10^6 $/yr', 'TEA'),
           Metric('Annual electricity output', get_excess_electricity, 'kWh/yr', 'TEA'),
           Metric('Annual electricity revenue', get_electricity_revenue, '10^6 $/yr', 'TEA'),]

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
emissions = [i for i in s if i.source and not i.sink and i not in all_products]

check_C_balance = lambda: lca.system_carbon_balance

get_C_in = lambda: sum([i.get_atomic_flow('C') for i in system.feeds])
get_C_feedstock = lambda: s.feedstock.get_atomic_flow('C')
get_C_NG = lambda: s.natural_gas.get_atomic_flow('C')

get_C_emissions = lambda: sum([i.get_atomic_flow('C') for i in emissions])

get_C_captured = lambda: system.flowsheet.compressed_CO2.get_atomic_flow('C')
get_C_emissions_boiler = lambda: system.flowsheet.BT.outs[0].get_atomic_flow('C')
get_C_emissions_WWT = lambda: system.flowsheet.wastewater_discharged.get_atomic_flow('C')


metrics.extend((Metric('Carbon balance', check_C_balance, '', 'Carbon'),))
metrics.extend((Metric('Total C in', get_C_in, '', 'Carbon'),))
metrics.extend((Metric('Feedstock C', get_C_feedstock, '', 'Carbon'),))
metrics.extend((Metric('NG C', get_C_NG, '', 'Carbon'),))
metrics.extend((Metric('Total emissions C', get_C_emissions, '', 'Carbon'),))
metrics.extend((Metric('Captured C', get_C_captured, '', 'Carbon'),))
metrics.extend((Metric('Boiler emissions C', get_C_emissions_boiler, '', 'Carbon'),))
metrics.extend((Metric('WWT emissions C', get_C_emissions_WWT, '', 'Carbon'),))

# 2. LCA
get_GWP = lambda: lca.GWP
get_material_GWP = lambda: lca.material_GWP
get_other_materials_GWP = lambda: get_material_GWP() - lca.material_GWP_breakdown['CH4']


metrics.append(Metric('Total GWP100a', get_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Electricity', lambda: lca.net_electricity_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Direct emissions', lambda: lca.direct_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Direct biogenic emissions', lambda: lca.biogenic_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - EoL emissions', lambda: lca.EOL_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Direct & EOL non-biogenic emissions', lambda: lca.direct_non_biogenic_emissions_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Feedstock (FGHTP)', lambda: lca.FGHTP_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Materials (except feedstock)', get_material_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Materials other', get_other_materials_GWP, 'kg-CO2-eq/kg', 'LCA'))
metrics.append(Metric('GWP100a - Materials breakdown - CH4', lambda: lca.material_GWP_breakdown['CH4'], 'kg-CO2-eq/kg', 'LCA'))


# model setup
model = Model(system, metrics)
param = model.parameter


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

PowerUtility = bst.PowerUtility
namespace_dict['PowerUtility'] = PowerUtility

namespace = system.flowsheet.to_dict() | namespace_dict