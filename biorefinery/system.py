# -*- coding: utf-8 -*-
"""
Created on Tue May 12 14:17:14 2026

@author: IGB
"""

"""
Process design consists of:  
    • feed handling & drying, 
    • gasification, 
    • gas clean up and conditioning, 
    • shift conversion, 
    • and hydrogen purification, 
    • integrated with a steam and power generation cycle."""
    
import biosteam as bst
import thermosteam as tmo
import biorefinery

chemicals = biorefinery.create_H2_chemicals()

tmo.settings.set_thermo(chemicals)

#%% feed handling & drying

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
                       price=0.05158816935126135)

water_0 = tmo.Stream('water_0',
                     water=1,
                     phase='l',
                     T=25+273.15,
                     P=101325)

H100_0 = bst.HXutility('H100_0', ins=water_0, outs='',
                       T=100+273.15,
                       rigorous=True)

@H100_0.add_specification(run=True, args=[0.8])
def adjust_water_0_amount(sb_ratio):
    water = H100_0.ins[0]
    water.imass['H2O'] = sb_ratio * feedstock.F_mass

water_1 = tmo.Stream('water_1',
                     water=1,
                     phase='g',
                     T=25+273.15,
                     P=101325)
              
H100_1 = bst.HXutility('H100_1', ins=water_1, outs='',
                       T=100+273.15,
                       rigorous=True)
    
water_2 = tmo.Stream('water_2',
                     water=1,
                     phase='g',
                     T=25+273.15,
                     P=101325)
              
H100_2 = bst.HXutility('H100_2', ins=water_2, outs='',
                       T=100+273.15,
                       rigorous=True)
    
U101 = bst.ConveyingBelt('U101', ins=feedstock, outs='')

U102 = biorefinery.HandlingDryingSystem('U102', ins=(U101-0, '', ''), 
                                        outs=('dried_feed','',''),
                                        split={'Glucan': 0,
                                               'Xylan': 0,
                                               'Galactan': 0,
                                               'Arabinan': 0,
                                               'Mannan': 0,
                                               'Lignin': 0,
                                               'Acetate': 0,
                                               'Protein': 0,
                                               'Extract': 0,
                                               'Ash': 0,
                                               'Sucrose': 0,},
                                        moisture_content=0.03, utility_agent='Steam')

R201 = biorefinery.DecompositionReactor('R201', ins=U102-0, outs='')

GASIFIER_PRODUCTS = ['H2', 'CO', 'CO2', 'CH4', 'Water']

M201 = bst.Mixer('M201', ins=(R201-0, H100_0-0), outs='', rigorous=True)

# Heat decomposed feed + steam to gasification temperature before equilibrium
H200 = bst.HXutility('H200', ins=M201-0, outs='gasifier_feed', T=800+273.15, rigorous=True)
@H200.add_specification(run=True)
def H200_no_cost():
    H200.run()
    H200.purchase_costs['Furnace'] = 0
    H200.installed_costs['Furnace'] = 0
    
# S1: ash knockout after gasifier (Fig. 1 section b)
S201 = biorefinery.Cyclone(
    'S201', ins=H200-0, outs=('ash_stream', ''),
    split={'Ash': 1.0},)

P201 = biorefinery.GasifierFeedPreparer('P201', ins=S201-1, outs='gasifier_gas')

R202 = biorefinery.EquilibriumGasifier(
    'R202', ins=P201-0, outs=('syngas',),
    products=GASIFIER_PRODUCTS, T=800+273.15, P=101325, duty_total=1)    
@R202.add_specification(run=True)
def R202_installed_cost():
    R202.run()
    R202.duty_total = sum(i.Hnet for i in [R201, P201, R202]) / 1000 # in MJ/hr

@H100_1.add_specification(run=True, args=[0.6])
def adjust_water_1_amount(sb_ratio):
    R202.run()
    water = H100_1.ins[0]
    needed = sb_ratio * feedstock.F_mass - R202.outs[0].imass['Water']
    water.imass['H2O'] = max(0, needed)

H201 = bst.HXutility('H201', ins=R202-0, outs='', T=400+273.15)

M202 = bst.Mixer('M202', ins=(H201-0, H100_1-0), outs='', rigorous=True)
    
# R203_PRODUCTS = ['H2','CO','CO2','H2O', 'CH4']
R203 = biorefinery.WaterGasShiftReactor('R203', ins=M202-0, outs=('gas',), T=400+273.15, P=101325)

@H100_2.add_specification(run=True, args=[0.5])
def adjust_water_2_amount(sb_ratio):
    R203.run()
    water = H100_2.ins[0]
    needed = sb_ratio * feedstock.F_mass - R203.outs[0].imass['Water']
    water.imass['H2O'] = max(0, needed)
    
H202 = bst.HXutility('H202', ins=R203-0, outs='', T=150+273.15)

M203 = bst.Mixer('M203', ins=(H202-0, H100_2-0), outs='', rigorous=True)

R204 = biorefinery.WaterGasShiftReactor('R204', ins=M203-0, outs=('gas',), T=150+273.15, P=101325)

#%% H2A-style syngas conditioning and H2 separation (after HT/LT shift)
# Reference: H2A biomass-to-H2 — compress, cool, knock-out, PSA @ 370 psi & 43 C,
# then product H2 compression to 1015 psi.

_PSA_PSIA = 370
_PSA_PA = _PSA_PSIA * 6894.757
_PSA_T = 43 + 273.15
_H2_PSIA = 1015
_H2_PA = _H2_PSIA * 6894.757
_COMP_ETA = 0.85

# Syngas compression to PSA inlet pressure (3-stage, ~87% isentropic)
_P0 = 101325
_PR = (_PSA_PA / _P0) ** (1 / 3)
C401 = bst.IsentropicCompressor('C401', ins=R204-0, outs='', P=_P0 * _PR, eta=_COMP_ETA)
C402 = bst.IsentropicCompressor('C402', ins=C401-0, outs='', P=_P0 * _PR**2, eta=_COMP_ETA)
C403 = bst.IsentropicCompressor('C403', ins=C402-0, outs='psa_feed_gas', P=_PSA_PA, eta=_COMP_ETA)

H401 = bst.HXutility('H401', ins=C403-0, outs='cooled_psa_feed', T=_PSA_T)

# Knock-out drum (condensed water to deaerator / steam cycle — not wired yet)
F401 = bst.Flash('F401', ins=H401-0, outs=('psa_vapor', 'ko_water'), T=_PSA_T, P=_PSA_PA)

S401 = biorefinery.PSASeparator(
    'S401', ins=F401-0, outs=('hydrogen', 'psa_off_gas'),
    P_high=_PSA_PA,
    P_low=101325,
    T=_PSA_T,
    H2_recovery=0.88,
    H2_purity_dry=0.99,
    n_beds=4,
)

C404 = bst.IsentropicCompressor('C404', ins=S401-0, outs='hydrogen_product', P=_H2_PA, eta=_COMP_ETA)

system = bst.main_flowsheet.create_system()
