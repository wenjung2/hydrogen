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

HTS_catalyst = tmo.Stream('HTS_catalyst', Fe2O3=1, units='kg/hr')
LTS_catalyst = tmo.Stream('LTS_catalyst', CuO=1, units='kg/hr')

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
@U101.add_specification(run=True, args=[83333.33333,0.2,0.349,0.227,0.207,0.045])
def set_feedstock_composition(feedstock_dry_flow, water_content, glucan_dry, xylan_dry, lignin_dry, ash_dry):
    cs = U101.ins[0]
    
    specified_components = ('Water', 'Glucan', 'Xylan', 'Lignin', 'Ash')
    other_components = [i.ID for i in cs.available_chemicals if i.ID not in specified_components]
    
    a = water_content
    b = glucan_dry
    c = xylan_dry
    d = lignin_dry
    e = ash_dry
    
    # new_water_mass = a
    dry_mass = 1-a
    new_glucan = b * (1-a)
    new_xylan = c * (1-a)
    new_lignin = d * (1-a)
    new_ash = e * (1-a)
    
    feedstock_flow = feedstock_dry_flow / (1-a)
    
    old_other_imass = {i:cs.imass[i] / sum([cs.imass[j] for j in other_components]) 
                       for i in other_components}
    new_other_mass_total = feedstock_flow * (1 - a - new_glucan - new_xylan - new_lignin - new_ash)
    new_other_mass = {i: new_other_mass_total * old_other_imass[i]
                       for i in other_components}
    
    # scaled by new flowrate
    updated_flows = {'Water': feedstock_flow * a,
                     'Glucan': feedstock_flow * new_glucan,
                     'Xylan': feedstock_flow * new_xylan,
                     'Lignin': feedstock_flow * new_lignin,
                     'Ash': feedstock_flow * new_ash,
                     **new_other_mass
                     }
                            
    cs.reset_flow(units='kg/hr', **updated_flows)



U102 = biorefinery.HandlingDryingSystem('U102', ins=(U101-0, '', ''), 
                                        outs=('dried_feed','water_air',''),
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

#%% Decompostion & Gasification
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
R203 = biorefinery.WaterGasShiftReactor('R203', ins=(M202-0, HTS_catalyst), outs=('gas', 'HTS_catalyst_spent'), T=400+273.15, P=101325)

@H100_2.add_specification(run=True, args=[0.5])
def adjust_water_2_amount(sb_ratio):
    R203.run()
    water = H100_2.ins[0]
    needed = sb_ratio * feedstock.F_mass - R203.outs[0].imass['Water']
    water.imass['H2O'] = max(0, needed)
    
H202 = bst.HXutility('H202', ins=R203-0, outs='', T=150+273.15)

M203 = bst.Mixer('M203', ins=(H202-0, H100_2-0), outs='', rigorous=True)

R204 = biorefinery.WaterGasShiftReactor('R204', ins=(M203-0, LTS_catalyst), outs=('gas', 'LTS_catalyst_spent'), T=150+273.15, P=101325)

#%% Carbon capture and compression
# 10.1016/j.resconrec.2022.106693
MEA_makeup = tmo.Stream('MEA_makeup', MEA=1)
A301_makeup_water = tmo.Stream('A301_makeup_water', H2O=1)

A301 = bst.AmineAbsorption('A301', ins=(R204-0, MEA_makeup, A301_makeup_water), outs=('', 'concentrated_CO2'), CO2_recovery=0.95)

C301 = bst.CO2Compression('C301', ins=A301-1, outs='compressed_CO2')

# BCL / NREL Area 300: water scrub + quench before compression (NREL/TP-510-37408, §7.3)
# Venturi + quench chamber simplified as HX + flash; liquid purge -> off-site wastewater.
_SCRUB_F = 140 + 273.15
H301 = bst.HXutility('H301', ins=A301-0, outs='syngas_to_scrub', T=_SCRUB_F, rigorous=True)
F301 = bst.Flash(
    'F301', ins=H301-0, outs=('scrubbed_syngas', 'scrub_wastewater'),
    T=_SCRUB_F, P=101325,
)

#%% H2A-style syngas conditioning and H2 separation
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
C401 = bst.IsentropicCompressor('C401', ins=F301-0, outs='', P=_P0 * _PR, eta=_COMP_ETA)
C402 = bst.IsentropicCompressor('C402', ins=C401-0, outs='', P=_P0 * _PR**2, eta=_COMP_ETA)
C403 = bst.IsentropicCompressor('C403', ins=C402-0, outs='psa_feed_gas', P=_PSA_PA, eta=_COMP_ETA)

H401 = bst.HXutility('H401', ins=C403-0, outs='cooled_psa_feed', T=_PSA_T)

# Knock-out drum (condensed water at PSA conditions; combined with scrub purge for off-site WWT)
F401 = bst.Flash('F401', ins=H401-0, outs=('psa_vapor', 'ko_water'), T=_PSA_T, P=_PSA_PA)

S401 = biorefinery.PSASeparator(
    'S401', ins=F401-0, outs=('hydrogen', 'psa_off_gas'),
    P_high=_PSA_PA,
    P_low=101325,
    T=_PSA_T,
    H2_recovery=0.88,
    H2_purity_dry=0.99,
    n_beds=4,)

# Compressors costs are zero; already included in PSA
@C401.add_specification(run=True)
def C401_no_cost():
    C401.run()
    C401.purchase_costs['Compressor(s)'] = 0
    C401.installed_costs['Compressor(s)'] = 0
    
@C402.add_specification(run=True)
def C402_no_cost():
    C402.run()
    C402.purchase_costs['Compressor(s)'] = 0
    C402.installed_costs['Compressor(s)'] = 0
    
@C403.add_specification(run=True)
def C403_no_cost():
    C403.run()
    C403.purchase_costs['Compressor(s)'] = 0
    C403.installed_costs['Compressor(s)'] = 0


C404 = bst.IsentropicCompressor('C404', ins=S401-0, outs='hydrogen', P=_H2_PA, eta=_COMP_ETA)

T401 = bst.StorageTank('T401', ins=C404-0, outs='hydrogen_product')

# 45Z credit is applied in HydrogenIncentivesTEA, not as stream sales revenue.
C301.outs[0].price = 0

hydrogen_for_credit = tmo.Stream('hydrogen_for_credit',
                                 NH3=1,
                                 T=25+273.15,
                                 P=101325)
U401 = bst.Duplicator('U401', ins=hydrogen_for_credit, outs='hydrogen_credit')
@U401.add_specification(run=True)
def get_H2_flow():
    R203.run_until(C404, inclusive=True)
    U401.ins[0].imass['NH3'] = C404.outs[0].F_mass


@R203.add_specification(run=True, args=[0.06]) # in g/kg H2; based on 10.1016/j.resconrec.2022.106693; 10.1016/j.biortech.2016.04.133
def adjust_catalyst_flow(catalyst_H2_ratio): # 10.1002/14356007.o13_o03
    R203.run_until(C404, inclusive=True)
    HTS_catalyst = R203.ins[1]
    HTS_catalyst.imass['Fe2O3'] = C404.outs[0].F_mass * catalyst_H2_ratio / 1000

@R204.add_specification(run=True, args=[0.02]) # in g/kg H2
def adjust_catalyst_2_flow(catalyst_H2_ratio):
    R204.run_until(C404, inclusive=True)
    LTS_catalyst = R204.ins[1]
    LTS_catalyst.imass['CuO'] = C404.outs[0].F_mass * catalyst_H2_ratio / 1000

#%% Facilities — BCL base case: off-site wastewater OPEX; PSA off-gas to combustor

M501 = bst.Mixer('M501', ins=(F301-1, F401-1), outs='wastewater_offsite')

natural_gas = tmo.Stream('natural_gas', CH4=1, units='kg/hr', price=biorefinery.price['natural_gas'])
lime_boiler = tmo.Stream('lime_boiler', Lime=1, units='kg/hr', price=biorefinery.price['FGD_lime'])
boiler_chems = tmo.Stream('boiler_chems', Ash=1, units='kg/hr', price=biorefinery.price['boiler_chemicals']) # modeled as ash
boiler_makeup_water = tmo.Stream('boiler_makeup_water', Water=1, units='kg/hr', price=biorefinery.price['makeup_process_water'])

# PSA off-gas (purge / tail gas) — fuel to boiler, not aqueous WWT (NREL Fig. 6, PSA off-gas ~23%)
M902 = bst.Mixer('M902', ins=(S401-1,), outs='total_gas_to_be_burned')
bt_solid_feed = tmo.Stream('bt_solid_feed', Water=0, units='kg/hr')

BT = bst.BoilerTurbogenerator(
    'BT',
    ins=(bt_solid_feed, M902-0, boiler_makeup_water, natural_gas, lime_boiler, boiler_chems),
    outs=('gas_emission', 'boiler_blowdown_water', 'ash'),
    satisfy_system_electricity_demand=True,
    natural_gas_price=0,
    ash_disposal_price=0)

BT.register_alias('CHP')

CWP = bst.ChilledWaterPackage('CWP')


class SafeCoolingTower(bst.CoolingTower):
    """Cooling tower that tolerates zero cooling-water utility load."""

    def _design(self):
        self._load_utility_agents()
        if not self.cooling_water_utilities:
            import warnings
            warnings.warn(
                f'{repr(self)}: no cooling_water heat utilities; '
                'skipping cooling tower design.',
                RuntimeWarning,
                stacklevel=2,
            )
            self.design_results['Flow rate'] = 0.
            self.makeup_water.mol[0] = 0.
            self.blowdown_water.mol[0] = 0.
            self.evaporation_water.mol[0] = 0.
            return
        super()._design()


CT = SafeCoolingTower('CT')
CT.ins[-1].price = biorefinery.price['cooling_tower_chemicals']

system_makeup_water_streams = (BT.ins[2], CT.ins[0], A301_makeup_water)
system_process_water_streams = (water_0, water_1, water_2)

PWC = bst.ProcessWaterCenter(
    'PWC',
    ins=('', '', '', ''),
    outs=('', 'process_water', 'discharged_water'),
    makeup_water_streams=system_makeup_water_streams,
    process_water_streams=system_process_water_streams)


get_flow_tpd = lambda: (feedstock.F_mass - feedstock.imass['Water']) * 24 / 907.185
plant_air_in = bst.Stream(
    'plant_air_in', phase='g', units='kg/hr',
    N2=0.79 * 1372608 * get_flow_tpd() / 2205,
    O2=0.21 * 1372608 * get_flow_tpd() / 2205,)

CIP_chems_in = tmo.Stream('CIP_chems_in', Ash=145 * get_flow_tpd() / 2205, units='kg/hr')

fire_water_in = tmo.Stream('fire_water_in', Water=8021 * get_flow_tpd() / 2205, units='kg/hr')

ADP = bst.AirDistributionPackage('ADP', ins=plant_air_in, outs='plant_air_out')

CIP = bst.CIPpackage('CIP', ins=CIP_chems_in, outs='CIP_chems_out')

FWT = bst.FireWaterTank('FWT', fire_water_flow_rate=fire_water_in.F_mass)

HXN = bst.HeatExchangerNetwork('HXN', cache_network=True)

#%%
sys_hydrogen = bst.main_flowsheet.create_system()
