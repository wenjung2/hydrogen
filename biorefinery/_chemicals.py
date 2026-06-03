# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 12:00:02 2025

@author: IGB
"""


import thermosteam as tmo
import biosteam as bst
from thermosteam import Chemical, functional as fn
from biorefineries.cellulosic.chemicals import create_cellulosic_ethanol_chemicals

#%% 
# Constants

_cal2joule=4.184

def set_rho(single_phase_chemical, rho):
    V = fn.rho_to_V(rho, single_phase_chemical.MW)
    single_phase_chemical.V.add_model(V, top_priority=True)
    
#%% 
def create_H2_chemicals():
    chems=tmo.Chemicals([])

    H2 = tmo.Chemical('H2', phase='g')
    CO2 = tmo.Chemical('CO2')
    CH4 = tmo.Chemical('CH4', phase='g')
    
    MEA = tmo.Chemical('MEA', search_ID='Monoethanolamine')
    MeOH = tmo.Chemical('CH3OH')
    HCOOH = tmo.Chemical('HCOOH')
    
    Char = tmo.Chemical('Char', search_ID='carbon')
    
    Fe2O3 = tmo.Chemical('Fe2O3', search_ID='Fe2O3', phase='s')
    set_rho(Fe2O3, 1540)
    CuO = tmo.Chemical('CuO', search_ID='CuO', phase='s')
    set_rho(CuO, 1540)
    
    phase_change_chemicals = ['CO2', 'CH3OH', 'HCOOH']

    for chem in chems:
        if chem.ID in phase_change_chemicals: pass
        elif chem.locked_state: pass
        else: 
            # Set phase_ref to avoid missing model errors
            if chem.phase_ref == 'g':
                chem.at_state('g')
            if chem.phase_ref == 'l':
                chem.at_state('l')
            if chem.phase_ref == 's':
                chem.at_state('s')
    
    chems.append(H2)
    chems.append(CO2)
    chems.append(CH4)
    chems.append(MEA)
    chems.append(MeOH)
    chems.append(HCOOH)
    chems.append(Char)
    chems.append(Fe2O3)
    chems.append(CuO)
    cellulosic_ethanol_chems = create_cellulosic_ethanol_chemicals()
    chems.extend([i for i in cellulosic_ethanol_chems if i.ID not in chems])
    chems.compile()
    chems.set_synonym('Extract','Extractives')
    chems.set_synonym('CH3OH','MeOH')
    chems.set_synonym('C','Char')
    return chems
