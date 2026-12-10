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

def set_rho(single_phase_chemical, rho):
    V = fn.rho_to_V(rho, single_phase_chemical.MW)
    single_phase_chemical.V.add_model(V, top_priority=True)


def set_solid_thermo(chemical, cp_mass_kj_kgk):
    """Constant Cp solid (cp in kJ/kg/K) plus estimated H/S via Chemical.default()."""
    # Use the process-model Cp even when a database correlation is available;
    # otherwise the DFBR circulation is sized with one Cp while stream
    # enthalpies and the combustor balance use another.
    chemical.Cn.add_model(
        cp_mass_kj_kgk * chemical.MW,
        top_priority=True,
    )
    if chemical.get_missing_properties({'H', 'S'}):
        chemical.default()


def _bed_solid(ID, formula, rho, cp_mass_kj_kgk, search_ids=()):
    for search_ID in search_ids:
        try:
            chemical = tmo.Chemical(ID, search_ID=search_ID, phase='s')
            if not chemical.get_missing_properties({'Cn', 'H', 'S'}):
                set_rho(chemical, rho)
                set_solid_thermo(chemical, cp_mass_kj_kgk)
                return chemical
        except Exception:
            pass
    chemical = tmo.Chemical(ID, formula=formula, phase='s', search_db=False)
    set_rho(chemical, rho)
    set_solid_thermo(chemical, cp_mass_kj_kgk)
    return chemical

#%% 
def create_H2_chemicals():
    chems=tmo.Chemicals([])

    H2 = tmo.Chemical('H2', phase='g')
    # The cellulosic chemical set currently stores CO.Hf as -110.522 kJ/kmol
    # instead of approximately -110,525 kJ/kmol. Construct CO directly so
    # equilibrium and energy calculations use consistent ThermoSTEAM units.
    CO = tmo.Chemical('CO', phase='g')
    CO2 = tmo.Chemical('CO2')
    COS = tmo.Chemical('COS', search_ID='Carbonyl sulfide', phase='g')
    CH4 = tmo.Chemical('CH4', phase='g')
    C2H2 = tmo.Chemical('C2H2', phase='g')
    C2H4 = tmo.Chemical('C2H4', phase='g')
    C2H6 = tmo.Chemical('C2H6', phase='g')
    C6H6 = tmo.Chemical('C6H6', phase='g')
    C10H8 = tmo.Chemical('C10H8', phase='g')
    
    
    MEA = tmo.Chemical('MEA', search_ID='Monoethanolamine')
    MeOH = tmo.Chemical('CH3OH')
    HCOOH = tmo.Chemical('HCOOH')
    
    Char = tmo.Chemical('Char', search_ID='carbon')
    Olivine = _bed_solid(
        'Olivine', 'Mg2SiO4', rho=2900, cp_mass_kj_kgk=0.884,
        search_ids=('Forsterite', 'Mg2SiO4'),
    )
    MgO = _bed_solid(
        'MgO', 'MgO', rho=3580, cp_mass_kj_kgk=0.88,
        search_ids=('MgO',),
    )
    Al2O3 = _bed_solid(
        'Al2O3', 'Al2O3', rho=3950, cp_mass_kj_kgk=0.88,
        search_ids=('Aluminum oxide', 'Alumina'),
    )
    NiO = _bed_solid(
        'NiO', 'NiO', rho=6670, cp_mass_kj_kgk=0.59,
        search_ids=('Nickel oxide', 'Nickel(II) oxide'),
    )
    # Standard heats of formation [J/mol, numerically equal to kJ/kmol].
    # Explicit values are required even though these materials never enter the
    # gasifier; ThermoSTEAM otherwise propagates 0 * nan into every stream G/H.
    Al2O3.Hf = -1_675_700.0
    NiO.Hf = -239_700.0
    for catalyst in (Al2O3, NiO):
        catalyst.LHV = 0.0
        catalyst.HHV = 0.0

    Fe2O3 = tmo.Chemical('Fe2O3', search_ID='Fe2O3', phase='s')
    set_rho(Fe2O3, 1540)
    # Thermo leaves Hf/LHV/HHV unset; 0·nan poisons Stream.Hnet / LHV / HX & BT.
    Fe2O3.Hf = -824200  # kJ/kmol, α-Fe2O3 (hematite) at 298.15 K
    Fe2O3.LHV = 0.0  # noncombustible solid (HTS catalyst)
    Fe2O3.HHV = 0.0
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
    chems.append(CO)
    chems.append(CO2)
    chems.append(COS)
    chems.append(CH4)
    chems.append(C2H2)
    chems.append(C2H4)
    chems.append(C2H6)
    chems.append(C6H6)
    chems.append(C10H8)
    chems.append(MEA)
    chems.append(MeOH)
    chems.append(HCOOH)
    chems.append(Char)
    chems.append(Olivine)
    chems.append(MgO)
    chems.append(Al2O3)
    chems.append(NiO)
    chems.append(Fe2O3)
    chems.append(CuO)
    cellulosic_ethanol_chems = create_cellulosic_ethanol_chemicals()
    chems.extend([i for i in cellulosic_ethanol_chems if i.ID not in chems])
    chems.compile()
    chems.set_synonym('Extract','Extractives')
    chems.set_synonym('CH3OH','MeOH')
    chems.set_synonym('C','Char')
    return chems
