# -*- coding: utf-8 -*-
"""
Created on Tue May 12 10:43:51 2026

@author: IGB
"""


import numpy as np
from math import exp, pi, log, ceil
import biosteam as bst
import thermosteam as tmo
from biosteam import Stream, Unit, BinaryDistillation
from biosteam.units import HXutility, Mixer, SolidsSeparator, Compressor
from biosteam.units.decorators import cost
from biosteam.units.design_tools import size_batch
from biosteam.exceptions import DesignError, DesignWarning
from biosteam.units.design_tools.cost_index import CEPCI_by_year
from thermosteam import MultiStream
from thermosteam import separations
from biosteam.units.design_tools.geometry import cylinder_diameter_from_volume

Rxn = tmo.reaction.Reaction
ParallelRxn = tmo.reaction.ParallelReaction

from warnings import warn
import flexsolve as flx
from scipy.optimize import brentq
# %%
@cost(basis='Dry flow rate', ID='System', S=2000000/24, units='kg/hr', 
      CE=CEPCI_by_year[2002], cost=18840000, n=0.6, BM=1.7)
class HandlingDryingSystem(Unit):
    # auxiliary_unit_names = ('heat_exchanger',)
    _units = {'Dry flow rate': 'kg/hr'}
    
    _N_ins = 3
    _N_outs = 3
    
    @property
    def isplit(self):
        """[ChemicalIndexer] Componentwise split of feed to 0th outlet stream."""
        return self._isplit
    @property
    def split(self):
        """[Array] Componentwise split of feed to 0th outlet stream."""
        return self._isplit.data
    
    @property
    def natural_gas(self):
        """[Stream] Natural gas to satisfy steam and electricity requirements."""
        return self.ins[2]
    
    def _init(self, split, RH=0.80, H=20., length_to_diameter=25, T=343.15, P=10*101325,
              moisture_content=0.15, utility_agent='Natural gas', gas_composition=None,
              moisture_ID=None):
        self._isplit = self.chemicals.isplit(split)
        self.define_utility('Natural gas', self.natural_gas)
        self.P = P
        self.T = T
        self.RH = RH
        self.H = H
        self.gas_composition = [('N2', 0.79), ('O2', 0.21)] if gas_composition is None else gas_composition
        self.length_to_diameter = length_to_diameter
        self.moisture_content = moisture_content
        self.utility_agent = utility_agent
        self.moisture_ID = 'Water' if moisture_ID is None else moisture_ID
        
    @property
    def utility_agent(self):
        return self._utility_agent
    
    @utility_agent.setter
    def utility_agent(self, utility_agent):
        if utility_agent not in ('Natural gas', 'Steam'):
            raise ValueError(f"utility agent must be either 'Steam' or 'Natural gas'; not '{utility_agent}'")
        self._utility_agent = utility_agent

    def _get_moisture_vapor_pressure(self, T):
        chemical = self.thermo.chemicals[self.moisture_ID]
        return chemical.Psat(T)

    def _convert_air_mol_to_mass(self, n_air, gas_composition):
        mol_weight_air = 0.
        for chem, x in gas_composition:
            chem_mol_weight = self.thermo.chemicals[chem].MW
            mol_weight_air += x / chem_mol_weight
        return n_air / mol_weight_air

    def _run(self):
        wet_solids, dry_gas, natural_gas = self.ins
        dry_solids, hot_air, emissions = self.outs
        wet_solids.split_to(hot_air, dry_solids, self.split)
        tmo.separations.adjust_moisture_content(dry_solids, hot_air, self.moisture_content, self.moisture_ID)
        hot_air.P = dry_gas.P = self.P
        emissions.phase = dry_gas.phase = natural_gas.phase = hot_air.phase = 'g'
        design_results = self.design_results
        design_results['Evaporation'] = hot_air.F_mass

        # Calculate n_moisture_ID and n_evap_compounds
        n_moisture = hot_air.imol[self.moisture_ID]

        # Calculate y_moisture_ID
        Psat = self._get_moisture_vapor_pressure(self.T)
        P = self.P
        if Psat > P: 
            warn(
                f'saturated pressure of {self.moisture_ID} ({int(Psat)} Pa) '
                f'is greater than operating pressure ({int(P)} Pa)',
                category=DesignWarning,
            )
            Psat = P
        y_moisture = self.RH * Psat / P
        
        # Calculate total gas flow (molar basis)
        n_other = n_moisture * (1 - y_moisture) / y_moisture
        dry_gas.reset_flow(**dict(self.gas_composition), total_flow=n_other) # In kmol / hr
        hot_air.mol += dry_gas.mol
        dry_solids.T = hot_air.T = self.T
        emissions.T = self.T + 30.
        natural_gas.empty()
        emissions.empty()
        if self.utility_agent == 'Natural gas':
            LHV = self.chemicals.CH4.LHV
            def f(CH4):
                CO2 = CH4    
                H2O = 2. * CH4
                natural_gas.imol['CH4'] = CH4
                emissions.imol['CO2', 'H2O'] = [CO2, H2O]    
                duty = (dry_solids.H + hot_air.H + emissions.H) - (wet_solids.H + dry_gas.H + natural_gas.H)
                CH4 = duty / LHV
                return CH4
            flx.wegstein(f, 0., 1e-3)
        
    def _design(self):
        feed = self.ins[0]
        self.design_results['Dry flow rate'] = feed.F_mass - feed.imass['Water']                
        if self.utility_agent == 'Steam':
            self.add_heat_utility(self.H_out - self.H_in, self.T)



@cost(basis='Ash flow rate', ID='System', S=900, units='kg/hr', 
      CE=1000, cost=70000, n=0.42, BM=1.6)
class Cyclone(bst.Splitter):
    """
    Capital cost estimation is from Rules of thumb P417.
    
    """
    _units = {'Ash flow rate': 'kg/hr'}
    def __init__(self, ID='', ins=None, outs=(), split=None):
        super().__init__(ID=ID, ins=ins, outs=outs, split=split)
    def _run(self):
        super()._run()
    def _design(self):
        ash_stream, gas = self.outs
        self.design_results['Ash flow rate'] = ash_stream.imass['Ash']      


    

    
class DecompositionReactor(bst.Unit):
    """
    Aspen RYIELD-style decomposition: each biochemical is converted to
    elemental pools (C as Char, O as Water, H as H2/Water, N as NH3, S as H2S).
    No heat duty; no O2 generation.
    """
    _N_ins  = 1
    _N_outs = 1
 
    def __init__(self, ID, ins, outs):
        super().__init__(ID, ins, outs)
        self.reactions = tmo.ParallelReaction([
            # C6H10O5
            tmo.Reaction('Glucan -> 6Char + 5Water', reactant='Glucan', X=1.0),
            tmo.Reaction('Galactan -> 6Char + 5Water', reactant='Galactan', X=1.0),
            tmo.Reaction('Mannan -> 6Char + 5Water', reactant='Mannan', X=1.0),
            # C5H8O4
            tmo.Reaction('Xylan -> 5Char + 4Water', reactant='Xylan', X=1.0),
            tmo.Reaction('Arabinan -> 5Char + 4Water', reactant='Arabinan', X=1.0),
            # C8H8O3 (NREL lignin)
            tmo.Reaction('Lignin -> 8Char + 3Water + H2', reactant='Lignin', X=1.0),
            # C2H4O2 (acetic acid)
            tmo.Reaction('Acetate -> 2Char + 2Water', reactant='Acetate', X=1.0),
            # C12H22O11
            tmo.Reaction('Sucrose -> 12Char + 11Water', reactant='Sucrose', X=1.0),
            # C6H12O6 (extractives as glucose)
            tmo.Reaction('Extract -> 6Char + 6Water', reactant='Extract', X=1.0),
            # CH1.57O0.31N0.29S0.007 (NREL protein, per mol basis)
            tmo.Reaction(
                'Protein -> 1.57Char + 0.31Water + 0.033H2 + 0.29NH3 + 0.007H2S',
                reactant='Protein', X=1.0,
            ),
        ])
        
    def _run(self):
        feed = self.ins[0]
        out  = self.outs[0]
        out.copy_like(feed)
        self.reactions(out)
        # Include liquid so Water from RYIELD is not dropped (was 'L' vs only g,s)
        out.phases = ('g', 'l', 's')
        for comp in ('H2', 'NH3', 'H2S'):
            n = float(np.asarray(out.imol[comp]).sum())
            out.imol['g', comp] = n
        for comp in ('Char', 'Ash'):
            n = float(np.asarray(out.imol[comp]).sum())
            out.imol['s', comp] = n
        n = float(np.asarray(out.imol['Water']).sum())
        out.imol['l', 'Water'] = n
        out.imol['g', 'Water'] = 0
        out.imol['s', 'Water'] = 0


class GasifierFeedPreparer(bst.Unit):
    """
    Merge multiphase RYIELD + steam feed into a single gas-phase stream
    for EquilibriumReactor (avoids BioSTEAM phase_hook UnboundLocalError).
    """
    _N_ins = 1
    _N_outs = 1

    def _run(self):
        feed = self.ins[0]
        out = self.outs[0]
        totals = {}
        for ID in feed.chemicals.IDs:
            if ID == 'Ash':
                totals[ID] = 0.0
                continue
            try:
                totals[ID] = float(np.asarray(feed.imol[ID]).sum())
            except TypeError:
                totals[ID] = float(feed.imol[ID])
        out.empty()
        out.phase = 'g'
        out.T = feed.T
        out.P = feed.P
        for ID, n in totals.items():
            out.imol[ID] = n
    def _design(self):
        pass
    def _cost(self):
        pass





@cost(basis='Thermal input', ID='System', S=482.8*3600, units='MJ/hr', 
      CE=CEPCI_by_year[2007], cost=95000000, n=0.67, BM=1.0)
class EquilibriumGasifier(bst.Unit):
    """
    Gibbs-equilibrium gasifier (Aspen RGibbs surrogate).
    Cost is based on thermal input, from 10.1016/j.renene.2024.120259
    Calls BioSTEAM's ``minimize_Gibbs_free_energy`` directly with
    ``phase_hook=None`` to avoid the EquilibriumReactor phase_hook bug.
    """
    _units = {'Thermal input': 'MJ/hr'}
    _N_ins = 1
    _N_outs = 1

    def __init__(self, ID, ins, outs, products, T, P=101325,
                 method='differential evolution', duty_total=None):
        super().__init__(ID, ins, outs)
        self.products = tuple(products)
        self.T = T
        self.P = P
        self.method = method
        self.duty_total = duty_total

    def _run(self):
        from biosteam.units.design_tools.Gibbs_equilibrium_reaction import (
            minimize_Gibbs_free_energy,
        )
        feed = self.ins[0]
        out = self.outs[0]
        totals = {}
        for ID in feed.chemicals.IDs:
            try:
                totals[ID] = float(np.asarray(feed.imol[ID]).sum())
            except TypeError:
                totals[ID] = float(feed.imol[ID])
        out.empty()
        out.phase = 'g'
        out.T = self.T
        out.P = self.P
        for ID, n in totals.items():
            out.imol[ID] = n
        minimize_Gibbs_free_energy(
            out,
            IDs=list(self.products),
            method=self.method,
            phase_hook=None)
    def _design(self):
        self.design_results['Thermal input'] = self.duty_total




@cost(basis='Syngas flowrate', ID='System', S=1046.06*3600, units='kg/hr', 
      CE=CEPCI_by_year[2007], cost=9540000, n=0.67, BM=1.0)
class WaterGasShiftReactor(bst.Unit):
    """
    Stoichiometric equilibrium reactor for the water-gas shift reaction:
        CO + H2O <-> CO2 + H2
    Mirrors Aspen Plus REquil behavior.
    Cost is based on thermal input, from 10.1016/j.renene.2024.120259
    """
    _units = {'Syngas flowrate': 'kg/hr'}
    
    _N_ins = 1
    _N_outs = 1

    def _init(self, T, P):
        self.T = T
        self.P = P
        
    def _K_eq(self, T):
        """
        Equilibrium constant from van't Hoff equation.
        Reference values for WGS: CO + H2O <-> CO2 + H2
        """
        R = 8.314  # J/mol/K
        dH_rxn_298 = -41100  # J/mol  (exothermic)
        dG_rxn_298 = -28600  # J/mol
        K_298 = np.exp(-dG_rxn_298 / (R * 298.15))
        # Van't Hoff (constant ΔH assumption)
        K_T = K_298 * np.exp(-dH_rxn_298 / R * (1/T - 1/298.15))
        return K_T
    
    def _K_eq_SMR(self, T):
        """
        Steam methane reforming: CH4 + H2O <-> CO + 3H2
        """
        R = 8.314
        dH_rxn_298 = 206000   # J/mol endothermic
        dG_rxn_298 = 142000   # J/mol
        K_298 = np.exp(-dG_rxn_298 / (R * 298.15))
        K_T = K_298 * np.exp(-dH_rxn_298 / R * (1/T - 1/298.15))
        return K_T
    
    def _run(self):
        feed = self.ins[0]
        out = self.outs[0]
        out.copy_like(feed)
        out.T = self.T
        out.P = self.P

        # Molar flows
        n_CO  = feed.imol['CO']
        n_H2O = feed.imol['Water']
        n_CO2 = feed.imol['CO2']
        n_H2  = feed.imol['H2']
        n_CH4 = feed.imol['CH4']

        K_wgs = self._K_eq(self.T)
        K_smr = self._K_eq_SMR(self.T)

        # Solve two reactions simultaneously:
        # WGS: CO + H2O <-> CO2 + H2        extent = xi1
        # SMR: CH4 + H2O <-> CO + 3H2       extent = xi2
        #
        # n_CO'  = n_CO  - xi1 + xi2
        # n_H2O' = n_H2O - xi1 - xi2
        # n_CO2' = n_CO2 + xi1
        # n_H2'  = n_H2  + xi1 + 3*xi2
        # n_CH4' = n_CH4 - xi2
        # n_tot' = n_tot + 2*xi2  (SMR increases moles, WGS is iso-molar)

        from scipy.optimize import fsolve

        n_tot = n_CO + n_H2O + n_CO2 + n_H2 + n_CH4

        def equations(x):
            xi1, xi2 = x
            nCO  = n_CO  - xi1 + xi2
            nH2O = n_H2O - xi1 - xi2
            nCO2 = n_CO2 + xi1
            nH2  = n_H2  + xi1 + 3*xi2
            nCH4 = n_CH4 - xi2
            ntot = nCO + nH2O + nCO2 + nH2 + nCH4

            if any(n < -1e-6 for n in [nCO, nH2O, nCO2, nH2, nCH4]):
                return [1e10, 1e10]

            P = self.P / 101325  # atm
            eq1 = (nCO2 * nH2) / (max(nCO, 1e-10) * max(nH2O, 1e-10)) - K_wgs
            eq2 = (nCO * nH2**3) / (max(nCH4, 1e-10) * max(nH2O, 1e-10)) * (P / ntot)**2 - K_smr
            return [eq1, eq2]

        # Determine forward/reverse direction from K vs current state
        # Current reaction quotient Q for WGS:
        Q_wgs = (n_CO2 * n_H2) / (max(n_CO, 1e-10) * max(n_H2O, 1e-10))
        
        # If Q < K: forward reaction (xi1 > 0), CO being consumed
        # If Q > K: reverse reaction (xi1 < 0), CO2 being consumed
        if Q_wgs < K_wgs:
            xi1_0 = min(n_CO, n_H2O) * 0.5   # forward WGS
        else:
            xi1_0 = -min(n_CO2, n_H2) * 0.1  # reverse WGS

        xi2_0 = min(n_CH4, n_H2O) * 0.01  # SMR always forward (endothermic, small at low T)

        # Bound the solution physically
        xi1_min = -min(n_CO2, n_H2)        # reverse WGS limited by CO2 and H2
        xi1_max =  min(n_CO,  n_H2O)       # forward WGS limited by CO and H2O
        xi2_min = 0                         # SMR always forward
        xi2_max = min(n_CH4, n_H2O)        # SMR limited by CH4 and H2O

        try:
            from scipy.optimize import brentq
            
            # Solve xi2 (SMR) first — at 400°C K_smr is small, xi2 ≈ 0
            # Then solve xi1 (WGS) given xi2
            xi2 = 0  # SMR negligible at 400°C (endothermic, K<<1)
            
            def wgs_only(xi1):
                nCO2 = n_CO2 + xi1
                nH2  = n_H2  + xi1
                nCO  = n_CO  - xi1
                nH2O = n_H2O - xi1
                return (nCO2 * nH2) / (max(nCO, 1e-10) * max(nH2O, 1e-10)) - K_wgs
            
            xi1 = brentq(wgs_only, xi1_min * 0.999, xi1_max * 0.999, xtol=1e-8)
            
            # Now solve SMR given xi1
            if K_smr > 1e-3:  # only solve SMR if meaningful
                def smr_only(xi2):
                    nCO  = n_CO  - xi1 + xi2
                    nH2O = n_H2O - xi1 - xi2
                    nH2  = n_H2  + xi1 + 3*xi2
                    nCH4 = n_CH4 - xi2
                    ntot = nCO + nH2O + n_CO2 + xi1 + nH2 + nCH4
                    P    = self.P / 101325
                    return (nCO * nH2**3) / (max(nCH4,1e-10) * max(nH2O,1e-10)) * (P/ntot)**2 - K_smr
                
                xi2_max_safe = min(n_CH4, n_H2O - xi1) * 0.999
                if xi2_max_safe > 0:
                    try:
                        xi2 = brentq(smr_only, 0, xi2_max_safe, xtol=1e-8)
                    except:
                        xi2 = 0

        except Exception as e:
            xi1 = xi1_0
            xi2 = 0

        # Clip to physical bounds
        xi1 = np.clip(xi1, xi1_min, xi1_max)
        xi2 = np.clip(xi2, 0, xi2_max)

        out.imol['CO']    = n_CO  - xi1 + xi2
        out.imol['Water'] = n_H2O - xi1 - xi2
        out.imol['CO2']   = n_CO2 + xi1
        out.imol['H2']    = n_H2  + xi1 + 3*xi2
        out.imol['CH4']   = n_CH4 - xi2
        
    def _design(self):
        syngas = self.ins[0]
        self.design_results['Syngas flowrate'] = syngas.F_mass
        self.add_heat_utility(self.Hnet, self.T)


@cost(basis='H2 product flow', ID='PSA system', S=32.52, units='kg/s',
      CE=CEPCI_by_year[2007], cost=34.36e6, n=0.6, BM=1.5)
class PSASeparator(bst.Unit):
    """
    Pressure swing adsorption (PSA) for H2 purification from shifted syngas.

    Surrogate of the H2A block: feed near 370 psia & 43 C, activated-carbon
    style sharp split — configurable H2 recovery and dry product purity.

    Parameters
    ----------
    P_high : float
        Adsorption / feed pressure [Pa]. Defaults to inlet stream P.
    P_low : float
        Desorption (purge) pressure [Pa]; used for vacuum-duty estimate.
    T : float
        Operating temperature [K]; defaults to inlet T.
    H2_recovery : float
        Fraction of inlet H2 moles sent to the hydrogen product (0–1).
    H2_purity_dry : float
        Target dry-basis H2 mole fraction in product (e.g. 0.99 for H2A).
    n_beds : int
        Number of parallel beds (H2 PSA commonly 4–6).
    void_fraction : float
        Bed void fraction for volume sizing.
    adsorbent_density : float
        Bulk adsorbent density [kg/m3].
    cycle_time : float
        Cycle time [min] (adsorption + blowdown + purge + repressurization).
    """
    _N_ins = 1
    _N_outs = 2
    _units = {
        'H2 product flow': 'kg/s',
        'Syngas feed flow': 'kg/hr',
        'Number of beds': '-',
        'Bed volume per bed': 'm^3',
        'Total adsorbent mass': 'kg',
        'H2 recovery': '-',
        'H2 purity (dry)': '-',
        'Vacuum duty (est.)': 'kW',
    }

    def __init__(
        self,
        ID,
        ins,
        outs,
        P_high=None,
        P_low=101325,
        T=None,
        H2_recovery=0.88,
        H2_purity_dry=0.99,
        n_beds=4,
        void_fraction=0.40,
        adsorbent_density=550,
        cycle_time=10.0,
    ):
        super().__init__(ID, ins, outs)
        self.P_high = P_high
        self.P_low = P_low
        self.T = T
        self.H2_recovery = H2_recovery
        self.H2_purity_dry = H2_purity_dry
        self.n_beds = int(n_beds)
        self.void_fraction = void_fraction
        self.adsorbent_density = adsorbent_density
        self.cycle_time = cycle_time

    def _run(self):
        feed = self.ins[0]
        product, tail = self.outs
        product.copy_like(feed)
        tail.copy_like(feed)
        product.phase = tail.phase = 'g'

        P = self.P_high if self.P_high is not None else feed.P
        T = self.T if self.T is not None else feed.T
        product.T = tail.T = T
        product.P = tail.P = P

        n_H2 = float(feed.imol['H2'])
        n_H2_prod = n_H2 * self.H2_recovery
        n_H2_tail = n_H2 - n_H2_prod

        product.imol['H2'] = n_H2_prod
        tail.imol['H2'] = n_H2_tail

        # Non-H2 to tail; optional trace slip in product to approach purity target
        non_H2_feed = 0.0
        for ID in feed.chemicals.IDs:
            if ID == 'H2':
                continue
            n = float(feed.imol[ID])
            non_H2_feed += n
            tail.imol[ID] = n
            product.imol[ID] = 0.0

        purity = self.H2_purity_dry
        if purity < 1.0 and n_H2_prod > 0 and non_H2_feed > 0:
            # n_imp / (n_H2 + n_imp) = 1 - purity  =>  n_imp = n_H2 * (1-purity) / purity
            n_imp_max = n_H2_prod * (1.0 - purity) / purity
            n_imp = min(non_H2_feed, n_imp_max)
            # Allocate slip proportionally by inlet impurity flows
            for ID in feed.chemicals.IDs:
                if ID == 'H2':
                    continue
                n = float(feed.imol[ID])
                if non_H2_feed <= 0:
                    continue
                slip = n_imp * n / non_H2_feed
                product.imol[ID] = slip
                tail.imol[ID] = n - slip

    def _design(self):
        feed = self.ins[0]
        product = self.outs[0]
        P = self.P_high if self.P_high is not None else feed.P
        T = self.T if self.T is not None else feed.T
        R = 8.314462618  # J/mol/K

        # Ideal-gas bed volume per vessel (contact on half-cycle)
        n_total = max(feed.F_mol, 1e-6)  # kmol/hr
        V_m3_per_bed = (
            n_total * 1000 * R * T / P * (self.cycle_time / 60 / 2)
            / max(self.n_beds, 1) / self.void_fraction
        )
        V_ads = V_m3_per_bed * self.n_beds * (1.0 - self.void_fraction)
        m_ads = V_ads * self.adsorbent_density

        dry_prod = product.F_mol - product.imol['Water'] - max(product.imol['H2O'], 0)
        y_H2_dry = float(product.imol['H2']) / dry_prod if dry_prod > 0 else 0.0

        # Rough vacuum power: isothermal compression work estimate for blowdown
        # W ~ n_tail * R * T * ln(P_high/P_low) / eta, scaled by cycles/hr
        tail = self.outs[1]
        n_tail = max(tail.F_mol, 1e-6)
        eta_vac = 0.70
        if P > self.P_low:
            W_kJ_hr = (
                n_tail * 1000 * R * T * np.log(P / self.P_low) / eta_vac
                * (60 / self.cycle_time)
            )
        else:
            W_kJ_hr = 0.0
        vacuum_kW = W_kJ_hr / 3600

        Design = self.design_results
        Design['H2 product flow'] = product.imass['H2'] / 3600
        Design['Syngas feed flow'] = feed.F_mass
        Design['Number of beds'] = self.n_beds
        Design['Bed volume per bed'] = V_m3_per_bed
        Design['Total adsorbent mass'] = m_ads
        Design['H2 recovery'] = self.H2_recovery
        Design['H2 purity (dry)'] = y_H2_dry
        Design['Vacuum duty (est.)'] = vacuum_kW
        if vacuum_kW > 0:
            self.power_utility.consumption = vacuum_kW

    def _cost(self):
        pass


from scipy.optimize import minimize
from scipy.linalg import lstsq
# BioSTEAM doesn't have a native Gibbs reactor, so we implement it
# using the equilibrium approach via tmo.chemicals + scipy minimization.
#
# The Gibbs reactor minimizes:
#   G = Σ ni × (μi° + RT ln(pi/P))
# subject to elemental balance constraints.
 
class GibbsGasifier(bst.Unit):
    """
    Stage 2: Gibbs free energy minimization gasifier.
 
    Finds equilibrium composition at specified T and P by minimizing
    total Gibbs free energy subject to elemental mass balances.
 
    Parameters
    ----------
    T : float   Gasifier temperature, K  (default: 1123 K = 850°C)
    P : float   Gasifier pressure, Pa    (default: 25 bar)
    ER : float  Equivalence ratio        (default: 0.25 for O2-blown)
    steam_to_biomass : float             (default: 0.4 kg/kg dry)
    """
 
    _N_ins  = 3   # [decomposed_biomass, oxygen, steam]
    _N_outs = 1   # [raw_syngas]
 
    def __init__(self, ID, ins, outs,
                 T=1123.15, P=25e5, ER=0.25, steam_to_biomass=0.4):
        super().__init__(ID, ins, outs)
        self.T = T
        self.P = P
        self.ER = ER
        self.steam_to_biomass = steam_to_biomass
 
    def _run(self):
        decomp_out, O2_in, steam_in = self.ins
        syngas = self.outs[0]
 
        # ── Set O2 and steam flows based on feed ─────────────────────
        # Stoichiometric O2 for complete combustion of C:
        #   C + O2 → CO2  → need 1 mol O2 per mol C
        n_C    = decomp_out.imol['C']
        n_H2   = decomp_out.imol['H2']
        n_H2O  = decomp_out.imol['H2O']
 
        # O2 for ER=0.25 (sub-stoichiometric — gasification regime)
        O2_stoich     = n_C + n_H2/2          # mol/hr
        O2_in.imol['O2'] = O2_stoich * self.ER
 
        # Steam addition
        dry_feed_kg_hr = (decomp_out.imass['C'] +
                          decomp_out.imass.get('H2', 0))
        steam_in.imol['H2O'] = (dry_feed_kg_hr * self.steam_to_biomass
                                 / 18.015 * 1000)  # mol/hr
 
        # ── Build total inlet composition for Gibbs minimization ─────
        # Species considered at equilibrium: H2, CO, CO2, CH4, H2O, N2, H2S
        # Elements: C, H, O, N, S
        GAS_SPECIES = ['H2', 'CO', 'CO2', 'CH4', 'H2O', 'N2', 'H2S']
 
        # Elemental balance from all inlets
        elem_balance = self._get_elemental_balance(
            [decomp_out, O2_in, steam_in], GAS_SPECIES
        )
 
        # ── Gibbs minimization ────────────────────────────────────────
        n_eq = self._gibbs_minimize(elem_balance, GAS_SPECIES,
                                    self.T, self.P)
 
        # ── Set outlet ───────────────────────────────────────────────
        syngas.empty()
        for sp, n in zip(GAS_SPECIES, n_eq):
            syngas.imol[sp] = max(0.0, n)
 
        # Char: unreacted carbon (tracked as solid)
        char_C = max(0.0, n_C - syngas.imol['CO'] - syngas.imol['CO2']
                     - syngas.imol['CH4'])
        syngas.imol['C'] = char_C * 0.05   # ~5% char carryover
 
        syngas.T = self.T
        syngas.P = self.P
        syngas.phase = 'g'
 
    def _get_elemental_balance(self, streams, gas_species):
        """Compute total C, H, O, N, S atoms from all inlet streams."""
        elements = {'C': 0.0, 'H': 0.0, 'O': 0.0, 'N': 0.0, 'S': 0.0}
 
        ATOM_COUNTS = {
            # species: {element: count}
            'C':    {'C': 1},
            'H2':   {'H': 2},
            'H2O':  {'H': 2, 'O': 1},
            'O2':   {'O': 2},
            'CO':   {'C': 1, 'O': 1},
            'CO2':  {'C': 1, 'O': 2},
            'CH4':  {'C': 1, 'H': 4},
            'N2':   {'N': 2},
            'H2S':  {'H': 2, 'S': 1},
        }
 
        for stream in streams:
            for sp, atom_map in ATOM_COUNTS.items():
                try:
                    n = stream.imol[sp]
                    for elem, count in atom_map.items():
                        elements[elem] += n * count
                except Exception:
                    pass
 
        return elements
 
    def _gibbs_minimize(self, elem_balance, species, T, P):
        """
        Minimize Gibbs free energy subject to elemental constraints.
 
        Uses Lagrange multiplier method via scipy.optimize.minimize.
        G°f values from NIST-JANAF thermochemical tables (kJ/mol at T).
        """
        R = 8.314e-3   # kJ/(mol·K)
 
        # ── Standard Gibbs free energies of formation at T (kJ/mol) ──
        # Computed as G°f(T) = H°f(298) - T×S°(T) using Shomate equations
        # Values below are approximate at 1123 K (850°C)
        # Source: NIST-JANAF, Turns "Introduction to Combustion"
        Gf0_at_T = {
            'H2':  -self._shomate_G('H2', T),
            'CO':  -self._shomate_G('CO', T),
            'CO2': -self._shomate_G('CO2', T),
            'CH4': -self._shomate_G('CH4', T),
            'H2O': -self._shomate_G('H2O', T),
            'N2':  -self._shomate_G('N2', T),
            'H2S': -self._shomate_G('H2S', T),
        }
 
        # Total moles (initial guess: equipartition)
        n_total_guess = sum(elem_balance.values()) / 3.0
 
        # Elemental constraint matrix A: A[e, s] = atoms of element e in species s
        ELEMENTS = ['C', 'H', 'O', 'N', 'S']
        ATOM_MATRIX = {
            'H2':  [0, 2, 0, 0, 0],
            'CO':  [1, 0, 1, 0, 0],
            'CO2': [1, 0, 2, 0, 0],
            'CH4': [1, 4, 0, 0, 0],
            'H2O': [0, 2, 1, 0, 0],
            'N2':  [0, 0, 0, 2, 0],
            'H2S': [0, 2, 0, 0, 1],
        }
 
        A = np.array([ATOM_MATRIX[sp] for sp in species]).T  # (5 × 7)
        b = np.array([elem_balance.get(e, 0.0) for e in ELEMENTS])
 
        # ── Objective: minimize total Gibbs free energy ──────────────
        def gibbs_total(n_vec):
            n_vec = np.maximum(n_vec, 1e-10)
            n_sum = n_vec.sum()
            G = 0.0
            for i, sp in enumerate(species):
                mu = Gf0_at_T[sp] + R * T * np.log(n_vec[i] / n_sum * P / 101325)
                G += n_vec[i] * mu
            return G
 
        def gibbs_grad(n_vec):
            n_vec = np.maximum(n_vec, 1e-10)
            n_sum = n_vec.sum()
            grad = np.zeros(len(species))
            for i, sp in enumerate(species):
                grad[i] = (Gf0_at_T[sp]
                           + R * T * (np.log(n_vec[i] / n_sum * P / 101325) + 1)
                           - R * T * n_vec[i] / n_sum)
            return grad
 
        # Elemental balance constraints: A @ n = b
        constraints = {
            'type': 'eq',
            'fun':  lambda n: A @ n - b,
        }
        bounds = [(1e-10, None)] * len(species)
 
        # Initial guess: from stoichiometric combustion with 30% conversion
        n0 = np.ones(len(species)) * max(n_total_guess / len(species), 0.1)
 
        result = minimize(
            gibbs_total, n0, jac=gibbs_grad,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 1000, 'disp': False}
        )
 
        if not result.success:
            # Fallback: use empirical syngas composition
            return self._empirical_syngas_fallback(b, species)
 
        return result.x
 
    def _shomate_G(self, species, T):
        """
        Approximate G°f(T) in kJ/mol using Shomate-like polynomial.
        Values validated against NIST WebBook at 800–1200 K.
        G°f(T) = H°f(298) - T × S°(298) + integral(Cp dT) - T×integral(Cp/T dT)
        Simplified here as linear in T for computational efficiency.
        """
        # G°f at 298 K (kJ/mol) and dG/dT (kJ/mol/K) from NIST
        # G(T) ≈ G(298) + dG/dT × (T - 298)
        SHOMATE = {
            # species: (G0_298_kJ_mol, dG_dT_kJ_mol_K)
            'H2':  (0.0,      -0.1306),
            'CO':  (-137.17,  -0.0877),
            'CO2': (-394.36,  -0.0044),
            'CH4': (-50.75,   -0.0760),
            'H2O': (-228.57,  -0.0443),
            'N2':  (0.0,      -0.1917),
            'H2S': (-33.44,   -0.1047),
        }
        G0, dGdT = SHOMATE.get(species, (0.0, -0.1))
        return G0 + dGdT * (T - 298.15)
 
    def _empirical_syngas_fallback(self, elem_balance, species):
        """
        Fallback syngas composition from NREL gasification data.
        Mole fractions (dry basis) from Phillips et al. 2007 Table B-1.
        Scaled to match elemental balance.
        """
        DRY_MOLE_FRAC = {
            'H2': 0.370, 'CO': 0.430, 'CO2': 0.150,
            'CH4': 0.030, 'H2O': 0.0, 'N2': 0.015, 'H2S': 0.005
        }
        # Scale to C balance
        C_atoms = elem_balance.get('C', 1.0)
        C_per_mol = 0.43 + 0.15 + 0.03   # CO + CO2 + CH4 per total mol
        n_total = C_atoms / C_per_mol if C_per_mol > 0 else 1.0
 
        return np.array([DRY_MOLE_FRAC.get(sp, 0.0) * n_total
                         for sp in species])
 
 
# =============================================================================
# 4. CH4 / TAR KINETIC CORRECTION (Stage 3)
# =============================================================================
# Gibbs equilibrium overpredicts CO and H2, underpredicts CH4.
# Correction factors from Nikoo & Mahinpey (2008) and
# Doherty et al. (2009) — fitted to fluidized bed data.
#
# Correction approach:
#   CH4_actual = CH4_gibbs × f_CH4(T, ER)
#   CO_actual  = CO_gibbs  - delta_C_from_CH4_correction
#   (elemental balance maintained throughout)
 
class KineticCorrectionReactor(bst.Unit):
    """
    Stage 3: Correct Gibbs output for CH4/tar under-prediction.
 
    Applies empirical correction factors as a function of gasifier
    temperature and equivalence ratio.
 
    Correction factors from Nikoo & Mahinpey (2008) Table 4,
    validated for fluidized bed biomass gasification 700–900°C.
 
    For entrained flow (>1000°C), CH4 correction is smaller
    because equilibrium is more closely approached at high T.
    """
    _N_ins  = 1
    _N_outs = 1
 
    def __init__(self, ID, ins, outs,
                 gasifier_T=1123.15,
                 gasifier_type='fluidized_bed'):
        super().__init__(ID, ins, outs)
        self.gasifier_T    = gasifier_T
        self.gasifier_type = gasifier_type
 
    def _run(self):
        syngas_raw      = self.ins[0]
        syngas_corrected = self.outs[0]
        syngas_corrected.copy_like(syngas_raw)
 
        T = self.gasifier_T
 
        # ── CH4 correction factor f_CH4 ──────────────────────────────
        # At equilibrium, virtually no CH4 exists above 900°C.
        # Measured data shows 2–8 mol% CH4 even at 850°C (fluidized bed).
        # f_CH4 = ratio of actual/equilibrium CH4 mole fraction.
        # From Nikoo & Mahinpey (2008) Eq. 14:
        #   f_CH4 = exp(a + b/T)   where T in K
        #   Fluidized bed: a = -1.56, b = 2890
        #   Entrained flow: a = -3.10, b = 2890 (lower CH4 at higher T)
 
        if self.gasifier_type == 'entrained_flow':
            a, b = -3.10, 2890.0
        else:  # fluidized bed (default, more common for biomass)
            a, b = -1.56, 2890.0
 
        f_CH4 = np.exp(a + b / T)
        f_CH4 = np.clip(f_CH4, 1.0, 12.0)   # physical bounds
 
        # Apply correction: increase CH4 at expense of CO + H2
        n_CH4_gibbs    = syngas_corrected.imol['CH4']
        n_CH4_actual   = n_CH4_gibbs * f_CH4
        delta_CH4      = n_CH4_actual - n_CH4_gibbs
 
        # Each extra mol CH4 removes 1 mol C from CO pool
        # and 2 mol H2 from H2 pool (approximate)
        n_CO_new  = max(0.0, syngas_corrected.imol['CO']  - delta_CH4)
        n_H2_new  = max(0.0, syngas_corrected.imol['H2']  - 2 * delta_CH4)
 
        syngas_corrected.imol['CH4'] = n_CH4_actual
        syngas_corrected.imol['CO']  = n_CO_new
        syngas_corrected.imol['H2']  = n_H2_new
 
        # ── Tar correction ────────────────────────────────────────────
        # Tar yield as fraction of dry feed carbon:
        # Fluidized bed at 850°C: ~2–5 g/Nm³ (Milne et al. 1998)
        # Represented as benzene proxy: C6H6O (cresol-like)
        # Removes ~1% of C from syngas to tar
        n_C_syngas = (syngas_corrected.imol['CO']
                      + syngas_corrected.imol['CO2']
                      + syngas_corrected.imol['CH4'])
        tar_frac = 0.015 if self.gasifier_type == 'fluidized_bed' else 0.005
        n_tar_C  = n_C_syngas * tar_frac
 
        # Reduce CO proportionally for tar formation
        syngas_corrected.imol['CO'] = max(
            0.0, syngas_corrected.imol['CO'] - n_tar_C
        )
 
        # Store correction metadata for reporting
        self._f_CH4    = f_CH4
        self._delta_CH4 = delta_CH4
        self._tar_C     = n_tar_C
 
 
