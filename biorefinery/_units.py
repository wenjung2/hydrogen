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

from warnings import warn, catch_warnings, filterwarnings
import flexsolve as flx
from scipy.optimize import brentq

_lb_per_kg = 2.20462

_Btu_per_kJ = 0.947817


#%%
class HeatIntegratedDrumDryer(bst.DrumDryer):
    """Drum dryer whose thermal load is eligible for process heat recovery.

    ``bst.DrumDryer`` adds its steam directly to the dryer, which prevents the
    BioSTEAM heat-exchanger-network facility from recognizing the drying load.
    This subclass leaves the dryer material balance, operating temperature,
    sizing, and inherited cost correlation unchanged, but represents the same
    gross duty through an auxiliary exchanger.  The HXN can therefore supply
    part of the duty with hot process streams and leaves only the residual duty
    for the steam system.
    """
    auxiliary_unit_names = ('heat_exchanger',)
    _units = bst.DrumDryer._units.copy()
    _units.update({
        'Gross drying duty': 'GJ/hr',
    })

    def _init(self, *args, **kwargs):
        super()._init(*args, **kwargs)
        self.heat_exchanger = HXutility(
            None, None, None, thermo=self.thermo,
        )

    def _design(self):
        super()._design()
        gross_duty = max(0.0, self.H_out - self.H_in)
        self.design_results['Gross drying duty'] = gross_duty / 1e6

        # Remove the parent's direct steam utility. The identical duty is
        # recreated below on a real auxiliary HX and must not be counted twice.
        self.heat_utilities.clear()
        self.heat_exchanger.simulate_as_auxiliary_exchanger(
            self.ins,
            self.outs,
            duty=gross_duty,
            vle=False,
            hxn_ok=True,
        )


class _SolidsStreamUtils:
    @staticmethod
    def is_multiphase(stream):
        phases = getattr(stream, 'phases', None)
        return phases is not None and len(phases) > 1

    @classmethod
    def solid_mol(cls, stream, ID):
        if cls.is_multiphase(stream):
            return float(np.asarray(stream.imol['s', ID]).sum())
        return float(np.asarray(stream.imol[ID]).sum())

    @classmethod
    def solid_mass(cls, stream, ID):
        if ID not in stream.chemicals.IDs:
            return 0.0
        if cls.is_multiphase(stream):
            return float(np.asarray(stream.imass['s', ID]).sum())
        return float(stream.imass[ID])

    @classmethod
    def stream_imol_total(cls, stream, ID):
        if ID not in stream.chemicals.IDs:
            return 0.0
        try:
            return float(np.asarray(stream.imol[ID]).sum())
        except (KeyError, TypeError, ValueError):
            return 0.0

    @classmethod
    def split_entrained_solids(cls, feed, gas, solids, IDs, recovery):
        gas.copy_like(feed)
        solids.empty()
        solids.phase = 's'
        solids.T = feed.T
        solids.P = feed.P
        multiphase = cls.is_multiphase(feed)
        if multiphase and 's' not in feed.phases:
            return
        for ID in IDs:
            if ID not in feed.chemicals.IDs:
                continue
            n = cls.solid_mol(feed, ID)
            if n <= 0.0:
                continue
            recovered = n * recovery
            solids.imol[ID] = recovered
            if multiphase:
                gas.imol['s', ID] = n - recovered
            else:
                gas.imol[ID] = n - recovered
        if multiphase:
            gas.reduce_phases()



@cost(basis='Inlet flow rate', ID='Cyclone', S=47.85 * 3600,
      units='m3/hr', CE=CEPCI_by_year[2013], cost=0.25e6 * 1.1,
      n=0.8, BM=1.0) # based on 10.1016/j.enconman.2016.04.073
class GasifierPrimaryCyclone(bst.Unit):
    """BCL S-201 surrogate: separate char + olivine + ash from raw syngas."""
    _N_ins = 1
    _N_outs = 2
    _units = {'Inlet flow rate': 'm3/hr'}

    def __init__(self, ID, ins, outs, solids_recovery=0.999, *,
                 cost_in_gasifier_package=False):
        super().__init__(ID, ins, outs)
        self.solids_recovery = float(solids_recovery)
        self.solids_IDs = ('Olivine', 'Char', 'Ash', 'MgO')
        self.cost_in_gasifier_package = cost_in_gasifier_package

    def _cost(self):
        if not self.cost_in_gasifier_package:
            self._decorated_cost()

    def _run(self):
        _SolidsStreamUtils.split_entrained_solids(
            self.ins[0], *self.outs, self.solids_IDs, self.solids_recovery,
        )

    def _design(self):
        self.design_results['Solids loading'] = sum(
            _SolidsStreamUtils.solid_mass(self.ins[0], ID)
            for ID in self.solids_IDs)
        feed = self.ins[0]
        self.design_results['Inlet flow rate'] = (
            feed['g'].F_vol if _SolidsStreamUtils.is_multiphase(feed) else feed.F_vol
        )


@cost(basis='Inlet flow rate', ID='Cyclone', S=47.85 * 3600,
      units='m3/hr', CE=CEPCI_by_year[2013], cost=0.25e6 * 1.1,
      n=0.8, BM=1.0) # based on 10.1016/j.enconman.2016.04.073
class GasifierFinesCyclone(bst.Unit):
    """BCL S-202 surrogate: remove residual solids fines from raw syngas."""
    _N_ins = 1
    _N_outs = 2
    _units = {'Inlet flow rate': 'm3/hr'}

    def __init__(self, ID, ins, outs, fines_recovery=0.90, *,
                 cost_in_gasifier_package=False):
        super().__init__(ID, ins, outs)
        self.fines_recovery = fines_recovery
        self.fines_IDs = ('Ash', 'Char', 'Olivine', 'MgO')
        self.cost_in_gasifier_package = cost_in_gasifier_package

    def _cost(self):
        if not self.cost_in_gasifier_package:
            self._decorated_cost()

    def _run(self):
        _SolidsStreamUtils.split_entrained_solids(
            self.ins[0], *self.outs, self.fines_IDs, self.fines_recovery,
        )

    def _design(self):
        self.design_results['Solids loading'] = sum(
            _SolidsStreamUtils.solid_mass(self.ins[0], ID)
            for ID in self.fines_IDs)
        feed = self.ins[0]
        self.design_results['Inlet flow rate'] = (
            feed['g'].F_vol if _SolidsStreamUtils.is_multiphase(feed) else feed.F_vol
        )



# Helf et al. (2022), Table 3: bare erected 2007 EUR, per kg/s of contained O2.
# Retain the project conversion of 1.10 USD/EUR; do not add installation twice.
@cost(basis='Oxygen production', ID='Cryogenic ASU', S=25.48 * 3600,
      units='kg/hr', CE=CEPCI_by_year[2007], cost=66.2e6 * 1.1,
      n=0.67, BM=1.0)
class CryogenicAirSeparation(bst.Unit):
    """Fixed-split ASU: Helf et al. (2022), Tables 2–3 (doi:10.1016/j.enconman.2022.116248).

    Oxygen recovery is a separate model assumption, not specified by Helf.
    """
    _N_ins = 1
    _N_outs = 2
    _units = {
        'Oxygen production': 'kg/hr',
        'Oxygen product purity': '%',
        'Oxygen recovery': '%',
        'Specific ASU electricity': 'kWh/kg',
        'ASU electricity': 'kW',
    }

    def __init__(self, ID, ins, outs, oxygen_purity=0.98,
                 oxygen_recovery=0.99, specific_power=0.354):
        super().__init__(ID, ins, outs)
        self.oxygen_purity = float(oxygen_purity)
        self.oxygen_recovery = float(oxygen_recovery)
        self.specific_power = float(specific_power)

    def _run(self):
        air = self.ins[0]
        oxygen, nitrogen = self.outs
        oxygen.empty()
        nitrogen.empty()
        for stream in (oxygen, nitrogen):
            stream.phase = 'g'
            stream.T = air.T
            stream.P = air.P
        n_o2_feed = float(air.imol['O2'])
        n_n2_feed = float(air.imol['N2'])
        n_o2_prod = n_o2_feed * self.oxygen_recovery
        n_total_o2_product = n_o2_prod / max(self.oxygen_purity, 1e-12)
        n_n2_in_o2 = min(n_n2_feed, max(0.0, n_total_o2_product - n_o2_prod))
        oxygen.imol['O2'] = n_o2_prod
        oxygen.imol['N2'] = n_n2_in_o2
        nitrogen.imol['O2'] = n_o2_feed - n_o2_prod
        nitrogen.imol['N2'] = n_n2_feed - n_n2_in_o2

    def _design(self):
        air = self.ins[0]
        product = self.outs[0]
        oxygen_kg_hr = float(product.imass['O2'])
        oxygen_kmol_hr = float(product.imol['O2'])
        feed_oxygen_kmol_hr = float(air.imol['O2'])
        power = oxygen_kg_hr * self.specific_power
        self.design_results['Oxygen production'] = oxygen_kg_hr
        self.design_results['Oxygen product purity'] = (
            100.0 * oxygen_kmol_hr / product.F_mol if product.F_mol else 0.0)
        self.design_results['Oxygen recovery'] = (
            100.0 * oxygen_kmol_hr / feed_oxygen_kmol_hr if feed_oxygen_kmol_hr else 0.0)
        self.design_results['Specific ASU electricity'] = self.specific_power
        self.design_results['ASU electricity'] = power
        # Design may be revisited by specifications and uncertainty runs.
        # Assignment keeps the utility idempotent; add_power_utility would
        # accumulate the same ASU load every time _design is called.
        self.power_utility.consumption = power
        self.power_utility.production = 0.0



class CharCombustor(bst.Unit):
    """
    Char combustor (R-203): burn char with air or ASU oxygen; reheat olivine.

    Solids (char + olivine + ash) enter; hot olivine returns to the gasifier loop
    and combustion flue goes to heat recovery / CCS routing.

    Paper DFBR path: oxyfuel (ASU O2, ``oxidant_n2_per_o2=0``), char-only fuel
    (100% C), no makeup NG. Optional third inlet is kept for wiring compatibility
    but stays empty on the paper path. Never booked as heat utilities — Area 200
    heat stays in solids / fuel streams only.
    """
    _units = {
        'Char burned': 'kg/hr',
        'Supplemental CH4': 'kg/hr',
        'Combustion heat release': 'GJ/hr',
        'Solids sensible reheat': 'GJ/hr',
        'Flue sensible heat': 'GJ/hr',
        'Net duty': 'kJ/hr',
        'Heat duty': 'BTU/hr',
    }
    _N_ins = 3
    _N_outs = 3
    _combustion_rxn = None
    _CH4_COMBUSTION_rxn = None

    def __init__(self, ID, ins, outs,
                 T=950.0 + 273.15,
                 excess_air=0.12, P=101325, oxidant_n2_per_o2=0.79 / 0.21,
                 bed_purge_fraction=1e-4):
        super().__init__(ID, ins, outs)
        self.T = T
        self.excess_air = excess_air
        self.P = P
        self.oxidant_n2_per_o2 = float(oxidant_n2_per_o2)
        self.bed_purge_fraction = float(bed_purge_fraction)

    @classmethod
    def _combustion_reaction(cls, chemicals):
        if cls._combustion_rxn is None or cls._combustion_rxn.chemicals is not chemicals:
            cls._combustion_rxn = Rxn(
                'Char + O2 -> CO2', reactant='Char', X=1.0, chemicals=chemicals,
            )
        return cls._combustion_rxn

    @classmethod
    def _ch4_combustion_reaction(cls, chemicals):
        if (
            cls._CH4_COMBUSTION_rxn is None
            or cls._CH4_COMBUSTION_rxn.chemicals is not chemicals
        ):
            cls._CH4_COMBUSTION_rxn = Rxn(
                'CH4 + 2O2 -> CO2 + 2Water', reactant='CH4', X=1.0,
                chemicals=chemicals,
            )
        return cls._CH4_COMBUSTION_rxn

    @staticmethod
    def _char_combustion_heat_release(n_C, chemicals):
        """Positive heat released from stoichiometric char burn [kJ/hr]."""
        if n_C < 1e-12:
            return 0.0
        rxn = CharCombustor._combustion_reaction(chemicals)
        return max(0.0, -float(rxn.dH) * n_C)

    @staticmethod
    def _ch4_combustion_heat_release(n_CH4, chemicals):
        """Positive heat released from stoichiometric CH4 burn [kJ/hr]."""
        if n_CH4 < 1e-12:
            return 0.0
        rxn = CharCombustor._ch4_combustion_reaction(chemicals)
        return max(0.0, -float(rxn.dH) * n_CH4)

    def _fuel_inlet(self):
        return self.ins[2] if len(self.ins) > 2 else None

    def _supplemental_ch4_kmol_hr(self):
        fuel = self._fuel_inlet()
        if fuel is None or fuel.isempty():
            return 0.0
        if 'CH4' not in fuel.chemicals.IDs:
            return 0.0
        return float(fuel.imol['CH4'])

    @property
    def combustor_heat_residual(self):
        """External block heat duty [kJ/hr]; zero when combustor is heat-closed."""
        return float(self.design_results.get('Net duty', 0.0))

    def _combustor_block_duty_kj_hr(self):
        """
        Char-combustor duty at fixed T (paper DFBR oxyfuel / olivine loop).

        Sensible enthalpy of all outlet streams minus all inlet streams, less
        the heat released by char (and optional CH4) combustion. Formation
        enthalpy is represented by the reaction heat; stream enthalpies account
        for heating the circulating solids, ash, oxidant, and flue gas.
        """
        solids, air = self.ins[0], self.ins[1]
        fuel = self._fuel_inlet()
        flue, hot_olivine, _ = self.outs
        n_C = _SolidsStreamUtils.solid_mol(solids, 'Char')
        n_CH4 = self._supplemental_ch4_kmol_hr()
        Q_comb = self._char_combustion_heat_release(
            n_C, solids.chemicals,
        ) + self._ch4_combustion_heat_release(n_CH4, solids.chemicals)
        H_fuel = float(fuel.H) if fuel is not None and not fuel.isempty() else 0.0
        H_out = float(flue.H + hot_olivine.H + self.outs[2].H)
        H_in = float(solids.H + air.H) + H_fuel
        return H_out - H_in - Q_comb

    def _run(self):
        solids, air = self.ins[0], self.ins[1]
        fuel = self._fuel_inlet()
        flue, hot_olivine, ash_purge = self.outs
        n_C = _SolidsStreamUtils.solid_mol(solids, 'Char')
        n_CH4 = self._supplemental_ch4_kmol_hr()

        hot_olivine.empty()
        hot_olivine.phase = 's'
        hot_olivine.T = self.T
        hot_olivine.P = self.P
        ash_purge.empty()
        ash_purge.phase = 's'
        ash_purge.T = self.T
        ash_purge.P = self.P
        purge = min(max(self.bed_purge_fraction, 0.0), 1.0)
        olivine = _SolidsStreamUtils.solid_mol(solids, 'Olivine')
        hot_olivine.imol['Olivine'] = olivine * (1.0 - purge)
        ash_purge.imol['Olivine'] = olivine * purge
        # MgO is a fresh ash-conditioning additive, not part of the
        # circulating heat-carrier inventory. Route it out with ash rather
        # than returning it and then discarding it when sizing the recycle.
        for ID in ('Ash', 'MgO'):
            if ID in solids.chemicals.IDs:
                ash_purge.imol[ID] = _SolidsStreamUtils.solid_mol(solids, ID)

        if n_C < 1e-12 and n_CH4 < 1e-12:
            flue.empty()
            flue.phase = 'g'
            flue.T = self.T
            flue.P = self.P
            air.empty()
            return

        # Char: C + O2 → CO2; CH4: CH4 + 2 O2 → CO2 + 2 H2O
        n_O2_stoich = n_C + 2.0 * n_CH4
        n_O2_required = n_O2_stoich * (1.0 + self.excess_air)
        if air.source is None:
            n_O2 = n_O2_required
            n_N2 = n_O2 * self.oxidant_n2_per_o2
            air.empty()
            air.phase = 'g'
            air.T = 25 + 273.15
            air.P = self.P
            air.imol['O2'] = n_O2
            air.imol['N2'] = n_N2
        else:
            n_O2 = float(air.imol['O2'])
            n_N2 = float(air.imol['N2'])

        flue.empty()
        flue.phase = 'g'
        flue.T = self.T
        flue.P = self.P
        flue.imol['CO2'] = n_C + n_CH4
        if n_CH4 > 0 and 'Water' in flue.chemicals.IDs:
            flue.imol['Water'] = 2.0 * n_CH4
        flue.imol['O2'] = max(0.0, n_O2 - n_O2_stoich)
        flue.imol['N2'] = n_N2
        if fuel is not None:
            fuel.phase = 'g'
            fuel.T = 25 + 273.15
            fuel.P = self.P

    @staticmethod
    def _olivine_cp():
        return 0.884  # kJ/kg/K (BCL olivine circulation surrogate)

    def _design(self):
        solids = self.ins[0]
        n_C = _SolidsStreamUtils.solid_mol(solids, 'Char')
        n_CH4 = self._supplemental_ch4_kmol_hr()
        self.design_results['Char burned'] = _SolidsStreamUtils.solid_mass(
            solids, 'Char',
        )
        ch4_mw = float(self.chemicals['CH4'].MW) if 'CH4' in self.chemicals.IDs else 16.04
        self.design_results['Supplemental CH4'] = n_CH4 * ch4_mw
        # Olivine carries heat in solids; supplemental CH4 is a fuel stream —
        # never bill NG/steam heat utilities here (that path inflated TEA NG
        # to ~$86M/yr when gasifier + combustor residuals were utilities).
        self.heat_utilities.clear()
        net = self._combustor_block_duty_kj_hr()
        fuel = self._fuel_inlet()
        H_fuel = float(fuel.H) if fuel is not None and not fuel.isempty() else 0.0
        combustion_heat = self._char_combustion_heat_release(
            n_C, solids.chemicals,
        ) + self._ch4_combustion_heat_release(n_CH4, solids.chemicals)
        solids_reheat = float(self.outs[1].H + self.outs[2].H - solids.H)
        flue_sensible = float(self.outs[0].H - self.ins[1].H - H_fuel)
        self.design_results['Combustion heat release'] = combustion_heat / 1e6
        self.design_results['Solids sensible reheat'] = solids_reheat / 1e6
        self.design_results['Flue sensible heat'] = flue_sensible / 1e6
        self.design_results['Net duty'] = net
        self.design_results['Heat duty'] = net * _Btu_per_kJ


class DecompositionReactor(bst.Unit):
    """
    Aspen RYIELD-style decomposition: each biochemical is converted to
    elemental pools (C as Char, O as Water, H as H2/Water, N as NH3, S as H2S).
    No heat duty; no O2 generation.
    """
    _units = {'Outflow rate': 'lb/hr'}
    
    _N_ins  = 1
    _N_outs = 1
 
    def __init__(self, ID, ins, outs):
        super().__init__(ID, ins, outs)
        self.reactions = self._build_reactions(self.chemicals)


    @staticmethod
    def _build_reactions(chemicals):
        """Bind stoichiometry to the active Chemicals object (required for Model reloads)."""
        kw = dict(chemicals=chemicals)
        return tmo.ParallelReaction([
            # C6H10O5
            tmo.Reaction('Glucan -> 6Char + 5Water', reactant='Glucan', X=1.0, **kw),
            tmo.Reaction('Galactan -> 6Char + 5Water', reactant='Galactan', X=1.0, **kw),
            tmo.Reaction('Mannan -> 6Char + 5Water', reactant='Mannan', X=1.0, **kw),
            # C5H8O4
            tmo.Reaction('Xylan -> 5Char + 4Water', reactant='Xylan', X=1.0, **kw),
            tmo.Reaction('Arabinan -> 5Char + 4Water', reactant='Arabinan', X=1.0, **kw),
            # C8H8O3 (NREL lignin)
            tmo.Reaction('Lignin -> 8Char + 3Water + H2', reactant='Lignin', X=1.0, **kw),
            # C2H4O2 (acetic acid)
            tmo.Reaction('Acetate -> 2Char + 2Water', reactant='Acetate', X=1.0, **kw),
            # C12H22O11
            tmo.Reaction('Sucrose -> 12Char + 11Water', reactant='Sucrose', X=1.0, **kw),
            # C6H12O6 (extractives as glucose)
            tmo.Reaction('Extract -> 6Char + 6Water', reactant='Extract', X=1.0, **kw),
            # CH1.57O0.31N0.29S0.007 (NREL protein, per mol basis)
            tmo.Reaction(
                'Protein -> Char + 0.31Water + 0.033H2 + 0.29NH3 + 0.007H2S',
                reactant='Protein', X=1.0, **kw,
            ),
        ])

    def _run(self):
        feed = self.ins[0]
        out = self.outs[0]

        # ParallelReaction needs a 1-D mol vector; run on a single-phase
        # working stream, then copy back (do not set MultiStream.phases to ()).
        work = Stream(
            ID=None, phase='l', thermo=self.thermo, T=feed.T, P=feed.P,
        )
        for ID in feed.chemicals.IDs:
            n = feed.imol[ID]
            try:
                work.imol[ID] = float(np.asarray(n).sum())
            except TypeError:
                work.imol[ID] = float(n)
        self.reactions.reset_chemicals(self.chemicals)
        self.reactions(work)

        out.empty()
        out.T = feed.T
        out.P = feed.P
        out.phases = ('g', 'l', 's')
        for ID in ('H2', 'NH3', 'H2S'):
            if ID in work.chemicals.IDs and work.imol[ID] > 0:
                out.imol['g', ID] = work.imol[ID]
        if work.imol['Water'] > 0:
            out.imol['l', 'Water'] = work.imol['Water']
        for ID in ('Char', 'Ash'):
            if ID in work.chemicals.IDs and work.imol[ID] > 0:
                out.imol['s', ID] = work.imol[ID]
        
    def _design(self):
        out = self.outs[0]
        self.design_results['Outflow rate'] = out.F_mass * _lb_per_kg





@cost(basis='Syngas flow', ID='Rectisol/AGR system incl. feed compression', S=2.48 * 3600,
    units='kmol/hr', CE=CEPCI_by_year[2007], cost=43.58e6 * 1.1,
    n=0.67, BM=1.0,) # 10.1016/j.enconman.2022.116248
class RectisolAcidGasRemoval(bst.Unit):
    """Wu-calibrated equilibrium-stage Rectisol wash.

    A four-stage BioSTEAM ``MultiStageEquilibrium`` absorber calculates CO2
    transfer to cold methanol using a calibrated vapor/liquid partition
    coefficient. H2S, COS, and residual NH3 are trace contaminants below the
    reliable range of the generic stage solver, so their polishing remains a
    Wu outlet specification. Nitrogen stripping is represented by separate
    CO2-rich and sulfur-rich gas outlets. Lean methanol circulation is
    internal; only the literature solvent loss enters as fresh makeup and
    leaves through the solvent-loss outlet.

    The CO2 partition coefficient is calibrated so that the Wu design produces
    166 kg/h methanol makeup using its reported loss of 0.0005 lb methanol per
    mol CO2 removed. This physical-solvent calculation is intentionally
    independent of the downstream MEA capture recovery. The reference cost is
    a 2007 erected Rectisol-system cost of EUR 43.58 million at 2.48 kmol/s,
    converted at 1.1 USD/EUR. It is treated as an island cost that includes
    syngas feed compression and intercooling. ``BM=1`` therefore avoids both a
    second installation factor and separate K301 capital. K301 remains an
    explicit process unit so its electricity and cooling duties are retained.
    """
    auxiliary_unit_names = ('absorber_stages',)
    _N_ins = 3
    _N_outs = 4
    _units = {
        'Syngas flow': 'kmol/hr',
        'Feed CO2 partial pressure': 'bar',
        'CO2 removed': 'kg/hr',
        'CO2 recovery': '%',
        'Equilibrium stages': '',
        'CO2 partition coefficient': '',
        'Stage solver iterations': '',
        'CO2-rich gas purity': 'mol%',
        'Sulfur-rich gas': 'kg/hr',
        'Total sulfur outlet': 'ppmv',
        'Methanol circulation': 'kg/hr',
        'Methanol-to-syngas ratio': 'mol/mol',
        'Methanol makeup': 'kg/hr',
        'Absorber temperature': 'K',
        'Absorber pressure': 'bar',
        'CO2-rich gas temperature': 'K',
        'CO2-rich gas pressure': 'bar',
        'Refrigeration duty': 'GJ/hr',
        'Refrigeration power': 'kW',
        'Specific refrigeration': 'kWh/tonne CO2',
        'Solvent pump power': 'kW',
    }

    def _init(
        self,
        sulfur_target_ppmv=30.0,
        NH3_recovery=0.99,
        absorber_T=233.15,
        treated_gas_T=236.03,
        CO2_rich_T=215.59,
        CO2_rich_P=5.52e5,
        CO2_rich_purity=0.89,
        pressure_drop_fraction=0.02,
        methanol_to_syngas_mol_ratio=1.21,
        methanol_loss_lb_per_mol_CO2=0.0005,
        refrigeration_COP=1.5,
        solvent_pump_efficiency=0.75,
        methanol_density=792.0,
        methanol_Cp=2.5,
        equilibrium_stages=4,
        CO2_partition_coefficient=1.6509917228380528,
        reference_absorber_pressure=27.58e5,
    ):
        self.sulfur_target_ppmv = float(sulfur_target_ppmv)
        self.NH3_recovery = float(NH3_recovery)
        self.absorber_T = float(absorber_T)
        self.treated_gas_T = float(treated_gas_T)
        self.CO2_rich_T = float(CO2_rich_T)
        self.CO2_rich_P = float(CO2_rich_P)
        self.CO2_rich_purity = float(CO2_rich_purity)
        self.pressure_drop_fraction = float(pressure_drop_fraction)
        self.methanol_to_syngas_mol_ratio = float(methanol_to_syngas_mol_ratio)
        self.methanol_loss_lb_per_mol_CO2 = float(methanol_loss_lb_per_mol_CO2)
        self.refrigeration_COP = float(refrigeration_COP)
        self.solvent_pump_efficiency = float(solvent_pump_efficiency)
        self.methanol_density = float(methanol_density)
        self.methanol_Cp = float(methanol_Cp)
        self.equilibrium_stages = int(equilibrium_stages)
        self.CO2_partition_coefficient = float(CO2_partition_coefficient)
        self.reference_absorber_pressure = float(reference_absorber_pressure)

        # All non-CO2 feed components are treated as the solute-free carrier
        # gas. Methanol is the nonvolatile solvent; its small real-process loss
        # is imposed separately from the literature value below.
        vapor_chemicals = [
            i.ID for i in self.chemicals if i.ID not in ('CO2', 'CH3OH')
        ]
        self._absorber_gas = tmo.Stream(None, thermo=self.thermo)
        self._absorber_methanol = tmo.Stream(None, thermo=self.thermo)
        self._absorber_treated = tmo.Stream(None, thermo=self.thermo)
        self._absorber_rich = tmo.Stream(None, thermo=self.thermo)
        partition_data = {
            'IDs': ('CO2',),
            'K': np.array([self.CO2_partition_coefficient], dtype=float),
            'vapor_chemicals': vapor_chemicals,
            'liquid_chemicals': ['CH3OH'],
            'phi': 0.45,
        }
        self.absorber_stages = bst.MultiStageEquilibrium(
            None,
            ins=(self._absorber_methanol, self._absorber_gas),
            outs=(self._absorber_treated, self._absorber_rich),
            thermo=self.thermo,
            N_stages=self.equilibrium_stages,
            feed_stages=(0, -1),
            phases=('g', 'l'),
            T=self.absorber_T,
            P=self.reference_absorber_pressure,
            partition_data=partition_data,
            use_cache=False,
            algorithms=('phenomena',),
            methods=('fixed-point',),
            maxiter=30,
            max_attempts=1,
            vle_decomposition='sum rates',
        )

    @staticmethod
    def _set_total_mol(stream, ID, value):
        if _SolidsStreamUtils.is_multiphase(stream):
            for phase in stream.phases:
                stream.imol[phase, ID] = 0.0
        stream.imol[ID] = max(0.0, float(value))

    def _run(self):
        feed, nitrogen, makeup_methanol = self.ins
        clean, co2_rich, sulfur_rich, solvent_loss = self.outs

        absorber_gas = self._absorber_gas
        absorber_gas.copy_like(feed)
        absorber_gas.phase = 'g'
        absorber_gas.T = self.absorber_T
        absorber_gas.P = feed.P

        absorber_methanol = self._absorber_methanol
        absorber_methanol.empty()
        absorber_methanol.phase = 'l'
        absorber_methanol.T = self.absorber_T
        absorber_methanol.P = feed.P
        absorber_methanol.imol['CH3OH'] = (
            self.methanol_to_syngas_mol_ratio * feed.F_mol
        )

        absorber = self.absorber_stages
        absorber.P[:] = feed.P
        # For a physical solvent, K = y_CO2/x_CO2 is proportional to H/P.
        # The reference value is calibrated at Wu's 27.58 bar; this pressure
        # scaling lets recovery respond to a changed absorber pressure without
        # invoking an unsupported high-pressure activity-coefficient model.
        current_CO2_K = (
            self.CO2_partition_coefficient
            * self.reference_absorber_pressure / max(feed.P, 1e-12)
        )
        # BioSTEAM's fixed-K hot-start cache can retain a prior separation when
        # feed or solvent flow changes. A fresh solve is required for sampling;
        # after JIT compilation it adds only about 0.01 s per S302 evaluation.
        absorber.use_cache = False
        absorber.partition_data['K'][0] = current_CO2_K
        for stage in absorber.stages:
            stage.P = feed.P
            stage.partition.P = feed.P
            stage.T = self.absorber_T
            stage.partition.T = self.absorber_T
            stage.partition.partition_data['K'][0] = current_CO2_K
            if getattr(stage.partition, 'K', None) is not None:
                stage.partition.K[0] = current_CO2_K
        self._current_CO2_partition_coefficient = current_CO2_K

        # Fixed-K operation bypasses ThermoSTEAM's unavailable high-pressure
        # methanol/acid-gas property model. Suppress only the known warnings
        # emitted while the generic solver initializes its fixed-K solution.
        with catch_warnings():
            filterwarnings(
                'ignore',
                message='.*has no defined Dortmund groups.*',
                category=RuntimeWarning,
            )
            filterwarnings(
                'ignore',
                message='phase equilibrium solution results in negative flow rates.*',
                category=RuntimeWarning,
            )
            absorber.run()

        clean.copy_like(self._absorber_treated)
        clean.phase = 'g'
        clean.T = self.treated_gas_T
        clean.P = max(101325.0, feed.P * (1.0 - self.pressure_drop_fraction))

        co2_rich.empty()
        co2_rich.phase = 'g'
        co2_rich.T = self.CO2_rich_T
        co2_rich.P = self.CO2_rich_P

        sulfur_rich.empty()
        sulfur_rich.phase = 'g'
        sulfur_rich.T = self.absorber_T
        sulfur_rich.P = 101325.0

        n_co2_removed = _SolidsStreamUtils.stream_imol_total(
            self._absorber_rich, 'CO2'
        )
        co2_rich.imol['CO2'] = n_co2_removed

        # Wu et al. report 89 mol% CO2 in the gas-cleaning acid-gas stream.
        # Allocate enough stripping nitrogen to reproduce that fixed process
        # specification; unused ASU nitrogen leaves with the sulfur-rich gas.
        target_purity = min(1.0, max(self.CO2_rich_purity, 1e-12))
        n2_available = _SolidsStreamUtils.stream_imol_total(nitrogen, 'N2')
        n2_to_co2 = min(
            n2_available,
            n_co2_removed * (1.0 / target_purity - 1.0),
        )
        co2_rich.imol['N2'] = n2_to_co2
        for ID in nitrogen.chemicals.IDs:
            n = _SolidsStreamUtils.stream_imol_total(nitrogen, ID)
            if n <= 0.0:
                continue
            sulfur_rich.imol[ID] = n - n2_to_co2 if ID == 'N2' else n

        sulfur_feed = {
            ID: _SolidsStreamUtils.stream_imol_total(clean, ID)
            for ID in ('H2S', 'COS')
        }
        n_sulfur_feed = sum(sulfur_feed.values())
        n_nh3 = _SolidsStreamUtils.stream_imol_total(clean, 'NH3')
        n_nh3_removed = n_nh3 * min(1.0, max(0.0, self.NH3_recovery))
        self._set_total_mol(clean, 'NH3', n_nh3 - n_nh3_removed)
        sulfur_rich.imol['NH3'] += n_nh3_removed

        target = max(0.0, self.sulfur_target_ppmv) * 1e-6
        non_sulfur_clean = max(
            0.0,
            clean.F_mol - n_sulfur_feed,
        )
        sulfur_allowed = min(
            n_sulfur_feed,
            target * non_sulfur_clean / max(1.0 - target, 1e-12),
        )
        retained_fraction = (
            sulfur_allowed / n_sulfur_feed if n_sulfur_feed > 0.0 else 0.0
        )
        for ID, n_feed in sulfur_feed.items():
            n_retained = n_feed * retained_fraction
            self._set_total_mol(clean, ID, n_retained)
            sulfur_rich.imol[ID] += n_feed - n_retained

        # 0.0005 lb MeOH/mol CO2 = 0.226796 kg MeOH/kmol CO2.
        loss_kg_hr = (
            n_co2_removed * self.methanol_loss_lb_per_mol_CO2
            * 0.45359237 * 1000.0
        )
        makeup_methanol.empty()
        makeup_methanol.phase = 'l'
        makeup_methanol.T = 298.15
        makeup_methanol.P = 101325.0
        makeup_methanol.imass['CH3OH'] = loss_kg_hr
        solvent_loss.copy_like(makeup_methanol)
        solvent_loss.T = self.absorber_T

    def _design(self):
        feed, nitrogen, makeup_methanol = self.ins
        clean, co2_rich, sulfur_rich, _ = self.outs
        circulation_kmol_hr = self.methanol_to_syngas_mol_ratio * feed.F_mol
        circulation_kg_hr = circulation_kmol_hr * self.chemicals['CH3OH'].MW

        cooled_feed = feed.copy()
        cooled_feed.T = self.absorber_T
        cooled_nitrogen = nitrogen.copy()
        cooled_nitrogen.T = self.absorber_T
        gas_cooling = max(0.0, float(feed.H - cooled_feed.H))
        nitrogen_cooling = max(0.0, float(nitrogen.H - cooled_nitrogen.H))
        solvent_cooling = (
            circulation_kg_hr * self.methanol_Cp
            * max(0.0, 298.15 - self.absorber_T)
        )
        refrigeration_kJ_hr = gas_cooling + nitrogen_cooling + solvent_cooling
        refrigeration_kW = (
            refrigeration_kJ_hr / 3600.0 / max(self.refrigeration_COP, 1e-12)
        )
        solvent_volume_m3_s = (
            circulation_kg_hr / max(self.methanol_density, 1e-12) / 3600.0
        )
        pump_dP = max(0.0, feed.P - 101325.0)
        pump_kW = (
            solvent_volume_m3_s * pump_dP
            / max(self.solvent_pump_efficiency, 1e-12) / 1000.0
        )
        self.power_utility.consumption = refrigeration_kW + pump_kW

        total_sulfur = sum(
            _SolidsStreamUtils.stream_imol_total(clean, ID)
            for ID in ('H2S', 'COS')
        )
        actual_sulfur_ppmv = (
            1e6 * total_sulfur / clean.F_mol if clean.F_mol > 0.0 else 0.0
        )
        design = self.design_results
        design['Syngas flow'] = feed.F_mol
        design['Feed CO2 partial pressure'] = (
            feed.P * float(feed.imol['CO2']) / max(feed.F_mol, 1e-12) / 1e5
        )
        design['CO2 removed'] = co2_rich.imass['CO2']
        design['CO2 recovery'] = (
            100.0 * co2_rich.imol['CO2'] / max(
                _SolidsStreamUtils.stream_imol_total(feed, 'CO2'), 1e-12
            )
        )
        design['Equilibrium stages'] = self.equilibrium_stages
        design['CO2 partition coefficient'] = (
            self._current_CO2_partition_coefficient
        )
        design['Stage solver iterations'] = getattr(
            self.absorber_stages, 'iter', 0
        )
        design['CO2-rich gas purity'] = (
            100.0 * float(co2_rich.imol['CO2']) / max(co2_rich.F_mol, 1e-12)
        )
        design['Sulfur-rich gas'] = sulfur_rich.F_mass
        design['Total sulfur outlet'] = actual_sulfur_ppmv
        design['Methanol circulation'] = circulation_kg_hr
        design['Methanol-to-syngas ratio'] = self.methanol_to_syngas_mol_ratio
        design['Methanol makeup'] = makeup_methanol.imass['CH3OH']
        design['Absorber temperature'] = self.absorber_T
        design['Absorber pressure'] = feed.P / 1e5
        design['CO2-rich gas temperature'] = co2_rich.T
        design['CO2-rich gas pressure'] = co2_rich.P / 1e5
        design['Refrigeration duty'] = refrigeration_kJ_hr / 1e6
        design['Refrigeration power'] = refrigeration_kW
        design['Specific refrigeration'] = (
            refrigeration_kW * 1000.0 / max(co2_rich.imass['CO2'], 1e-12)
        )
        design['Solvent pump power'] = pump_kW


class AmineCO2Capture(bst.units.AmineAbsorption):
    """Multi-source BioSTEAM MEA capture with concentration-dependent energy.

    The inherited BioSTEAM cost model itemizes the absorber, stripper, pumps,
    condenser, reboiler, cross exchanger, cooler, and makeup tank. Pressurized
    shifted syngas, combined combustion flue, and Rectisol acid gas remain
    separate through their absorbers, but share one solvent-regeneration,
    utility, and capital model.
    The wrapper also retains the solvent-waste outlet and replaces BioSTEAM's
    fixed heat ratio with smooth fits to the supplied 28.3 wt% MEA figure.
    """
    # The common flue absorber (S901) uses the shared design and utilities.
    _N_ins = 4  # shifted syngas, MEA, water, Rectisol gas
    _N_outs = 4  # depleted syngas, process CO2, solvent waste, Rectisol offgas
    _units = bst.units.AmineAbsorption._units.copy()
    _units.update({
        'Inlet dry CO2 concentration': '%',
        'Combined flue flow': 'kmol/hr',
        'Combined flue dry CO2 concentration': '%',
        'Combined flue CO2 captured': 'kg/hr',
        'Combined flue reboiler duty': 'MJ/hr',
        'Combined flue blower power': 'kW',
        'CHP flue CO2 captured': 'kg/hr',
        'Shifted syngas CO2 captured': 'kg/hr',
        'Gasifier flue flow': 'kmol/hr',
        'Gasifier flue CO2 captured': 'kg/hr',
        'Rectisol gas flow': 'kmol/hr',
        'Rectisol gas CO2 captured': 'kg/hr',
        'CHP coupling iterations': '',
        'CHP coupling error': '%',
        'CO2 recovery': '%',
        'Specific reboiler duty': 'MJ/kg CO2',
        'Specific blower demand': 'MJ/kg CO2',
        'Blower power': 'kW',
        'MEA concentration': '%',
        'Lean CO2 loading': 'mol/mol',
        'Stripper pressure': 'bar',
    })

    # Least-squares fits to the supplied figure (x = dry CO2 mol%).
    _REBOILER_ASYMPTOTE = 3.0712726  # MJ/kg CO2
    _REBOILER_INVERSE_COEFFICIENT = 3.1450653  # MJ/kg CO2 * mol%
    _BLOWER_INVERSE_COEFFICIENT = 1.02147374  # MJ/kg CO2 * mol%
    _MIN_FIGURE_CO2_PERCENT = 2.5

    def _init(self, MEA_mass_fraction=0.283, lean_CO2_loading=0.206,
              stripper_pressure=1.8e5, absorber_pressure_drop_fraction=0.0):
        # BioSTEAM's parent declares CO2_recovery and MEA_to_CO2 as design
        # inputs with the same defaults (0.9 and 1.5). Unit.__init__ applies
        # them before calling this extension, so do not redeclare them here.
        self.heat_ratio = 0.0
        self.MEA_mass_fraction = float(MEA_mass_fraction)
        self.lean_CO2_loading = float(lean_CO2_loading)
        self.stripper_pressure = float(stripper_pressure)
        self.absorber_pressure_drop_fraction = float(
            absorber_pressure_drop_fraction
        )
        self.flue_capture = None

    @staticmethod
    def _stream_dry_CO2_concentration(gas):
        water = float(gas.imol['Water'])
        dry_mol = max(float(gas.F_mol) - water, 0.0)
        if dry_mol <= 1e-12:
            return 0.0
        return min(1.0, max(0.0, float(gas.imol['CO2']) / dry_mol))

    def _dry_CO2_concentration(self):
        return self._stream_dry_CO2_concentration(self.ins[0])

    def _specific_energy_demands(self, y_co2=None):
        if y_co2 is None:
            y_co2 = self._dry_CO2_concentration()
        x_co2 = max(
            100.0 * y_co2,
            self._MIN_FIGURE_CO2_PERCENT,
        )
        reboiler = (
            self._REBOILER_ASYMPTOTE
            + self._REBOILER_INVERSE_COEFFICIENT / x_co2
        )
        blower = self._BLOWER_INVERSE_COEFFICIENT / x_co2
        return reboiler, blower

    def _update_solvent_makeup(self, captured_mass, pressure):
        makeup_MEA, makeup_water = self.ins[1:3]
        solvent_waste = self.outs[2]
        makeup_MEA.empty()
        makeup_MEA.phase = 'l'
        # BioSTEAM parameter basis: kg neat MEA per metric tonne CO2 captured.
        makeup_MEA.imass['MEA'] = self.MEA_to_CO2 * captured_mass / 1000.0
        makeup_water.empty()
        makeup_water.phase = 'l'
        w_MEA = min(1.0, max(self.MEA_mass_fraction, 1e-12))
        makeup_water.imass['Water'] = (
            makeup_MEA.imass['MEA'] * (1.0 - w_MEA) / w_MEA
        )
        solvent_waste.mix_from((makeup_MEA, makeup_water), energy_balance=False)
        solvent_waste.phase = 'l'
        solvent_waste.T = 313.15
        solvent_waste.P = pressure

    def _run(self):
        gas = self.ins[0]
        rectisol_gas = self.ins[3]
        depleted, captured = self.outs[:2]
        rectisol_offgas = self.outs[3]
        depleted.copy_like(gas)
        rectisol_offgas.copy_like(rectisol_gas)
        captured.empty()
        captured.phase = 'g'
        captured.T = depleted.T = rectisol_offgas.T = 313.15
        depleted.P = max(
            101325.0,
            gas.P * (1.0 - self.absorber_pressure_drop_fraction),
        )
        rectisol_offgas.P = rectisol_gas.P
        # CO2 is released from the rich solvent in the regenerator, not at the
        # pressurized absorber-gas outlet. Downstream CO2 compression begins
        # from the stripper pressure.
        captured.P = self.stripper_pressure

        recovery = min(1.0, max(0.0, self.CO2_recovery))
        n_process_feed = float(gas.imol['CO2'])
        n_rectisol_feed = float(rectisol_gas.imol['CO2'])
        n_process_captured = n_process_feed * recovery
        n_rectisol_captured = n_rectisol_feed * recovery
        depleted.imol['CO2'] = n_process_feed - n_process_captured
        rectisol_offgas.imol['CO2'] = n_rectisol_feed - n_rectisol_captured
        captured.imol['CO2'] = n_process_captured + n_rectisol_captured

    def _design(self):
        gas = self.ins[0]
        rectisol_gas = self.ins[3]
        captured = self.outs[1]
        flue_capture = self.flue_capture
        flue = flue_capture.ins[0] if flue_capture is not None and flue_capture.enabled else None
        flue_results = flue_capture.design_results if flue is not None else {}
        flue_captured_mass = flue_capture.outs[1].imass['CO2'] if flue is not None else 0.0
        flue_flow = flue.F_mol if flue is not None else 0.0
        recovery = min(1.0, max(0.0, self.CO2_recovery))
        process_captured_mass = (
            float(gas.imol['CO2']) * recovery * self.chemicals.CO2.MW
        )
        rectisol_captured_mass = (
            float(rectisol_gas.imol['CO2']) * recovery * self.chemicals.CO2.MW
        )
        captured_mass = captured.imass['CO2'] + flue_captured_mass
        self._update_solvent_makeup(captured_mass, self.stripper_pressure)

        y_process = self._dry_CO2_concentration()
        process_reboiler, process_blower = self._specific_energy_demands(y_process)
        y_flue = self._stream_dry_CO2_concentration(flue) if flue is not None else 0.0
        flue_reboiler, flue_blower = self._specific_energy_demands(y_flue)
        y_rectisol = self._stream_dry_CO2_concentration(rectisol_gas)
        rectisol_reboiler, rectisol_blower = self._specific_energy_demands(
            y_rectisol
        )
        flue_reboiler_duty = flue_captured_mass * flue_reboiler
        flue_blower_demand = flue_captured_mass * flue_blower

        reboiler_duty_MJ_hr = (
            process_captured_mass * process_reboiler
            + flue_reboiler_duty
            + rectisol_captured_mass * rectisol_reboiler
        )
        blower_demand_MJ_hr = (
            process_captured_mass * process_blower
            + flue_blower_demand
            + rectisol_captured_mass * rectisol_blower
        )
        reboiler_MJ_per_kg = (
            reboiler_duty_MJ_hr / captured_mass if captured_mass > 0.0 else 0.0
        )
        blower_MJ_per_kg = (
            blower_demand_MJ_hr / captured_mass if captured_mass > 0.0 else 0.0
        )
        blower_kW = blower_demand_MJ_hr / 3.6

        process_dry = max(float(gas.F_mol) - float(gas.imol['Water']), 0.0)
        flue_dry = max(float(flue_flow) - float(flue.imol['Water']), 0.0) if flue is not None else 0.0
        rectisol_dry = max(
            float(rectisol_gas.F_mol) - float(rectisol_gas.imol['Water']), 0.0
        )
        total_dry = process_dry + flue_dry + rectisol_dry
        total_feed_CO2 = (
            float(gas.imol['CO2']) + float(rectisol_gas.imol['CO2'])
            + (float(flue.imol['CO2']) if flue is not None else 0.0)
        )
        y_co2 = total_feed_CO2 / total_dry if total_dry > 0.0 else 0.0

        # Required bases for the inherited BioSTEAM itemized cost correlations.
        self.design_results['Total flow'] = (
            gas.F_mol + rectisol_gas.F_mol + flue_flow
        )
        self.design_results['CO2 flow'] = captured_mass / self.chemicals.CO2.MW
        self.design_results['Inlet dry CO2 concentration'] = 100.0 * y_co2
        self.design_results['Combined flue flow'] = flue_flow
        self.design_results['Combined flue dry CO2 concentration'] = 100.0 * y_flue
        self.design_results['Combined flue CO2 captured'] = flue_captured_mass
        self.design_results['Combined flue reboiler duty'] = flue_reboiler_duty
        self.design_results['Combined flue blower power'] = flue_blower_demand / 3.6
        self.design_results['CHP flue CO2 captured'] = flue_results.get('CHP CO2 captured', 0.0)
        self.design_results['Shifted syngas CO2 captured'] = process_captured_mass
        self.design_results['Gasifier flue flow'] = flue_results.get('Gasifier flue flow', 0.0)
        self.design_results['Gasifier flue CO2 captured'] = flue_results.get('Gasifier CO2 captured', 0.0)
        self.design_results['Rectisol gas flow'] = rectisol_gas.F_mol
        self.design_results['Rectisol gas CO2 captured'] = rectisol_captured_mass
        self.design_results['CO2 recovery'] = 100.0 * self.CO2_recovery
        self.design_results['Specific reboiler duty'] = reboiler_MJ_per_kg
        self.design_results['Specific blower demand'] = blower_MJ_per_kg
        self.design_results['Blower power'] = blower_kW
        self.design_results['MEA concentration'] = 100.0 * self.MEA_mass_fraction
        self.design_results['Lean CO2 loading'] = self.lean_CO2_loading
        self.design_results['Stripper pressure'] = self.stripper_pressure / 1e5
        # ``_design`` is repeated while BT/A401 converge. Reset utilities so
        # reboiler and blower loads remain idempotent.
        self.heat_utilities.clear()
        self.power_utility.empty()
        if captured_mass > 0:
            self.add_heat_utility(
                reboiler_duty_MJ_hr * 1000.0,
                T_in=gas.T,
            )
            self.power_utility.consumption = blower_kW

    def _cost(self):
        super()._cost()
        # Use BioSTEAM's absorber correlation once per physical gas path.
        # S901 has one absorber for the mixed flue, not two. The other
        # inherited line items retain their shared regeneration basis.
        aggregate_cost = self.baseline_purchase_costs.pop('Absorber')
        total_flow = self.design_results['Total flow']
        if total_flow > 0.0:
            exponent = self.cost_items['Absorber'].n
            for name, flow in (
                ('Shifted syngas absorber', self.ins[0].F_mol),
                ('Combined flue absorber', self.design_results['Combined flue flow']),
                ('Rectisol gas absorber', self.ins[3].F_mol),
            ):
                if flow > 0.0:
                    self.baseline_purchase_costs[name] = aggregate_cost * (flow / total_flow)**exponent
                    self.F_BM[name] = self.F_BM['Absorber']

class CHPFlueCaptureFacility(bst.Facility):
    """One post-combustion absorber with shared A401 solvent and economics."""
    network_priority = 2
    _N_ins = 1
    _N_outs = 2
    _units = {
        'Flue gas flow': 'kmol/hr',
        'CO2 captured': 'kg/hr',
        'CO2 recovery': '%',
        'CHP CO2 captured': 'kg/hr',
        'Gasifier CO2 captured': 'kg/hr',
        'Gasifier flue flow': 'kmol/hr',
        'CHP vent carbon': 'kmol/hr',
        'Gasifier vent carbon': 'kmol/hr',
    }

    def _init(self, CO2_recovery=0.0, stripper_pressure=1.8e5,
              capture_unit=None, enabled=True, source_flues=()):
        self._fallback_CO2_recovery = float(CO2_recovery)
        self.capture_unit = capture_unit
        self.enabled = bool(enabled)
        self.stripper_pressure = float(stripper_pressure)
        self.source_flues = tuple(source_flues)

    @property
    def CO2_recovery(self):
        """Recovery inherited from A401 when a capture unit is assigned."""
        if not self.enabled:
            return 0.0
        capture_unit = self.capture_unit
        if capture_unit is not None:
            return float(capture_unit.CO2_recovery)
        return self._fallback_CO2_recovery

    @CO2_recovery.setter
    def CO2_recovery(self, recovery):
        """Forward recovery changes to A401; retain a standalone fallback."""
        recovery = float(recovery)
        capture_unit = getattr(self, 'capture_unit', None)
        if capture_unit is None:
            self._fallback_CO2_recovery = recovery
        else:
            capture_unit.CO2_recovery = recovery

    def _split_flue(self):
        feed = self.ins[0]
        emitted, captured = self.outs
        emitted.copy_like(feed)
        captured.empty()
        captured.phase = 'g'
        captured.T = 313.15
        captured.P = (
            self.capture_unit.stripper_pressure if self.capture_unit is not None
            else self.stripper_pressure
        )
        recovery = min(1.0, max(0.0, self.CO2_recovery))
        n_captured = float(feed.imol['CO2']) * recovery
        emitted.imol['CO2'] = float(feed.imol['CO2']) - n_captured
        captured.imol['CO2'] = n_captured

    def _run(self):
        self._split_flue()

    def _design(self):
        feed, = self.ins
        vent, captured = self.outs
        recovery = min(1.0, max(0.0, self.CO2_recovery))
        d = self.design_results
        d['Flue gas flow'] = feed.F_mol
        d['CO2 captured'] = captured.imass['CO2']
        d['CO2 recovery'] = 100.0 * recovery
        d['CHP CO2 captured'] = d['Gasifier CO2 captured'] = 0.0
        d['Gasifier flue flow'] = d['Gasifier vent carbon'] = 0.0
        d['CHP vent carbon'] = vent.get_atomic_flow('C')
        if self.enabled and self.source_flues:
            chp, gasifier = self.source_flues
            for name, stream in (('CHP', chp), ('Gasifier', gasifier)):
                # Source attribution only; S901 has one physical flue vent.
                d[f'{name} CO2 captured'] = recovery * stream.imass['CO2']
                d[f'{name} vent carbon'] = (
                    stream.get_atomic_flow('C') - recovery * stream.imol['CO2']
                )
            d['Gasifier flue flow'] = gasifier.F_mol


class CapturedCO2HubFacility(bst.Facility):
    """Mix the two regenerator gas streams upstream of the common compressor."""
    network_priority = 3
    _N_ins = 2
    _N_outs = 1
    _units = {
        'Process CO2': 'kg/hr',
        'Combustion flue CO2': 'kg/hr',
        'Total captured CO2': 'kg/hr',
    }

    def _combine(self):
        product = self.outs[0]
        product.mix_from(self.ins)
        product.phase = 'g'

    def _run(self):
        self._combine()

    def _design(self):
        self._combine()
        process_CO2, chp_CO2 = self.ins
        self.design_results['Process CO2'] = process_CO2.imass['CO2']
        self.design_results['Combustion flue CO2'] = chp_CO2.imass['CO2']
        self.design_results['Total captured CO2'] = self.outs[0].imass['CO2']





_DECOMPOSITION_OUT_IDS = ('Char', 'Water', 'H2', 'NH3', 'H2S', 'Ash')


class GasifierCharSplitter(bst.Unit):
    """Send the heat-balance-determined fraction of decomposition char to combustion."""
    _N_ins = 1
    _N_outs = 2
    _units = {
        'Char to combustor': 'kg/hr',
        'Gasification heat demand': 'GJ/hr',
        'Gross olivine heat': 'GJ/hr',
        'Useful olivine heat': 'GJ/hr',
        'Heat-transfer loss': 'GJ/hr',
        'Char combustion heat': 'GJ/hr',
        'Flue sensible heat': 'GJ/hr',
        'Gasifier heat-balance error': 'GJ/hr',
        'Combustor heat-balance error': 'GJ/hr',
        'Olivine circulation': 'kg/kg dry biomass',
    }

    def __init__(self, ID, ins, outs, split=0.2,
                 heat_transfer_efficiency=0.95):
        super().__init__(ID, ins, outs)
        self.split = float(split)
        self.heat_transfer_efficiency = float(heat_transfer_efficiency)

    def _run(self):
        feed = self.ins[0]
        char, gasifier_feed = self.outs
        gasifier_feed.copy_like(feed)
        char.empty()
        char.phase = 's'
        char.T = feed.T
        char.P = feed.P
        fraction = min(1.0, max(0.0, float(self.split)))
        n_char = _SolidsStreamUtils.stream_imol_total(feed, 'Char')
        n_to_combustor = n_char * fraction
        if n_to_combustor > 0:
            char.imol['Char'] = n_to_combustor
            if _SolidsStreamUtils.is_multiphase(gasifier_feed):
                for phase in gasifier_feed.phases:
                    gasifier_feed.imol[phase, 'Char'] *= 1.0 - fraction
            else:
                gasifier_feed.imol['Char'] = n_char - n_to_combustor

    def _design(self):
        self.design_results['Char to combustor'] = self.outs[0].imass['Char']


class GasifierFeedPreparer(bst.Unit):
    """Normalize gasifier feed phases without vaporizing water or reacting char."""
    _N_ins = 1
    _N_outs = 1

    def _run(self):
        feed = self.ins[0]
        out = self.outs[0]
        out.copy_like(feed)
        out.phases = (*feed.phases, 'g', 's')
        for target, IDs in (('g', ('H2', 'NH3', 'H2S')), ('s', ('Char', 'Ash'))):
            for ID in IDs:
                total = float(feed.imol[ID])
                for phase in out.phases:
                    out.imol[phase, ID] = total if phase == target else 0.0
        # M201 preserves generation steam and decomposition moisture separately.
        # Leave water where it entered; Area 200 accounts for its evaporation.

# Helf et al. (2022), Table 3 and Sec. 3.2: use their isolated/package cost
# fraction (63.23 / 80.33, same year and scale) to strip cooling, quench and
# water wash from the 2007 EUR 95M reference. Keep primary solids separation
# in the package; the downstream cooling/cleanup train is costed separately.
# The 482.8 MW capacity is as-received biomass LHV (Liu et al., SI Table B1).
@cost(basis='Thermal input', ID='Gasifier', S=482.8 * 3600, units='MJ/hr',
      CE=CEPCI_by_year[2007], cost=95e6 * (63.23 / 80.33) * 1.1, n=0.67, BM=1.0)
class EquilibriumGasifier(bst.Unit):
    """
    Dual-fluidized-bed (DFBR) gasifier — paper process chemistry.

    S201 removes the heat-balance-determined char before this unit. R202 then
    Gibbs-gasifies the complete reactive remainder; it has no second char split.
    """
   
    _units = {
        'Thermal input': 'MJ/hr',
        'Gasification heat demand': 'kJ/hr',
        'Net duty': 'kJ/hr',
        'Heat duty': 'BTU/hr',
        'Operating temperature': 'K',
        'Operating pressure': 'Pa',
    }
    _N_ins = 1
    _N_outs = 1

    def __init__(self, ID, ins, outs, products, T, P=23.0 * 6894.757293,
                 syngas_model='gibbs', *, as_received_biomass):
        super().__init__(ID, ins, outs)
        self.products = tuple(products)
        self.T = T
        self.P = P
        self.syngas_model = syngas_model
        self.as_received_biomass = as_received_biomass
        self.gasification_heat_demand = 0.0

    def _apply_gibbs_syngas(self, out):
        """Apply the selected gasifier chemistry model."""
        if self.syngas_model == 'dfbr':
            self._empirical_syngas_fallback(out)
            return
        if self.syngas_model != 'gibbs':
            raise ValueError("syngas_model must be 'gibbs' or 'dfbr'")
        self._minimize_gibbs(out)

    def _minimize_gibbs(self, out):
        """Minimize gas-phase Gibbs energy with exact elemental constraints."""
        from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

        IDs = list(self.products)
        chemicals = out.chemicals
        product_index = chemicals.get_index(IDs)
        feed_mol = np.asarray(out.mol, dtype=float)
        atom_totals = chemicals.formula_array @ feed_mol
        atom_mask = atom_totals > 1e-12
        full_formula = chemicals.formula_array[:, product_index]
        allowed = ~np.any(full_formula[~atom_mask] > 0.0, axis=0)
        IDs = [ID for ID, keep in zip(IDs, allowed) if keep]
        product_index = np.asarray(product_index)[allowed]
        atoms = atom_totals[atom_mask]
        mol_scale = max(float(atoms.sum()), 1.0)
        atoms = atoms / mol_scale
        formula = chemicals.formula_array[atom_mask][:, product_index]

        n_products = len(IDs)
        # Maximize the smallest product flow to obtain a feasible interior
        # starting point; corner solutions can trap a local optimizer at zero.
        c = np.zeros(n_products + 1)
        c[-1] = -1.0
        A_eq = np.column_stack((formula, np.zeros(len(atoms))))
        A_ub = np.column_stack((-np.eye(n_products), np.ones(n_products)))
        feasible = linprog(
            c, A_ub=A_ub, b_ub=np.zeros(n_products),
            A_eq=A_eq, b_eq=atoms,
            bounds=[(0.0, None)] * (n_products + 1), method='highs',
        )
        if not feasible.success:
            raise RuntimeError(
                'Gibbs product set cannot satisfy the gasifier elemental balance: '
                + feasible.message
            )

        upper = np.empty(len(IDs), dtype=float)
        for j in range(len(IDs)):
            coefficients = formula[:, j]
            positive = coefficients > 0
            upper[j] = np.min(atoms[positive] / coefficients[positive])
        trial = out.copy()
        trial.phase = 'g'

        def objective(mol):
            trial.empty()
            trial.phase = 'g'
            trial.T = out.T
            trial.P = out.P
            trial.imol[IDs] = np.maximum(mol, 1e-16)
            return float(trial.G)

        constraint = LinearConstraint(formula, atoms, atoms)
        initial_gibbs = objective(feasible.x[:-1])
        gibbs_scale = max(abs(initial_gibbs), 1.0)

        def scaled_objective(mol):
            return objective(mol) / gibbs_scale

        result = minimize(
            scaled_objective, feasible.x[:-1], method='SLSQP',
            bounds=Bounds(np.zeros(len(IDs)), upper),
            constraints=(constraint,),
            options={'ftol': 1e-12, 'maxiter': 1000},
        )
        if not result.success:
            self.design_results['Gibbs success'] = False
            self.design_results['Gibbs optimizer success'] = False
            self.design_results['Gibbs optimizer message'] = str(result.message)
            raise RuntimeError(
                'Gibbs minimization did not converge: ' + str(result.message)
            )
        target = np.maximum(result.x, 0.0)
        free = np.ones(len(IDs), dtype=bool)
        normalized_mol = np.zeros(len(IDs), dtype=float)
        for _ in range(len(IDs)):
            A_free = formula[:, free]
            correction = A_free.T @ np.linalg.lstsq(
                A_free @ A_free.T,
                atoms - A_free @ target[free],
                rcond=None,
            )[0]
            projected = target[free] + correction
            if np.all(projected >= -1e-12):
                normalized_mol[free] = np.maximum(projected, 0.0)
                break
            free_indices = np.flatnonzero(free)
            free[free_indices[np.argmin(projected)]] = False
        else:
            normalized_mol = feasible.x[:-1]
        imbalance = formula @ normalized_mol - atoms
        relative_error = np.max(
            np.abs(imbalance) / np.maximum(np.abs(atoms), 1e-12)
        )
        if relative_error > 1e-9:
            raise RuntimeError(
                f'Gibbs minimization violated elemental balance '
                f'(maximum relative error {relative_error:.3g})'
            )
        gibbs_objective = objective(normalized_mol)
        if not np.isfinite(gibbs_objective):
            raise RuntimeError('Gibbs minimization returned a non-finite objective')
        out.empty()
        out.phase = 'g'
        out.T = self.T
        out.P = self.P
        out.imol[IDs] = normalized_mol * mol_scale
        self.design_results['Gibbs objective'] = float(gibbs_objective * mol_scale)
        self.design_results['Gibbs iterations'] = int(result.nit)
        self.design_results['Gibbs success'] = True
        self.design_results['Gibbs optimizer success'] = True
        self.design_results['Gibbs optimizer message'] = str(result.message)

    @property
    def gasifier_heat_residual(self):
        """Overall gasification heat demand [kJ/hr] supplied by char combustion."""
        return float(self.design_results.get('Gasification heat demand', 0.0))

    def _run(self):
        feed = self.ins[0]
        out = self.outs[0]
        feed_ids = set(feed.chemicals.IDs)
        inert_ids = ('Olivine', 'Ash', 'MgO')
        candidate_ids = set(_DECOMPOSITION_OUT_IDS) | set(self.products) | set(inert_ids)
        totals = {}
        for ID in candidate_ids:
            if ID not in feed_ids:
                continue
            n = _SolidsStreamUtils.stream_imol_total(feed, ID)
            if n > 0:
                totals[ID] = n
        inerts = {ID: totals.pop(ID) for ID in inert_ids if ID in totals}
        out.empty()
        out.phase = 'g'
        out.T = self.T
        out.P = self.P
        for ID, n in totals.items():
            out.imol[ID] = n
        if totals and out.F_mass >= 1e-12:
            # Solve reactive equilibrium in a gas-only working stream.
            self._apply_gibbs_syngas(out)
        if inerts:
            out.phases = ('g', 's')
            for ID, n in inerts.items():
                out.imol['s', ID] = n
            
    def _design(self):
        # R201 is an artificial decomposition step, so an R202-only enthalpy
        # difference is not a physical gasifier duty. Use the complete Area-200
        # feed/product energy boundary closed by the S201 specification.
        heat_demand = max(0.0, float(self.gasification_heat_demand))
        # ThermoSTEAM's liquid-water LHV is negative, so the stream LHV
        # already accounts for as-received moisture. Cost needs MJ/hr.
        self.design_results['Thermal input'] = max(0.0, float(self.as_received_biomass.LHV)) / 1000
        self.design_results['Operating temperature'] = self.T
        self.design_results['Operating pressure'] = self.P
        self.design_results['Syngas model'] = self.syngas_model
        self.design_results['Gasification heat demand'] = heat_demand
        self.design_results['Net duty'] = heat_demand
        self.design_results['Heat duty'] = heat_demand * _Btu_per_kJ
        self.heat_utilities.clear()
        # Circulating olivine supplies gasifier heat physically; no purchased utility.





class _WaterGasShiftReactor(bst.Unit):
    """Isothermal equilibrium reactor for CO + H2O <-> CO2 + H2."""

    _units = {'Syngas flowrate': 'lb/hr'}
    _N_ins = 2
    _N_outs = 2

    def _init(self, T, P, pressure_drop_fraction=0.0):
        self.T = T
        self.P = P
        self.pressure_drop_fraction = float(pressure_drop_fraction)

    @staticmethod
    def _K_eq(T):
        """Return the ideal-gas WGS equilibrium constant."""
        R = 8.314  # J/mol/K
        dH_rxn_298 = -41100.0  # J/mol
        dG_rxn_298 = -28600.0  # J/mol
        K_298 = np.exp(-dG_rxn_298 / (R * 298.15))
        return K_298 * np.exp(
            -dH_rxn_298 / R * (1.0 / T - 1.0 / 298.15)
        )

    @staticmethod
    def _imol_total(stream, ID):
        value = stream.imol[ID]
        try:
            return float(np.asarray(value).sum())
        except (TypeError, ValueError):
            return float(value)

    def _run(self):
        feed, fresh_catalyst = self.ins
        out, spent_catalyst = self.outs
        spent_catalyst.copy_like(fresh_catalyst)

        n_CO = self._imol_total(feed, 'CO')
        n_H2O = self._imol_total(feed, 'Water')
        n_CO2 = self._imol_total(feed, 'CO2')
        n_H2 = self._imol_total(feed, 'H2')
        K = self._K_eq(self.T)

        # Physical bounds for forward and reverse WGS conversion.
        lo = -min(n_CO2, n_H2) * (1.0 - 1e-9)
        hi = min(n_CO, n_H2O) * (1.0 - 1e-9)

        def residual(xi):
            return (
                (n_CO2 + xi) * (n_H2 + xi)
                / (
                    max(n_CO - xi, 1e-12)
                    * max(n_H2O - xi, 1e-12)
                )
                - K
            )

        if hi - lo <= 1e-12:
            xi = 0.0
        else:
            r_lo = residual(lo)
            r_hi = residual(hi)
            if r_lo * r_hi <= 0.0:
                xi = brentq(residual, lo, hi, xtol=1e-10)
            else:
                xi = lo if abs(r_lo) < abs(r_hi) else hi

        out.empty()
        out.phase = 'g'
        out.T = self.T
        # ``self.P`` is the nominal design pressure. The live pressure follows
        # the inlet and an explicit fractional loss so neither shift bed can
        # restore pressure lost upstream.
        out.P = max(
            101325.0,
            feed.P * (1.0 - self.pressure_drop_fraction),
        )
        for ID in feed.chemicals.IDs:
            n = self._imol_total(feed, ID)
            if n > 0.0:
                out.imol[ID] = n
        out.imol['CO'] = n_CO - xi
        out.imol['Water'] = n_H2O - xi
        out.imol['CO2'] = n_CO2 + xi
        out.imol['H2'] = n_H2 + xi

    def _design(self):
        syngas = self.ins[0]
        self.design_results['Syngas flowrate'] = (
            syngas.F_mass * _lb_per_kg
        )
        duty = self.Hnet
        if abs(duty) > 1e-3:
            self.add_heat_utility(duty, syngas.T)


class HT_WaterGasShiftReactor(_WaterGasShiftReactor):
    """High-temperature water-gas-shift equilibrium reactor."""


class LT_WaterGasShiftReactor(_WaterGasShiftReactor):
    """Low-temperature water-gas-shift equilibrium reactor."""


@cost(basis='Inlet flow', ID='PSA system', S=4.74 * 3600, units='kmol/hr',
      CE=CEPCI_by_year[2007], cost=27.96e6 * 1.1, n=0.6, BM=1.0)
class PSASeparator(bst.Unit):
    """
    Pressure swing adsorption (PSA) for H2 purification from shifted syngas.

    Surrogate of the H2A block: feed near 370 psia & 43 C, activated-carbon
    style sharp split — configurable H2 recovery and dry product purity.

    Mass balance is a configurable H2 split. Electricity for bed pressure drop,
    feed pumping, and regeneration (purge) pumping follows BioSTEAM's built-in
    :class:`~biosteam.units.adsorption.AdsorptionColumn` pump model via an
    internal auxiliary unit (Kozeny–Carman / Ergun ΔP + :class:`~biosteam.units.Pump`).

    Capital cost uses 10.1016/j.renene.2024.120259 (``@cost`` on inlet flow).

    Parameters
    ----------
    P_high : float
        Adsorption / feed pressure [Pa]. Defaults to inlet stream P.
    P_low : float
        Regeneration / purge pressure [Pa] (``regeneration_fluid`` P).
    T : float
        Operating temperature [K]; defaults to inlet T.
    H2_recovery : float
        Fraction of inlet H2 moles sent to the hydrogen product (0–1).
    H2_purity_dry : float
        Target dry-basis H2 mole fraction in product (e.g. 0.99 for H2A).
    n_beds : int
        Number of adsorption vessels (mapped to 2- or 3-column trains).
    void_fraction : float
        Bed void fraction for volume sizing.
    adsorbent_density : float
        Bulk adsorbent density [kg/m3].
    cycle_time : float
        Cycle time [min] (adsorption + blowdown + purge + repressurization).
    adsorbate : str, optional
        Species removed in the auxiliary :class:`~biosteam.units.AdsorptionColumn`
        for power sizing. Defaults to the dominant non-H2 impurity in the feed.
    superficial_velocity : float
        Superficial gas velocity for the auxiliary column [m/hr].
    adsorbent : str
        Adsorbent name for the auxiliary column (e.g. ``'MolecularSieves'``).
    isotherm_model : str or callable
        Isotherm for auxiliary bed sizing (``'Langmuir'``, ``'Freundlich'``, or callable).
    isotherm_args : tuple
        Parameters for ``isotherm_model``.
    """
    _N_ins = 1
    _N_outs = 2
    _units = {
        'Inlet flow': 'kmol/hr',
        'Hydrogen out flow': 'lb/hr',
        'Number of beds': '-',
        'Bed volume per bed': 'm^3',
        'Total adsorbent mass': 'kg',
        'H2 recovery': '-',
        'H2 purity (dry)': '-',
        'Bed pressure drop': 'Pa',
        'Feed pump power': 'kW',
        'Regeneration pump power': 'kW',
        'Adsorption electricity': 'kW',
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
        adsorbate=None,
        superficial_velocity=720.0,
        adsorbent='MolecularSieves',
        isotherm_model='Langmuir',
        isotherm_args=(0.05, 40.0),
        impurity_recoveries=None,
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
        self.adsorbate = adsorbate
        self.superficial_velocity = superficial_velocity
        self.adsorbent_name = adsorbent
        self.isotherm_model = isotherm_model
        self.isotherm_args = isotherm_args
        self.impurity_recoveries = {
            'N2': 0.002, 'CH4': 0.001, 'CO': 0.0005, 'CO2': 0.0001,
        } if impurity_recoveries is None else dict(impurity_recoveries)
        self._load_components()

    def _load_components(self):
        regen = Stream(phase='g', thermo=self.thermo)
        adsorbent_in = Stream(phase='l', thermo=self.thermo)
        # register=False: sizing/power only; capital is from @cost('PSA system')
        self.auxiliary(
            'adsorption',
            bst.AdsorptionColumn,
            ins=(self.ins[0], regen, adsorbent_in),
            outs=('', '', ''),
            register=False,
            adsorbate=self.adsorbate or 'CO2',
            regeneration_fluid={'H2': 1.0},
            cycle_time=self.cycle_time / 60.0,
            superficial_velocity=self.superficial_velocity,
            void_fraction=self.void_fraction,
            rho_adsorbent=self.adsorbent_density,
            adsorbent=self.adsorbent_name,
            isotherm_model=self.isotherm_model,
            isotherm_args=self.isotherm_args,
            regeneration_isotherm_model=self.isotherm_model,
            regeneration_isotherm_args=self.isotherm_args,
            LUB_forced=0.6096,
            P=self.P_high or 101325,
            N_columns=3,
        )

    def _pick_adsorbate(self, feed):
        if self.adsorbate:
            return self.adsorbate
        skip = {'H2', 'Water', 'H2O'}
        best_ID, best_n = 'CO2', 0.0
        for ID in feed.chemicals.IDs:
            if ID in skip:
                continue
            n = float(feed.imol[ID])
            if n > best_n:
                best_ID, best_n = ID, n
        return best_ID

    def _bed_train_configuration(self):
        """Map ``n_beds`` to BioSTEAM's 2/3-column trains and parallel count."""
        n = self.n_beds
        if n <= 2:
            return n, 1
        if n % 3 == 0:
            return 3, n // 3
        if n % 2 == 0:
            return 2, n // 2
        return 3, int(ceil(n / 3))

    def _regeneration_fluid_spec(self, T):
        return {'H2': 1.0, 'T': T, 'P': self.P_low, 'phase': 'g'}

    def _update_adsorption_auxiliary(self, feed, P, T):
        ads = self.adsorption
        N_columns, n_trains = self._bed_train_configuration()
        adsorbate = self._pick_adsorbate(feed)
        ads.adsorbate = adsorbate
        ads.P = P
        ads.cycle_time = self.cycle_time / 60.0
        ads.superficial_velocity = self.superficial_velocity
        ads.void_fraction = self.void_fraction
        ads.rho_adsorbent = self.adsorbent_density
        ads.adsorbent = self.adsorbent_name
        ads.N_columns = N_columns
        ads.regeneration_fluid = self._regeneration_fluid_spec(T)
        self.parallel['adsorption'] = n_trains

    @staticmethod
    def _gas_viscosity_safe(stream, default=1.8e-5):
        """
        Mixture viscosity [kg/m/s]. thermo may fail for some light
        hydrocarbons (e.g. C2H2) at PSA pressure — use molar average
        over components that evaluate, else ``default``.
        """
        try:
            mu = stream.get_property('mu', 'kg/m/s')
            if np.isfinite(mu) and mu > 0:
                return mu
        except Exception:
            pass
        weights, mus = [], []
        for ID in stream.chemicals.IDs:
            n = float(stream.imol[ID])
            if n <= 1e-12:
                continue
            try:
                mu_i = stream.chemicals[ID].mu(stream.T, stream.P)
                if np.isfinite(mu_i) and mu_i > 0:
                    weights.append(n)
                    mus.append(mu_i)
            except Exception:
                continue
        if not weights:
            return default
        n_tot = sum(weights)
        return sum(w * m for w, m in zip(weights, mus)) / n_tot

    def _adsorption_bed_pressure_drop(self, ads, stream, velocity_m_per_hr):
        """Bed ΔP via BioSTEAM's ``adsorption_bed_pressure_drop`` (Ergun / Kozeny–Carman)."""
        from biosteam.units.adsorption import adsorption_bed_pressure_drop
        return adsorption_bed_pressure_drop(
            D=ads.particle_diameter,
            rho=stream.rho,
            mu=self._gas_viscosity_safe(stream),
            epsilon=ads.void_fraction,
            u=velocity_m_per_hr / 3600.0,
            L=ads.total_length,
        )

    def _regeneration_superficial_velocity(self, ads):
        """Solve purge velocity when possible; BioSTEAM names the objective ``_regeneration_time_objective``."""
        if not ads.regeneration_fluid or ads.column_length <= 0:
            return ads.superficial_velocity
        if not hasattr(ads, '_estimate_regeneration_time'):
            ads._estimate_regeneration_time = ads._regeneration_time_objective
        try:
            return ads._solve_regeneration_velocity()
        except Exception:
            return ads.superficial_velocity

    def _design_adsorption_electricity(self, ads, feed, P, T):
        """
        Feed and regeneration pump power from :class:`~biosteam.units.AdsorptionColumn`
        sizing (``_size_columns`` + Ergun ΔP + :class:`~biosteam.units.Pump`).

        No auxiliary capital or pump purchase costs are added — ``@cost`` covers
        the whole PSA system installed cost.
        """
        ads_feed = ads.ins[0]
        ads_feed.copy_like(feed)
        ads_feed.P = P
        ads_feed.T = T
        if ads_feed.F_vol < 1e-12 or ads_feed.F_mass < 1e-12:
            ads.column_length = ads.total_length = 0.0
            ads.area = ads.diameter = 0.0
            return 0.0, 0.0, 0.0, 0.0
        try:
            ads._size_columns()
        except ZeroDivisionError:
            ads.column_length = ads.total_length = 0.0
            ads.area = ads.diameter = 0.0
            return 0.0, 0.0, 0.0, 0.0
        n_trains = self.parallel.get('adsorption', 1)
        feed_pump_kW = regen_pump_kW = 0.0
        dP = 0.0
        if ads.column_length > 0:
            dP = self._adsorption_bed_pressure_drop(ads, feed, ads.superficial_velocity)
            pump = ads.pump
            pump.ins[0].copy_like(feed)
            pump.outs[0].copy_like(feed)
            pump.outs[0].P = P
            pump.P = max(P - feed.P, 0.0) + dP
            pump.simulate()
            feed_pump_kW = pump.power_utility.consumption
            pump.baseline_purchase_costs.clear()
            pump.purchase_costs.clear()
            pump.installed_costs.clear()
            if ads.regeneration_fluid:
                regen_u = self._regeneration_superficial_velocity(ads)
                regen_feed = ads.ins[1]
                regen_feed.reset(**self._regeneration_fluid_spec(T))
                regen_out = ads.outs[1]
                regen_out.copy_like(regen_feed)
                dP_regen = self._adsorption_bed_pressure_drop(ads, regen_feed, regen_u)
                rpump = ads.regeneration_pump
                rpump.ins[0].copy_like(regen_feed)
                rpump.outs[0].copy_like(regen_out)
                rpump.P = max(regen_out.P - regen_feed.P, 0.0) + dP_regen
                rpump.simulate()
                regen_pump_kW = rpump.power_utility.consumption
                rpump.baseline_purchase_costs.clear()
                rpump.purchase_costs.clear()
                rpump.installed_costs.clear()
        total_kW = (feed_pump_kW + regen_pump_kW) * n_trains
        self.add_power_utility(total_kW)
        return (
            feed_pump_kW * n_trains,
            regen_pump_kW * n_trains,
            dP,
            total_kW,
        )

    def _run(self):
        feed = self.ins[0]
        product, tail = self.outs
        product.copy_like(feed)
        tail.copy_like(feed)
        product.phase = tail.phase = 'g'

        P = (
            min(self.P_high, feed.P)
            if self.P_high is not None else feed.P
        )
        T = self.T if self.T is not None else feed.T
        product.T = tail.T = T
        product.P = P
        # PSA tail gas leaves during bed depressurization/regeneration. Keeping
        # it at adsorption pressure creates free pressure and contradicts
        # ``P_low`` used by the regeneration design.
        tail.P = min(P, self.P_low)

        n_H2 = float(feed.imol['H2'])
        n_H2_prod = n_H2 * self.H2_recovery
        n_H2_tail = n_H2 - n_H2_prod

        product.imol['H2'] = n_H2_prod
        tail.imol['H2'] = n_H2_tail

        # Species-specific impurity slip; water and acid gases stay in the tail.
        candidate_slip = {}
        for ID in feed.chemicals.IDs:
            if ID == 'H2':
                continue
            n = float(feed.imol[ID])
            tail.imol[ID] = n
            product.imol[ID] = 0.0
            candidate_slip[ID] = n * self.impurity_recoveries.get(ID, 0.0)

        purity = self.H2_purity_dry
        dry_candidate = sum(
            n for ID, n in candidate_slip.items() if ID not in ('Water', 'H2O')
        )
        dry_limit = (
            n_H2_prod * (1.0 - purity) / max(purity, 1e-12)
            if purity < 1.0 else 0.0
        )
        scale = min(1.0, dry_limit / dry_candidate) if dry_candidate > 0 else 0.0
        for ID, n_candidate in candidate_slip.items():
            slip = n_candidate * scale
            product.imol[ID] = slip
            tail.imol[ID] = float(feed.imol[ID]) - slip

    def _design(self):
        feed = self.ins[0]
        product = self.outs[0]
        P = (
            min(self.P_high, feed.P)
            if self.P_high is not None else feed.P
        )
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

        # BioSTEAM AdsorptionColumn pump model (bed ΔP + feed & regeneration pumps)
        self._update_adsorption_auxiliary(feed, P, T)
        feed_pump_kW, regen_pump_kW, dP, adsorption_kW = self._design_adsorption_electricity(
            self.adsorption, feed, P, T
        )

        Design = self.design_results
        Design['Inlet flow'] = feed.F_mol
        Design['Hydrogen out flow'] = product.F_mass * _lb_per_kg
        Design['Number of beds'] = self.n_beds
        Design['Bed volume per bed'] = V_m3_per_bed
        Design['Total adsorbent mass'] = m_ads
        Design['H2 recovery'] = self.H2_recovery
        Design['H2 purity (dry)'] = y_H2_dry
        Design['Bed pressure drop'] = dP
        Design['Feed pump power'] = feed_pump_kW
        Design['Regeneration pump power'] = regen_pump_kW
        Design['Adsorption electricity'] = adsorption_kW







@cost(basis='Syngas flowrate', ID='Tar reformer and WGS train',
      S=1046.06 * 3600, units='kg/hr', CE=CEPCI_by_year[2007],
      cost=9.54e6 * 1.1, n=0.67, BM=1.0)
class TarReformer(bst.Unit):
    """
    Tar / methane reformer (R-301).

    Default conversions are the paper DFBR near-complete CH4/tar set. Legacy
    BCL Table 4 conversions remain available as ``BCL_CONVERSIONS``.

    Capital is the paper's single combined ``WGS and tar cracker`` erected-
    cost correlation; R401 and R402 therefore carry no separate capital cost.
    """
    _units = {
        'Syngas flowrate': 'kg/hr',
        'Wet syngas STP flow': 'm3/hr',
        'Catalyst bed volume': 'm3',
        'Catalyst inventory': 'kg',
        'GHSV': '1/hr',
        'Daily catalyst replacement': '%/day',
        'Al2O3 catalyst makeup': 'kg/hr',
        'NiO catalyst makeup': 'kg/hr',
        'Total catalyst makeup': 'kg/hr',
    }
    _N_ins = 3
    _N_outs = 2

    # Legacy BCL Table 4 conversions (optional; not used on the paper path).
    BCL_CONVERSIONS = {
        'CH4': 0.20,
        'C2H6': 0.90,
        'C2H4': 0.50,
        'C10H8': 0.95,
        'C6H6': 0.70,
        'NH3': 0.70,
        'C2H2': 1.0,
    }
    # Paper DFBR: tar reforming is the CH4/tar destruction step (no separate
    # downstream SMR). Near-complete CH4 conversion is required so steam-
    # gasification equilibrium CH4 still reaches the WGS/PSA H2 train.
    DFBR_CONVERSIONS = {
        'CH4': 0.99,
        'C2H6': 0.99,
        'C2H4': 0.99,
        'C10H8': 0.99,
        'C6H6': 0.99,
        'NH3': 0.70,
        'C2H2': 1.0,
    }

    @staticmethod
    def _imol_total(stream, ID):
        val = stream.imol[ID]
        try:
            return float(np.asarray(val).sum())
        except (TypeError, ValueError):
            return float(val)

    @staticmethod
    def _build_reactions(chemicals, conversions):
        kw = dict(chemicals=chemicals)
        specs = (
            ('CH4', 'CH4 + Water -> CO + 3H2', 'CH4'),
            ('C2H6', 'C2H6 + 3Water -> 2CO + 5H2', 'C2H6'),
            ('C2H4', 'C2H4 + 2Water -> 2CO + 4H2', 'C2H4'),
            ('C10H8', 'C10H8 + 10Water -> 10CO + 14H2', 'C10H8'),
            ('C6H6', 'C6H6 + 6Water -> 6CO + 9H2', 'C6H6'),
            ('C2H2', 'C2H2 + 2Water -> 2CO + 3H2', 'C2H2'),
            ('NH3', '2NH3 -> N2 + 3H2', 'NH3'),
        )
        rxns = []
        for key, eqn, reactant in specs:
            if reactant not in chemicals.IDs:
                continue
            X = conversions.get(key, 0.0)
            if X > 0:
                rxns.append(Rxn(eqn, reactant, X=X, **kw))
        return ParallelRxn(rxns)

    def __init__(self, ID, ins, outs, T, P=101325, X=None, conversions=None,
                 GHSV=2000.0, catalyst_bulk_density=508.0,
                 catalyst_replacement_per_day=0.01,
                 NiO_mass_fraction=1.45 / (21.0 + 1.45)):
        super().__init__(ID, ins, outs)
        self.T = T
        self.P = P
        self.GHSV = float(GHSV)
        self.catalyst_bulk_density = float(catalyst_bulk_density)
        self.catalyst_replacement_per_day = float(catalyst_replacement_per_day)
        self.NiO_mass_fraction = float(NiO_mass_fraction)
        if conversions is None:
            conversions = (
                {k: X for k in self.DFBR_CONVERSIONS}
                if X is not None
                else dict(self.DFBR_CONVERSIONS)
            )
            if X is not None:
                conversions['C2H2'] = 1.0
        self.conversions = conversions
        self.reactions = self._build_reactions(self.chemicals, conversions)

    def _size_catalyst_makeup(self, feed, alumina_makeup, nickel_makeup):
        """Size inventory by wet-feed GHSV and replace a fraction each day.

        Spath and Ringer (2005) size the tar-reformer catalyst at 2,000 h^-1
        using gas volume at 60 degF and 1 atm, then replace 1% of the total
        inventory each day in the non-regenerated design. The feed flow here
        includes added steam, so gasifier yield/composition and steam addition
        all propagate into catalyst use.  Bulk density is an explicit design
        parameter because the report does not specify it.
        """
        if self.GHSV <= 0.0:
            raise ValueError('Tar-reformer GHSV must be positive')
        if self.catalyst_bulk_density <= 0.0:
            raise ValueError('Tar-reformer catalyst bulk density must be positive')
        if not 0.0 <= self.catalyst_replacement_per_day <= 1.0:
            raise ValueError('Tar catalyst replacement must be between 0 and 1 per day')
        if not 0.0 <= self.NiO_mass_fraction <= 1.0:
            raise ValueError('Tar catalyst NiO mass fraction must be between 0 and 1')

        T_stp = (60.0 - 32.0) * 5.0 / 9.0 + 273.15
        P_stp_kPa = 101.325
        R_kPa_m3_per_kmol_K = 8.314462618
        wet_syngas_stp = (
            feed.F_mol * R_kPa_m3_per_kmol_K * T_stp / P_stp_kPa
        )
        bed_volume = wet_syngas_stp / self.GHSV
        inventory = bed_volume * self.catalyst_bulk_density
        total_makeup = inventory * self.catalyst_replacement_per_day / 24.0

        alumina_makeup.empty()
        nickel_makeup.empty()
        alumina_makeup.phase = nickel_makeup.phase = 's'
        nickel_makeup.imass['NiO'] = total_makeup * self.NiO_mass_fraction
        alumina_makeup.imass['Al2O3'] = total_makeup * (1.0 - self.NiO_mass_fraction)
        self._wet_syngas_stp = wet_syngas_stp
        self._catalyst_bed_volume = bed_volume
        self._catalyst_inventory = inventory

    def _run(self):
        feed, alumina_makeup, nickel_makeup = self.ins
        out, spent_catalyst = self.outs
        self.reactions.reset_chemicals(self.chemicals)
        self._size_catalyst_makeup(feed, alumina_makeup, nickel_makeup)

        work = Stream(ID=None, phase='g', thermo=self.thermo, T=feed.T, P=feed.P)
        for ID in feed.chemicals.IDs:
            n = self._imol_total(feed, ID)
            if n > 0:
                work.imol[ID] = n
        self.reactions(work)

        out.empty()
        out.phase = 'g'
        out.T = self.T
        out.P = self.P
        for ID in feed.chemicals.IDs:
            n = work.imol[ID]
            if n > 0:
                out.imol[ID] = n

        spent_catalyst.mix_from((alumina_makeup, nickel_makeup))
        spent_catalyst.phase = 's'

    def _design(self):
        syngas = self.ins[0]
        self.design_results['Syngas flowrate'] = syngas.F_mass
        self.design_results['Wet syngas STP flow'] = self._wet_syngas_stp
        self.design_results['Catalyst bed volume'] = self._catalyst_bed_volume
        self.design_results['Catalyst inventory'] = self._catalyst_inventory
        self.design_results['GHSV'] = self.GHSV
        self.design_results['Daily catalyst replacement'] = 100.0 * self.catalyst_replacement_per_day
        al2o3 = float(self.ins[1].imass['Al2O3'])
        nio = float(self.ins[2].imass['NiO'])
        self.design_results['Al2O3 catalyst makeup'] = al2o3
        self.design_results['NiO catalyst makeup'] = nio
        self.design_results['Total catalyst makeup'] = al2o3 + nio
        duty = self.Hnet
        if abs(duty) > 1e-3:
            self.add_heat_utility(duty, self.T, self.T)




