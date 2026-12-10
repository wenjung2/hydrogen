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
    


from functools import lru_cache
from itertools import count
from math import isfinite

import biosteam as bst
import thermosteam as tmo
import biorefinery
from ._process_settings import _install_fired_utility_stream_guard

__all__ = ('create_hydrogen_system', 'sys_hydrogen')

chemicals = biorefinery.create_H2_chemicals()
tmo.settings.set_thermo(chemicals)

_flowsheet_ids = count(1)
Pa_per_psi = 6894.76
_DFBR_FEED_DRY_KG_HR = 83_333.33333
_DFBR_FEED_MOISTURE = 0.20
_DFBR_SB_RATIO = 0.80
_WU_SHIFT_STEAM_KG_PER_KG_C = 1.3
_SHIFT_STEAM_CO_RATIO = (
    _WU_SHIFT_STEAM_KG_PER_KG_C * 12.011 / 18.01528
)  # mol fresh H2O/mol C in CO, Wu et al.


class _ResetCompatibleMultistageCompressor(bst.MultistageCompressor):
    """Maintain consistent K301 setup and intercooling across cache resets.

    The local BioSTEAM ``MultistageCompressor.reset_cache(**kwargs)`` accepts
    only keyword arguments, while ``System.reset_cache`` passes ``isdynamic``
    positionally. A failed uncertainty sample therefore used to abort the
    entire evaluation during recovery instead of being recorded as NaN.
    """

    _N_outs = 2

    def reset_cache(self, isdynamic=None):
        bst.Unit.reset_cache(self, isdynamic)
        self._old_specifications = None

    def _setup(self):
        super()._setup()
        last_cooler = self.hxs[-1]
        if last_cooler._outs is self._outs:
            # The native train shares its single outlet port with the last
            # cooler. This train has a separate collected-liquid outlet.
            last_cooler._init_outs((tmo.Stream(thermo=self.thermo),))
            for compressor in self.compressors[1:]:
                compressor.ins[0] = tmo.Stream(phase='g', thermo=self.thermo)

    def _run(self):
        feed = self.ins[0]
        discharge, condensate = self.outs
        condensate.empty()
        condensate.phase = 'l'
        condensate.T = feed.T
        condensate.P = feed.P
        stages = self.compressors
        pressure = feed.P
        for i, (compressor, cooler) in enumerate(zip(stages, self.hxs)):
            # Use live conditions so cold starts and cache resets agree.
            pressure *= self.pr
            compressor.P = pressure
            cooler.T = feed.T
            for unit in (compressor, cooler):
                unit._setup()
                unit._run()
            cooled = cooler.outs[0]
            if i == len(stages) - 1:
                # The existing F302 performs the final discharge knockout.
                discharge.copy_like(cooled)
            else:
                vapor = stages[i + 1].ins[0]
                if len(cooled.phases) > 1:
                    vapor.copy_like(cooled['g'])
                    condensate.mol[:] += cooled['l'].mol
                elif cooled.phase == 'l':
                    vapor.empty()
                    vapor.T, vapor.P = cooled.T, cooled.P
                    condensate.mol[:] += cooled.mol
                else:
                    vapor.copy_like(cooled)
                vapor.phase = 'g'


@lru_cache(maxsize=64)
def _co2_compression_work_and_cooling(P_in, T_in, P_out, T_out):
    """Real-fluid, six-stage intercooled pure-CO2 screening model."""
    from CoolProp.CoolProp import PropsSI

    pressure_ratio = (P_out / P_in) ** (1.0 / 6.0)
    pressure, temperature = P_in, T_in
    shaft_work = 0.0
    cooling = []
    for _ in range(6):
        h_in = PropsSI('H', 'P', pressure, 'T', temperature, 'CO2')
        s_in = PropsSI('S', 'P', pressure, 'T', temperature, 'CO2')
        pressure *= pressure_ratio
        h_ideal = PropsSI('H', 'P', pressure, 'S', s_in, 'CO2')
        work = (h_ideal - h_in) / 0.78
        shaft_work += work
        h_hot = h_in + work
        h_cold = PropsSI('H', 'P', pressure, 'T', T_out, 'CO2')
        T_hot = PropsSI('T', 'P', pressure, 'H', h_hot, 'CO2')
        cooling.append((max(0.0, h_hot - h_cold), T_hot))
        temperature = T_out
    return shaft_work / 0.95 / 3.6e6, tuple(cooling)


class _ProcessCO2Compression(bst.units.CO2Compression, bst.Facility):
    """Common export compressor sized for all captured CO2."""

    network_priority = 4

    _units = {
        **bst.units.CO2Compression._units,
        'Process compression power': 'kW',
        'CHP conditioning power': 'kW',
    }

    def _design(self):
        super()._design()
        self.design_results['Process compression power'] = 0.0
        self.design_results['CHP conditioning power'] = 0.0
        feed, product = self.ins[0], self.outs[0]
        mass = feed.imass['CO2']
        if mass <= 0.0 or product.P <= feed.P:
            return
        specific_power, intercooling = _co2_compression_work_and_cooling(
            feed.P, feed.T, product.P, product.T,
        )
        flue_CO2 = feed.source.ins[1]
        chp_mass = flue_CO2.source.design_results['CHP CO2 captured']
        self.design_results['Process compression power'] = (mass - chp_mass) * specific_power
        self.design_results['CHP conditioning power'] = chp_mass * specific_power
        for heat, T_hot in intercooling:
            if heat > 0.0:
                self.add_heat_utility(-mass * heat / 1000.0, T_hot, product.T)

    def _cost(self):
        super()._cost()
        # Replace the inherited power correlation, not its equipment cost.
        self.power_utility.consumption = (
            self.design_results['Process compression power']
            + self.design_results['CHP conditioning power']
        )


class _BoilerFlueCooler(bst.HXutility, bst.Facility):
    network_priority = 1.25


class _BoilerFlueKnockout(bst.Flash, bst.Facility):
    network_priority = 1.5


class _CombustionFlueMixer(bst.Mixer, bst.Facility):
    network_priority = 1.75


class _HydrogenBoilerTurbogenerator(bst.BoilerTurbogenerator):
    """Keep the existing ash utility charge without mutating a shared price."""

    @property
    def ash_disposal_price(self):
        return self._ash_disposal_price

    @ash_disposal_price.setter
    def ash_disposal_price(self, value):
        self._ash_disposal_price = float(value)

    def _load_operation_costs(self):
        super()._load_operation_costs()
        if not self.ash_disposal.price:
            self._utility_cost -= self.ash_disposal.F_mass * self.ash_disposal_price


def _build_hydrogen_system(scenario, combustor_oxidant):
    """Build units and bind each process specification to this case."""
    ccs_enabled = scenario in (2, 3)

    #%%
    # =============================================================================
    # Area 1: Feed handling & drying
    # =============================================================================
    # Plant scale placeholder; U101 specification sets the live basis
    # (2,000 dry metric t/day @ 20% moisture → ~104,166.67 kg/hr wet).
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


    HTS_catalyst = tmo.Stream(
        'HTS_catalyst', Fe2O3=1, units='kg/hr', phase='s',)

    LTS_catalyst = tmo.Stream(
        'LTS_catalyst', CuO=1, units='kg/hr', phase='s',)

    water_gasification = tmo.Stream('water_gasification',
                                    water=1,
                                    phase='l',
                                    T=25+273.15,
                                    P=101325)


    H101 = bst.HXutility('H101', ins=water_gasification, outs='',
                           T=100+273.15,
                           rigorous=True)

    U101 = bst.ConveyingBelt('U101', ins=feedstock, outs='')
    @U101.add_specification(
        run=True,
        args=[_DFBR_FEED_DRY_KG_HR, _DFBR_FEED_MOISTURE, 0.349, 0.227, 0.207, 0.045],
    )
    def set_feedstock_composition(
            feedstock_dry_flow, water_content, glucan_dry, xylan_dry,
            lignin_dry, ash_dry):
        """Scale the user's biochemical feedstock composition and moisture."""
        cs = U101.ins[0]
        specified = ('Water', 'Glucan', 'Xylan', 'Lignin', 'Ash')
        other = [i.ID for i in cs.available_chemicals if i.ID not in specified]
        other_total = sum(float(cs.imass[i]) for i in other)
        other_fraction = {
            i: float(cs.imass[i]) / other_total for i in other
        } if other_total else {}
        moisture = min(0.95, max(0.0, float(water_content)))
        dry_flow = float(feedstock_dry_flow)
        specified_dry = {
            'Glucan': float(glucan_dry),
            'Xylan': float(xylan_dry),
            'Lignin': float(lignin_dry),
            'Ash': float(ash_dry),
        }
        remaining_fraction = max(0.0, 1.0 - sum(specified_dry.values()))
        updated = {
            ID: dry_flow * fraction for ID, fraction in specified_dry.items()
        }
        updated.update({
            ID: dry_flow * remaining_fraction * fraction
            for ID, fraction in other_fraction.items()
        })
        updated['Water'] = dry_flow * moisture / (1.0 - moisture)
        cs.reset_flow(units='kg/hr', **updated)


    def _set_feedstock_basis(dry_kg_hr, moisture):
        args = list(U101.specifications[0].args)
        args[0] = float(dry_kg_hr)
        args[1] = float(moisture)
        U101.specifications[0].args = tuple(args)
        U101.run()


    def _set_gasifier_sb_ratio(value):
        H101.specifications[0].args = (float(value),)

    U102 = bst.Shredder('U102', ins=U101-0, outs='')

    U103 = bst.HammerMill('U103', ins=U102-0, outs='')

    U104 = biorefinery.HeatIntegratedDrumDryer('U104', ins=(U103-0, '', ''),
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
                         moisture_content=0.1,
                         utility_agent='Steam')


    @H101.add_specification(run=True, args=[0.8])
    def adjust_water_gasification_amount(sb_ratio):
        """Set steam/biomass ratio on the bone-dry gasifier-feed basis."""
        water = H101.ins[0]
        dried = U104.outs[0]
        dry_biomass = dried.F_mass - float(dried.imass['Water'])
        water.imass['H2O'] = sb_ratio * dry_biomass


    # =============================================================================
    # Area 2: Decomposition & Gasification
    # =============================================================================

    _P_GASIFIER = 23.0 * 6894.757293  # 23 psia (1.59 bar), NREL/TP-510-37408
    # The combustor remains hotter than the gasifier so circulating olivine/MgO
    # transfers heat in the physically correct direction.
    _T_COMBUSTOR = 1050.0 + 273.15
    # BCL indirectly heated DFBR basis used by Wu, Lan, and Yao: 1598 degF
    # (870 degC) and 23 psia. The 956 degC optimum in Renewable Energy 225
    # (2024) belongs to its separate air-steam sewage-sludge gasification case.
    # Wu et al. Table S10 reports raw syngas leaving gasification at 856.54 degC.
    _T_GASIFIER_DFBR = 856.54 + 273.15
    _COMBUSTOR_EXCESS_AIR = 0.12  # initial guess; solved below

    _CYCLONE_FINES_RECOVERY = 1.0  # secondary cyclone plus polishing filter
    _PRIMARY_CYCLONE_RECOVERY = 0.999
    # keep a paper-like heat-carrier inventory. Scaling olivine to the full
    # Gibbs isothermal duty (~100+ lb/lb) makes char-only combustor fuel impossible
    # (olivine reheat > char HHV). Paper path burns char only — no makeup NG.
    _OLIVINE_LB_PER_DRY_LB_DFBR = 27.0 # from NREL
    _olivine_lb_per_dry_lb = _OLIVINE_LB_PER_DRY_LB_DFBR
    _ASH_K_WT_FRAC = 0.002  # potassium in ash, wt fraction
    _MGO_PER_K_MOL = 2.0
    _LB_PER_KG = 2.20462


    hot_recycled_olivine = tmo.Stream(
        'hot_recycled_olivine', Olivine=1, phase='s', T=_T_COMBUSTOR, P=_P_GASIFIER)

    fresh_olivine = tmo.Stream(
        'fresh_olivine', Olivine=1, phase='s', T=25+273.15, P=101325,
        price=biorefinery.price['makeup_olivine'])

    makeup_mgo = tmo.Stream(
        'makeup_mgo', MgO=1, phase='s', T=25+273.15, P=101325,
        price=biorefinery.price['makeup_MgO'])


    R201 = biorefinery.DecompositionReactor(
        'R201', ins=U104-0, outs='decomposed_biomass')

    S201 = biorefinery.GasifierCharSplitter(
        'S201', ins=R201-0,
        outs=('char_for_combustion', 'gasifier_feed_after_char_split'),
        split=0.15 / 0.46, heat_transfer_efficiency=0.95,)


    M201 = bst.Mixer('M201',
                     ins=(S201-1, H101-0),
                     outs='steam_biomass_gasifier_feed',
                     rigorous=False, conserve_phases=True)

    P201 = biorefinery.GasifierFeedPreparer(
        'P201', ins=M201-0, outs='gas_before_gasifier')

    M202 = bst.Mixer('M202',
                     ins=(P201-0, hot_recycled_olivine, fresh_olivine, makeup_mgo),
                     outs='gasifier_feed_with_bed',
                     # Adiabatic mixing; do not VLE-flash the solid bed.
                     rigorous=False, conserve_phases=True)

    def _dried_feed_kg_hr():
        U104.run()
        dried = U104.outs[0]
        return float(dried.F_mass - dried.imass['Water'])


    def _dry_feed_lb_hr():
        return _dried_feed_kg_hr() * _LB_PER_KG


    def _olivine_circulation_kg_hr():
        return _olivine_lb_per_dry_lb * _dry_feed_lb_hr() / _LB_PER_KG


    _OLIVINE_CP = 0.884  # kJ/kg/K

    GASIFIER_PRODUCTS = [
        'H2', 'CO', 'CO2', 'CH4', 'Water', 'N2', 'NH3', 'H2S', 'COS',
    ]

    R202 = biorefinery.EquilibriumGasifier(
        'R202', ins=M202-0, outs='raw_syngas',
        products=GASIFIER_PRODUCTS, T=_T_GASIFIER_DFBR, P=_P_GASIFIER,
        syngas_model='gibbs', as_received_biomass=feedstock)


    # Keep solids separation in the material balance, but book its capital
    # under the R202 package (Helf et al., Sec. 3.2 includes cyclones/filters).
    S202 = biorefinery.GasifierPrimaryCyclone(
        'S202', ins=R202-0, outs=('syngas_from_primary_cyclone', 'cyclone_solids'),
        solids_recovery=_PRIMARY_CYCLONE_RECOVERY, cost_in_gasifier_package=True)

    sand_ash_waste = tmo.Stream(
        'sand_ash_waste', phase='s', price=biorefinery.price['solids_disposal'])

    S203 = biorefinery.GasifierFinesCyclone(
        'S203', ins=S202-0, outs=('syngas_to_kinetic', 'cyclone_fines'),
        fines_recovery=_CYCLONE_FINES_RECOVERY, cost_in_gasifier_package=True)

    comb_air = tmo.Stream(
        'comb_air', phase='g', T=25+273.15, P=101325, units='kmol/hr')

    # Ambient air N2/O2 molar ratio (~3.76). Used when combustor_oxidant='air'.
    _AIR_N2_PER_O2 = 0.79 / 0.21


    asu_air = tmo.Stream(
        'asu_air', phase='g', T=25+273.15, P=101325, units='kmol/hr')
    asu_oxygen = tmo.Stream(
        'asu_oxygen', phase='g', T=25+273.15, P=101325, units='kmol/hr')
    asu_nitrogen = tmo.Stream(
        'asu_nitrogen', phase='g', T=25+273.15, P=101325, units='kmol/hr')

    U201 = biorefinery.CryogenicAirSeparation(
        'U201', ins=asu_air, outs=(asu_oxygen, asu_nitrogen))

    # Paper DFBR: oxyfuel char combustor burns char only (100% C) — no makeup NG.
    # Stream kept empty for wiring / TEA bookkeeping compatibility; never sized.
    combustor_ng = tmo.Stream(
        'combustor_ng', CH4=0, units='kg/hr',
        price=biorefinery.price['natural_gas'])

    M203 = bst.Mixer(
        'M203', ins=(S201-0, S202-1), outs='solids_to_combustor',
        rigorous=False,)

    R203 = biorefinery.CharCombustor(
        'R203',
        ins=(M203-0, comb_air, combustor_ng),
        outs=('char_combustor_flue', hot_recycled_olivine, 'bed_solids_purge'),
        T=_T_COMBUSTOR, excess_air=_COMBUSTOR_EXCESS_AIR,
        oxidant_n2_per_o2=0.0)  # ASU O2 default; air wired in _configure_process_architecture

    # Condition the combustor flue before post-combustion capture.  The first
    # exchanger exposes high-grade flue sensible heat to the plant HXN; the second
    # provides the remaining cooling to the 40 degC absorber-feed condition.  The
    # flash removes condensed water so A401 is sized on dry, conditioned flue
    # rather than the raw 1050 degC combustor outlet.
    S204 = biorefinery.GasifierFinesCyclone(
        'S204', ins=R203-0,
        outs=('combustor_flue_dedusted', 'combustor_flue_dust'),
        fines_recovery=0.99,
    )
    H204 = bst.HXutility(
        'H204', ins=S204-0, outs='combustor_flue_heat_recovered',
        # Stop at 550 degC: this retains a feasible high-grade recovery target for
        # the current plant heat sinks. H205 rejects the remaining low-grade heat.
        T=550.0 + 273.15,
    )
    H205 = bst.HXutility(
        'H205', ins=H204-0, outs='combustor_flue_cooled',
        T=40.0 + 273.15, rigorous=True,
    )
    F204 = bst.Flash(
        'F204', ins=H205-0,
        outs=('conditioned_combustor_flue', 'combustor_flue_condensate'),
        T=40.0 + 273.15, P=101325,
    )


    @F204.add_specification(run=True)
    def _preserve_combustor_flue_pressure():
        """Knock out water at the live flue pressure without creating pressure."""
        F204.P = F204.ins[0].P


    M204 = bst.Mixer(
        'M204', ins=(S203-1, R203-2, S204-1),
        outs=sand_ash_waste, rigorous=False,
    )


    @U201.add_specification(run=True)
    def _size_dfbr_asu():
        """Size ASU air for combustor O2 demand (paper path); idle when air-fired."""
        asu_air.empty()
        asu_air.phase = 'g'
        asu_air.T = 25 + 273.15
        asu_air.P = 101325
        if combustor_oxidant != 'o2':
            # Air-fired combustor: do not produce unused ASU O2. Cleaning N2
            # co-product stays empty (see create_hydrogen_system docstring).
            return
        solids = M203.outs[0]
        n_char = float(solids.imol['Char'])
        n_ch4 = float(combustor_ng.imol['CH4'])
        n_o2 = (n_char + 2.0 * n_ch4) * (1.0 + R203.excess_air)
        n_o2_feed = max(0.0, n_o2) / max(U201.oxygen_recovery, 1e-12)
        asu_air.imol['O2'] = n_o2_feed
        asu_air.imol['N2'] = n_o2_feed * _AIR_N2_PER_O2


    def _size_olivine_bed_inventory():
        """Initialize the recycle at the carrier heat-balance setpoint."""
        circ_kg = _olivine_circulation_kg_hr()
        # The only olivine return path is S202 solids through the R203 purge.
        # For a hot recycle C, retention * (C + makeup) must equal C.
        retention = S202.solids_recovery * (1.0 - R203.bed_purge_fraction)
        if not 0.0 < retention <= 1.0:
            raise ValueError(f'Invalid olivine recycle retention: {retention:.6g}')
        hot_recycled_olivine.empty()
        hot_recycled_olivine.phase = 's'
        hot_recycled_olivine.T = _T_COMBUSTOR
        hot_recycled_olivine.P = _P_GASIFIER
        hot_recycled_olivine.imass['Olivine'] = circ_kg
        # Approximately 0.11% at the baseline; exact compensation avoids
        # resetting the mixer inlet to a different flow on each pass.
        fresh_olivine.imass['Olivine'] = circ_kg * (1.0 / retention - 1.0)
        U104.run()
        ash_kg = float(U104.outs[0].imass['Ash'])
        k_mol = ash_kg * _ASH_K_WT_FRAC / 39.098
        makeup_mgo.imass['MgO'] = _MGO_PER_K_MOL * k_mol * 40.304


    def _execute_area200_through(end_unit):
        """Run Area 200 material states without repeating equipment design."""
        ordered = (
            R201, S201, M201, P201, M202, R202, S202, S203, M203, U201, R203,
            S204, H204, H205, F204, M204,
        )
        for unit in ordered:
            if unit is U201:
                _size_dfbr_asu()
            unit._run()
            if unit is end_unit:
                break


    def _olivine_heat_to_gasifier_kj_hr(T_gas):
        """Gross sensible heat carried from combustor to gasifier [kJ/hr]."""
        return max(
            0.0,
            _olivine_circulation_kg_hr() * _OLIVINE_CP * (_T_COMBUSTOR - T_gas),
        )


    def _run_area200_state(excess_air, T_gas):
        R203.excess_air = excess_air
        R202.T = T_gas
        _size_olivine_bed_inventory()
        _execute_area200_through(R203)


    def _gasification_energy_flow(stream):
        """LHV plus sensible enthalpy, with water vapor as the LHV reference."""
        reference = stream.copy()
        reference.T = 298.15
        # Stream.LHV uses liquid-water LHV even for vapor. Since the sensible
        # term holds phase fixed, remove that latent penalty for vapor only.
        # Keep it for the liquid moisture remaining in the dried biomass.
        phases = stream.phases
        if 'g' in phases:
            vapor_water = stream.imol['g', 'Water'] if len(phases) > 1 else stream.imol['Water']
        else:
            vapor_water = 0.0
        return float(stream.LHV - vapor_water * stream.chemicals.Water.LHV + stream.H - reference.H)


    def _gasification_heat_demand():
        raw = R202.outs[0]
        # The bed material is accounted for in the carrier heat calculation,
        # not in the chemical/sensible energy of the gas products.
        syngas = raw['g'] if len(raw.phases) > 1 else raw
        dried_biomass = U104.outs[0]
        steam = H101.outs[0]
        char = S201.outs[0]
        products_energy = (
            _gasification_energy_flow(syngas) + _gasification_energy_flow(char)
        )
        feed_energy = (
            _gasification_energy_flow(dried_biomass) + _gasification_energy_flow(steam)
        )
        return max(0.0, float(products_energy - feed_energy))


    def _area200_heat_balance_at_split(split):
        """Return physical combustor and gasifier heat terms at a char split."""
        nonlocal _olivine_lb_per_dry_lb
        S201.split = float(split)
        _empty_combustor_makeup_ng()
        eta = min(1.0, max(float(S201.heat_transfer_efficiency), 1e-9))
        T_gas = float(R202.T)
        dry_feed = max(_dried_feed_kg_hr(), 1e-12)
        carrier_capacity = dry_feed * _OLIVINE_CP * max(_T_COMBUSTOR - T_gas, 1e-9)

        # Chemistry and demand depend weakly on the mixed-feed state. Iterate the
        # carrier circulation until useful olivine heat equals gasification demand.
        for _ in range(3):
            _run_area200_state(float(_COMBUSTOR_EXCESS_AIR), T_gas)
            demand = _gasification_heat_demand()
            _olivine_lb_per_dry_lb = demand / (eta * carrier_capacity)
        _run_area200_state(float(_COMBUSTOR_EXCESS_AIR), T_gas)
        demand = _gasification_heat_demand()
        _olivine_lb_per_dry_lb = demand / (eta * carrier_capacity)
        _run_area200_state(float(_COMBUSTOR_EXCESS_AIR), T_gas)

        gross_carrier_heat = _olivine_heat_to_gasifier_kj_hr(T_gas)
        useful_carrier_heat = eta * gross_carrier_heat
        n_char = float(M203.outs[0].imol['Char'])
        combustion_heat = R203._char_combustion_heat_release(n_char, chemicals)
        flue_sensible = float(R203.outs[0].H - R203.ins[1].H)
        combustor_residual = R203._combustor_block_duty_kj_hr()
        R202.gasification_heat_demand = demand
        return {
            'combustor_residual': combustor_residual,
            'gasifier_residual': useful_carrier_heat - demand,
            'demand': demand,
            'gross_carrier_heat': gross_carrier_heat,
            'useful_carrier_heat': useful_carrier_heat,
            'transfer_loss': gross_carrier_heat - useful_carrier_heat,
            'combustion_heat': combustion_heat,
            'flue_sensible': flue_sensible,
            'olivine_ratio': float(_olivine_lb_per_dry_lb),
        }


    def _empty_combustor_makeup_ng():
        """Force combustor makeup NG empty (paper: char-only oxyfuel combustor)."""
        combustor_ng.empty()
        combustor_ng.phase = 'g'
        combustor_ng.T = 25 + 273.15
        combustor_ng.P = 101325


    @M202.add_specification(run=True)
    def _close_bcl_area200_energy_balance():
        """
        Area 200 energy bookkeeping (paper DFBR oxyfuel char combustor):

          - Gasifier temperature remains an explicit model input.
          - The 1050°C combustor reheats the circulating olivine bed.
          - ASU oxygen uses a fixed 12% excess; no makeup natural gas is used.
        """
        nonlocal _olivine_lb_per_dry_lb
        # Size hot olivine from gasifier demand, then solve the fraction of
        # decomposition char that makes the combustor duty zero. The remainder of
        # the char is gasified to syngas.
        _olivine_lb_per_dry_lb = float(_OLIVINE_LB_PER_DRY_LB_DFBR)
        low, high = 0.0, 1.0
        terms_low = _area200_heat_balance_at_split(low)
        terms_high = _area200_heat_balance_at_split(high)
        r_low = terms_low['combustor_residual']
        r_high = terms_high['combustor_residual']
        if r_low <= 0.0:
            split = low
        elif r_high >= 0.0:
            split = high
        else:
            for _ in range(28):
                split = 0.5 * (low + high)
                terms = _area200_heat_balance_at_split(split)
                if terms['combustor_residual'] > 0.0:
                    low = split
                else:
                    high = split
            split = 0.5 * (low + high)
        terms = _area200_heat_balance_at_split(split)
        S201.design_results['Gasification heat demand'] = terms['demand'] / 1e6
        S201.design_results['Gross olivine heat'] = terms['gross_carrier_heat'] / 1e6
        S201.design_results['Useful olivine heat'] = terms['useful_carrier_heat'] / 1e6
        S201.design_results['Heat-transfer loss'] = terms['transfer_loss'] / 1e6
        S201.design_results['Char combustion heat'] = terms['combustion_heat'] / 1e6
        S201.design_results['Flue sensible heat'] = terms['flue_sensible'] / 1e6
        S201.design_results['Gasifier heat-balance error'] = terms['gasifier_residual'] / 1e6
        S201.design_results['Combustor heat-balance error'] = terms['combustor_residual'] / 1e6
        S201.design_results['Olivine circulation'] = terms['olivine_ratio']



    # =============================================================================
    # Area 3: Tar reformer + syngas cleanup
    # Gasifier → cyclone → tar reformer → cool → scrub → compress
    # =============================================================================
    _TAR_REFORMER_T = (1650.0 - 32.0) * 5.0 / 9.0 + 273.15
    _TAR_CONV = dict(biorefinery.TarReformer.DFBR_CONVERSIONS)

    # Wu et al. supplementary material gives 21.0 kg/h Al2O3 and 1.45 kg/h
    # NiO, which defines the supported-catalyst composition. Catalyst inventory
    # and replacement are calculated by R301 from its actual wet gas inlet.
    _TAR_NIO_MASS_FRACTION = 1.45 / (21.0 + 1.45)
    # Apparent packed/fluidized bulk density inferred by reconciling Wu's total
    # 22.45 kg/h makeup with the Spath-Ringer 2,000 h^-1 GHSV and 1%/day method at
    # Wu's baseline gas flow. This preserves Wu's baseline without tying future
    # catalyst demand to dry biomass throughput.
    _TAR_CATALYST_BULK_DENSITY = 508.0  # kg/m3

    tar_Al2O3_makeup = tmo.Stream(
        'tar_Al2O3_makeup', Al2O3=1.0, units='kg/hr', phase='s',
        price=biorefinery.price['tar_Al2O3_catalyst'],
    )
    tar_NiO_makeup = tmo.Stream(
        'tar_NiO_makeup', NiO=1.0, units='kg/hr', phase='s',
        price=biorefinery.price['tar_NiO_catalyst'],
    )
    spent_tar_catalyst = tmo.Stream(
        'spent_tar_catalyst', phase='s',
        price=biorefinery.price['solids_disposal'],
    )

    water_tar = tmo.Stream('water_tar', Water=1, phase='l', T=25+273.15, P=101325)
    H301 = bst.HXutility('H301', ins=water_tar, outs='', T=100+273.15, rigorous=True)

    M301 = bst.Mixer('M301', ins=(S203-0, H301-0), outs='tar_reformer_feed', rigorous=True)

    R301 = biorefinery.TarReformer(
        'R301',
        ins=(M301-0, tar_Al2O3_makeup, tar_NiO_makeup),
        outs=('reformed_syngas', spent_tar_catalyst),
        T=_TAR_REFORMER_T, P=_P_GASIFIER,
        conversions=dict(_TAR_CONV),
        GHSV=2000.0,
        catalyst_bulk_density=_TAR_CATALYST_BULK_DENSITY,
        catalyst_replacement_per_day=0.01,
        NiO_mass_fraction=_TAR_NIO_MASS_FRACTION)

    @H301.add_specification(run=True, args=[1.2])
    def adjust_tar_reformer_steam(steam_excess):
        """Stoichiometric steam for tar/CH4 reforming + excess fraction."""
        S203.run()
        s = S203.outs[0]
        c = R301.conversions
        n_H2O = (
            6.0 * s.imol['C6H6'] * c.get('C6H6', 0.0)
            + 10.0 * s.imol['C10H8'] * c.get('C10H8', 0.0)
            + 2.0 * s.imol['C2H4'] * c.get('C2H4', 0.0)
            + 3.0 * s.imol['C2H6'] * c.get('C2H6', 0.0)
            + 2.0 * s.imol['C2H2'] * c.get('C2H2', 0.0)
            + 1.0 * s.imol['CH4'] * c.get('CH4', 0.0)
        ) * steam_excess
        water_tar.imol['Water'] = max(0.0, n_H2O)


    # scrub → compress → sulfur removal
    _SCRUB_F = (140.0 - 32.0) * 5.0 / 9.0 + 273.15
    _HOT_COOL_F = (300.0 - 32.0) * 5.0 / 9.0 + 273.15
    _REFORMER_PSIA = 27.58e5 / Pa_per_psi
    _PSA_PSIA = 20.70e5 / Pa_per_psi
    _PURGE_PSIA = 8.00e5 / Pa_per_psi
    _H2_PSIA = 30.40e5 / Pa_per_psi
    _PSA_T = (110.0 - 32.0) * 5.0 / 9.0 + 273.15
    _HTS_T = 450.0 + 273.15
    _LTS_T = 250.0 + 273.15
    _P0 = 101325
    _REFORMER_PA = _REFORMER_PSIA * Pa_per_psi
    _PSA_PA = _PSA_PSIA * Pa_per_psi
    _PURGE_PA = _PURGE_PSIA * Pa_per_psi
    _H2_PA = _H2_PSIA * Pa_per_psi
    _N_SYNGAS_COMP_STAGES = 5  # K-301A/B/C/D/E, 37408 §7.3
    _SYNGAS_COMP_ETA = 0.78  # polytropic efficiency per section
    _SYNGAS_STAGE_P = tuple(
        _P0 * (_REFORMER_PA / _P0) ** (i / _N_SYNGAS_COMP_STAGES)
        for i in range(1, _N_SYNGAS_COMP_STAGES + 1)
    )

    ccs_CO2 = tmo.Stream('ccs_CO2', CO2=0, phase='g')

    H302 = bst.HXutility('H302', ins=R301-0, outs='syngas_hot_cooled', T=_HOT_COOL_F)

    # Decouple hot quench from scrub so H302 outlet stays at _HOT_COOL_F
    S301 = bst.Splitter('S301', ins=H302-0, outs=('syngas_to_scrub_feed', 'syngas_hot_unused'), split=1.0)

    H303 = bst.HXutility('H303', ins=S301-0, outs='syngas_to_scrub', T=_SCRUB_F)

    # Lump the gasifier/cyclone/reformer/scrubber pressure losses into an explicit
    # isenthalpic element instead of allowing F301 to create an implicit pressure
    # discontinuity. The NREL compressor suction basis remains 1 atm.
    V301 = bst.IsenthalpicValve(
        'V301', ins=H303-0, outs='syngas_to_atmospheric_scrub', P=_P0, vle=True,
    )

    F301 = bst.Flash('F301', ins=V301-0, outs=('scrubbed_syngas', 'scrub_wastewater'),
                     T=_SCRUB_F, P=101325,)


    K301 = _ResetCompatibleMultistageCompressor('K301',
                                    ins=F301-0,
                                    outs=('compressed_syngas', 'interstage_condensate'),
                                    pr=(_REFORMER_PA / _P0) ** (1 / 5),
                                    n_stages=5,
                                    eta=0.78,
                                    vle=True,
                                    compressor_type='Centrifugal')

    # Wu's raw syngas enters gas cleaning near 1 bar and leaves the Rectisol section
    # at 27.58 bar. Keep K301 explicit to calculate the five-stage compression power,
    # condensate, and intercooling duties, but include its capital in the erected
    # Rectisol/AGR-system correlation on S302 instead of booking it a second time.
    _K301_design = K301._design
    _K301_load_costs = K301._load_costs


    def _K301_design_idempotent():
        # MultistageCompressor._design sums into the existing mapping; clear it so
        # repeated baseline/uncertainty evaluations cannot accumulate stage power.
        K301.design_results.clear()
        for compressor in K301.compressors:
            # Assigning driver alone does not disable BioSTEAM's automatic driver
            # selection, which otherwise reverts a centrifugal stage to steam.
            compressor.default_driver = False
            compressor.driver = 'Electric motor'
        _K301_design()
        # BioSTEAM rolls up stage motor power and intercooling in _load_costs.
        # Do not pre-add stage power here or it would be counted twice.


    K301._design = _K301_design_idempotent


    def _K301_load_costs_in_rectisol_scope():
        # First load auxiliary utilities normally; then remove only the capital
        # dictionaries rolled up from the compressor stages and intercoolers.
        _K301_load_costs()
        K301.baseline_purchase_costs.clear()
        K301.purchase_costs.clear()
        K301.installed_costs.clear()


    K301._load_costs = _K301_load_costs_in_rectisol_scope


    F302 = bst.Flash('F302',
                     ins=K301-0,
                     outs=('compressed_syngas_dry', 'compressor_condensate'),
                     T=_SCRUB_F, P=_REFORMER_PA,)

    _empty_nitrogen_to_cleaning = tmo.Stream(
        'empty_nitrogen_to_cleaning', phase='g')
    makeup_rectisol_methanol = tmo.Stream(
        'makeup_rectisol_methanol', CH3OH=1, phase='l', T=25+273.15, P=101325,
        price=biorefinery.price['makeup_methanol'],)

    S302 = biorefinery.RectisolAcidGasRemoval('S302',
                                              ins=(F302-0, _empty_nitrogen_to_cleaning, makeup_rectisol_methanol),
                                              outs=(
                                                  'rectisol_clean_syngas',
                                                  'rectisol_CO2_rich_gas',
                                                  'rectisol_sulfur_rich_gas',
                                                  'rectisol_methanol_loss',),
                                              CO2_rich_purity=0.89,
                                              sulfur_target_ppmv=30.0,
                                              absorber_T=-40.0 + 273.15,
                                              treated_gas_T=-37.12 + 273.15,
                                              CO2_rich_T=-57.56 + 273.15,
                                              CO2_rich_P=5.52e5,
                                              # Table S10 reports both the cleaned
                                              # syngas and WGS feed at 27.58 bar.
                                              pressure_drop_fraction=0.0,)

    # Rectisol purification is active in every scenario. CCS controls only whether
    # its separated CO2-rich outlet is polished in A401 and sent to C401 or emitted.


    _DFBR_SYNGAS_TO_CHP_FRACTION_DEFAULT = 0.0
    _DFBR_SCENARIO3_SYNGAS_TO_CHP_FRACTION = 0.208
    _DFBR_BOILER_EFFICIENCY = 0.90
    S304 = bst.Splitter('S304', ins=S302-0,
                        outs=('syngas_to_hydrogen', 'clean_syngas_to_chp'),
                        split=1.0)


    _WGS_STAGE_PRESSURE_DROP_FRACTION = 1.0 - (24.13 / 27.58) ** 0.5


    # =============================================================================
    # Area 4: HTS / LTS water-gas shift
    # Pump liquid makeup water and generate injection steam with boiler heat.
    # =============================================================================
    wgs_water = tmo.Stream('wgs_water', phase='l', T=298.15, P=_P0)
    P401 = bst.Pump('P401', ins=wgs_water, outs='wgs_water_pressurized',
                    P=1.02 * _REFORMER_PA)
    # Saturated injection steam can be generated by the existing high-pressure
    # steam utility. H401 then heats the mixed syngas to the shift temperature.
    H400 = bst.HXutility('H400', ins=P401-0, outs='wgs_steam', V=1.0,
                         rigorous=True, heat_only=True)
    wgs_steam = H400.outs[0]

    M401 = bst.Mixer(
        'M401', ins=(S304-0, wgs_steam), outs='wgs_feed_mixed', rigorous=True,
    )

    H401 = bst.HXutility('H401', ins=M401-0, outs='hts_feed', T=_HTS_T)

    R401 = biorefinery.HT_WaterGasShiftReactor(
        'R401', ins=(H401-0, HTS_catalyst), outs=('hts_out', 'HTS_catalyst_spent'),
        T=_HTS_T, P=_REFORMER_PA,
        pressure_drop_fraction=_WGS_STAGE_PRESSURE_DROP_FRACTION)

    H402 = bst.HXutility('H402', ins=R401-0, outs='lts_feed', T=_LTS_T)

    R402 = biorefinery.LT_WaterGasShiftReactor(
        'R402', ins=(H402-0, LTS_catalyst), outs=('shifted_syngas', 'LTS_catalyst_spent'),
        T=_LTS_T, P=_REFORMER_PA,
        pressure_drop_fraction=_WGS_STAGE_PRESSURE_DROP_FRACTION)


    @M401.add_specification(run=True, args=[_SHIFT_STEAM_CO_RATIO])
    def _size_shift_steam(steam_to_co):
        """Add Wu et al.'s fresh WGS steam per mole of carbon present as CO."""
        gas = S304.outs[0]
        wgs_water.imol['Water'] = max(0.0, float(steam_to_co) * float(gas.imol['CO']))
        # Maintain a small injection-pressure margin without forcing the mixed
        # process stream back to the nominal compressor discharge pressure.
        P401.P = 1.02 * gas.P
        # The water branch has no material link to S304. Refresh it after sizing
        # on the live syngas, before the mixer runs. Design/utility loading remains
        # part of the normal system summary, not this material specification.
        P401.run()
        H400.run()



    # =============================================================================
    # Area 400 CCS: CO2 capture after WGS and before PSA
    # The WGS absorber remains separate from low-pressure gasification/CHP flue
    # capture so depleted flue never enters PSA.
    # =============================================================================
    _CCS_ABSORBER_T = 40.0 + 273.15
    _CO2_RECOVERY_DEFAULT = 0.95

    _empty_flue_to_chp = tmo.Stream('empty_flue_to_chp', phase='g')
    _empty_rectisol_gas_to_A401 = tmo.Stream(
        'empty_rectisol_gas_to_A401', phase='g'
    )

    makeup_MEA = tmo.Stream(
        'makeup_MEA', MEA=1, phase='l', T=25+273.15, P=101325,
        price=biorefinery.price['makeup_MEA'])
    makeup_water = tmo.Stream(
        'makeup_water', Water=1, phase='l', T=25+273.15, P=101325,
        price=biorefinery.price['makeup_process_water'])

    H403 = bst.HXutility(
        'H403', ins=R402-0, outs='shifted_syngas_cooled', T=_CCS_ABSORBER_T)

    F401 = bst.Flash(
        'F401', ins=H403-0, outs=('ccs_absorber_feed', 'ccs_knockout'),
        T=_CCS_ABSORBER_T, P=_REFORMER_PA)


    @F401.add_specification(run=True)
    def _preserve_shift_train_pressure():
        """Knock out water at the live inlet pressure; never create pressure."""
        F401.P = F401.ins[0].P

    A401 = biorefinery.AmineCO2Capture(
        'A401',
        ins=(
            F401-0, makeup_MEA, makeup_water, _empty_rectisol_gas_to_A401,
        ),
        outs=(
            'ccs_depleted_gas', 'co2_hub', 'amine_solvent_waste',
            'rectisol_capture_offgas',
        ),
        CO2_recovery=_CO2_RECOVERY_DEFAULT,
        # Interprets the internally inconsistent 2.07-bar Table-S10 PSA feed as
        # 20.7 bar; 2.07 bar cannot yield 8-bar tail gas in a passive PSA.
        absorber_pressure_drop_fraction=1.0 - 20.70 / 24.13)


    # =============================================================================
    # Area 500: letdown → cool / KO / PSA / H2 compression
    # =============================================================================
    V501 = bst.IsenthalpicValve(
        'V501', ins=A401-0, outs='psa_feed_letdown', P=_PSA_PA, vle=True)


    @V501.add_specification(run=False)
    def _run_psa_pressure_letdown():
        """Let down only when upstream pressure exceeds the PSA pressure."""
        feed = V501.ins[0]
        if feed.P > _PSA_PA * (1.0 + 1e-9):
            V501._run()
        else:
            V501.outs[0].copy_like(feed)

    H501 = bst.HXutility('H501', ins=V501-0, outs='psa_feed_cooled', T=_PSA_T)

    F501 = bst.Flash('F501', ins=H501-0, outs=('psa_vapor', 'ko_water'), T=_PSA_T, P=_PSA_PA)

    # Paper Table S5 reports 99.99% H2; modern PSA at that purity typically
    # recovers ~0.96–0.99. DFBR scenarios use the high end once char is combustor fuel.
    # Conservative baseline; retain as an explicit process-design parameter rather
    # than forcing the product yield to match a study with a different feedstock.
    _DFBR_PSA_RECOVERY = 0.90
    _DFBR_PSA_PURITY_DRY = 0.9999
    _HTS_CATALYST_H2_RATIO = 0.06   # kg Fe2O3 per 1000 kg H2 product
    _LTS_CATALYST_H2_RATIO = 0.02   # kg CuO per 1000 kg H2 product

    R501 = biorefinery.PSASeparator(
        'R501', ins=F501-0, outs=('hydrogen', 'psa_off_gas'),
        P_high=_PSA_PA,
        P_low=_PURGE_PA,
        T=_PSA_T,
        H2_recovery=_DFBR_PSA_RECOVERY,
        H2_purity_dry=_DFBR_PSA_PURITY_DRY,
        n_beds=4,)

    C501 = bst.IsentropicCompressor(
        'C501', ins=R501-0, outs='hydrogen_product', P=_H2_PA,
        eta=0.82, vle=True, driver='Electric motor')

    @C501.add_specification(
        run=True,
        args=[_HTS_CATALYST_H2_RATIO, _LTS_CATALYST_H2_RATIO],
    )
    def size_shift_catalyst(hts_catalyst_h2_ratio, lts_catalyst_h2_ratio):
        """Update annualized catalyst replacement from the current H2 product."""
        if C501.ins[0].isempty():
            C501.outs[0].empty()
            C501.outs[0].phase = 'g'
            C501.outs[0].T = C501.ins[0].T
            C501.outs[0].P = _H2_PA
            C501.design_results['Ideal power'] = 0.0
            C501.design_results['Ideal duty'] = 0.0
            C501.Q = 0.0
            C501.power_utility.consumption = 0.0
        else:
            C501._run()
        h2_product_mass = float(C501.outs[0].imass['H2'])
        HTS_catalyst.imass['Fe2O3'] = h2_product_mass * hts_catalyst_h2_ratio / 1000
        LTS_catalyst.imass['CuO'] = h2_product_mass * lts_catalyst_h2_ratio / 1000
        # This downstream specification changes upstream catalyst makeup after the
        # shift reactors have already run. Keep the corresponding spent streams in
        # sync explicitly; catalyst is a replacement consumable and is not consumed
        # by the equilibrium reaction model.
        R401.outs[1].copy_like(HTS_catalyst)
        R402.outs[1].copy_like(LTS_catalyst)


    # =============================================================================
    # Facilities — off-site wastewater OPEX; PSA off-gas to combustor
    # =============================================================================
    M601 = bst.Mixer(
        'M601', ins=(
            F204-1, F301-1, K301-1, F302-1, S302-3, F501-1, F401-1, A401-2,
        ),
        outs='wastewater_offsite',
    )

    natural_gas = tmo.Stream('natural_gas', CH4=1, units='kg/hr', price=biorefinery.price['natural_gas'])
    lime_boiler = tmo.Stream('lime_boiler', Lime=1, units='kg/hr', price=biorefinery.price['FGD_lime'])
    boiler_chems = tmo.Stream('boiler_chems', Ash=1, units='kg/hr', price=biorefinery.price['boiler_chemicals']) # modeled as ash
    boiler_makeup_water = tmo.Stream('boiler_makeup_water', Water=1, units='kg/hr', price=biorefinery.price['makeup_process_water'])
    _BT_REPORT_LIKE_COSTING_DEFAULT = True

    # PSA off-gas → CHP; cleaned-syngas→CHP branch is for Scenario 3 (legacy) only.
    # Without CCS, combustor flue is emitted and CHP burns PSA off-gas (Scenario 1).
    M901 = bst.Mixer(
        'M901',
        ins=(R501-1, _empty_flue_to_chp, ''),
        outs='total_gas_to_be_burned',
    )

    # Scenario 3 diverts high-pressure clean syngas to CHP. Let it down explicitly
    # to the PSA-tail-gas fuel-header pressure before mixing; Scenario 1/2 carry an
    # empty stream through the same valve.
    V901 = bst.IsenthalpicValve(
        'V901', ins=S304-1, outs='clean_syngas_to_chp_letdown',
        P=_PURGE_PA, vle=True,
    )

    _V901_run = V901._run


    def _run_V901_with_empty_bypass():
        feed = V901.ins[0]
        if feed.isempty():
            out = V901.outs[0]
            out.empty()
            out.phase = 'g'
            out.T = feed.T
            out.P = _PURGE_PA
        else:
            _V901_run()


    V901._run = _run_V901_with_empty_bypass
    M901.ins[2] = V901.outs[0]

    bt_solid_feed = tmo.Stream('bt_solid_feed', Water=0, units='kg/hr')

    BT = _HydrogenBoilerTurbogenerator(
        'BT',
        ins=(bt_solid_feed, M901-0, boiler_makeup_water, natural_gas, lime_boiler, boiler_chems),
        outs=('gas_emission', 'boiler_blowdown_water', 'ash'),
        # feedstock_stream=feedstock,
        # report_like_costing=_BT_REPORT_LIKE_COSTING_DEFAULT,
        # False → net-meter: import grid power if CHP is short (Scenario 1 / WECC).
        satisfy_system_electricity_demand=True,
        ash_disposal_price=0)
    # Account for ash disposal at the unit's own price, not a shared utility price.
    BT._outlet_utility_indices.pop('Ash disposal', None)

    BT.register_alias('CHP')

    # Cool/dewater BT exhaust before mixing it with the already conditioned
    # char-combustor flue. No raw flue gas is mixed into the PSA feed.
    flue_preparation = ()
    flue_feed = BT.outs[0]
    if ccs_enabled:
        H901 = _BoilerFlueCooler(
            'H901', ins=BT-0, outs='cooled_boiler_flue',
            T=_CCS_ABSORBER_T, rigorous=True,
        )
        F901 = _BoilerFlueKnockout(
            'F901', ins=H901-0,
            outs=('conditioned_boiler_flue', 'boiler_flue_condensate'),
            T=_CCS_ABSORBER_T, P=101325,
        )
        M601.ins.append(F901.outs[1])
        M903 = _CombustionFlueMixer(
            'M903', ins=(F901-0, F204-0), outs='combined_flue_to_capture',
        )
        flue_preparation = H901, F901, M903
        flue_feed = M903.outs[0]
    combustion_flue_emitted = tmo.Stream('combustion_flue_emitted', phase='g')
    combustion_flue_CO2 = tmo.Stream('combustion_flue_CO2', phase='g')
    S901 = biorefinery.CHPFlueCaptureFacility(
        'S901', ins=flue_feed, outs=(combustion_flue_emitted, combustion_flue_CO2),
        capture_unit=A401, source_flues=M903.ins if ccs_enabled else (),
    )
    A401.flue_capture = S901
    M902 = biorefinery.CapturedCO2HubFacility(
        'M902', ins=(A401-1, combustion_flue_CO2), outs='co2_compression_feed',
    )
    C401 = _ProcessCO2Compression('C401', ins=M902-0, outs=ccs_CO2)


    _BT_design = BT._design

    def _BT_design_with_chp_capture():
        if not ccs_enabled:
            _BT_design()
            S901.simulate()
            A401.design_results['CHP coupling iterations'] = 0
            A401.design_results['CHP coupling error'] = 0.0
            return

        # Tear the utility feedback, not the material connection. BT reads
        # the previous capture loads; each pass recalculates both absorbers'
        # shared duty, export compression, and cooling tower electricity.
        previous = None
        tolerance = 1e-7
        maxiter = 40
        for iteration in range(1, maxiter + 1):
            _BT_design()
            for unit in flue_preparation:
                unit.simulate()
            S901.simulate()
            # The CHP branch changes only A401's shared design, not its
            # process-side material split (and therefore not the PSA feed).
            A401.simulate(run=False)
            M902.simulate()
            C401.simulate()
            CT.simulate()
            state = (
                BT.outs[0].F_mol, BT.outs[0].imol['CO2'],
                natural_gas.F_mass, combustion_flue_CO2.imass['CO2'],
                sum(h.duty for h in A401.heat_utilities),
                sum(h.flow for h in A401.heat_utilities),
                A401.power_utility.consumption, C401.power_utility.consumption,
                CT.power_utility.consumption,
            )
            if not all(isfinite(i) for i in state):
                raise RuntimeError('BT–CCS iteration produced a nonfinite flow or utility demand.')
            if previous is not None:
                error = max(
                    abs(a - b) / max(abs(a), abs(b), 1.0)
                    for a, b in zip(state, previous)
                )
                if error < tolerance:
                    break
            previous = state
        else:
            raise RuntimeError(
                f'BT–CCS loop failed to converge in {maxiter} iterations '
                f'(maximum relative change {error:.3g}; target {tolerance:.1g}).'
            )
        # Refresh references to the current capture steam utilities; A401's
        # setup replaces the utility objects used by BT on the previous pass.
        BT._load_utility_agents()
        M601.run()
        A401.design_results['CHP coupling iterations'] = iteration
        A401.design_results['CHP coupling error'] = 100.0 * error


    BT._design = _BT_design_with_chp_capture

    CWP = bst.ChilledWaterPackage('CWP')

    CT = bst.CoolingTower('CT')
    CT.ins[-1].price = biorefinery.price['cooling_tower_chemicals']

    system_makeup_water_streams = (BT.ins[2], CT.ins[0])
    system_process_water_streams = (water_gasification, water_tar, wgs_water)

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

    # Plant-wide heat integration. A 10 K minimum approach is a conventional
    # preliminary-design value. ``avoid_recycle`` prevents the synthesized network
    # from introducing new process recycles; the original unit streams and target
    # temperatures remain unchanged. U104 exposes its drying load through an
    # auxiliary exchanger, so recovered heat offsets dryer steam without changing
    # the dryer material balance.
    HXN = bst.HeatExchangerNetwork(
        'HXN',
        T_min_app=10.0,
        # Limit synthesis to the high-value sensible-heat exchangers and the
        # dryer's auxiliary exchanger. Flash condensers/reboilers remain on
        # utilities; including their multiphase auxiliary streams makes this
        # BioSTEAM HXN implementation numerically fragile. H303 and the K301
        # intercoolers are also excluded: their low-grade heat is not required to
        # meet the selected cold duties and creates an unphysical negative hot-
        # utility target in this HXN implementation.
        units=(
            U104, H101, H204, H301, H302,
            H401, H402, H403, H501,
        ),
        avoid_recycle=True,
        cache_network=False,
        acceptable_energy_balance_error=0.05,
    )


    def _route_combustor_flue_to_emissions():
        """Leave conditioned, uncaptured DFBR combustor flue as an emission."""
        flue = F204.outs[0]
        flue.disconnect_sink()
        M901.ins[1] = _empty_flue_to_chp
        _empty_flue_to_chp.empty()


    def _clear_inactive_ccs_streams():
        """Remove stale flows from the CCS train when Scenario 1 bypasses it."""
        for stream in (
            makeup_MEA, makeup_water,
            *A401.outs,
            ccs_CO2,
        ):
            stream.empty()


    def _route_dfbr_multisource_capture(enabled):
        """Wire cleaning, gasification-flue, and CHP-flue capture for DFBR.

        Rectisol always removes syngas CO2 through S302-1. With CCS, A401 operates
        separate absorber paths for pressurized shifted syngas, near-atmospheric
        combined combustion flue (S901), and Rectisol acid gas, with one shared solvent-
        regeneration and cost model.
        Without CCS, S302-1 and conditioned gasification flue remain emissions.
        The shared capture utilities are solved together with BT.
        """
        S302.outs[0].disconnect_sink()
        S302.outs[1].disconnect_sink()
        M901.ins[1] = _empty_flue_to_chp
        _empty_flue_to_chp.empty()
        S304.ins[0] = S302.outs[0]
        if enabled:
            A401.ins[3] = S302.outs[1]
        else:
            _route_combustor_flue_to_emissions()
            A401.ins[3] = _empty_rectisol_gas_to_A401
            _empty_rectisol_gas_to_A401.empty()
            combustion_flue_emitted.empty()
            combustion_flue_CO2.empty()

    _set_feedstock_basis(_DFBR_FEED_DRY_KG_HR, _DFBR_FEED_MOISTURE)
    _set_gasifier_sb_ratio(_DFBR_SB_RATIO)
    R202.syngas_model = 'gibbs'
    R202.T = _T_GASIFIER_DFBR
    R202.P = _P_GASIFIER
    # Wu-calibrated Rectisol physical-solvent separation is independent of the
    # downstream plant-wide MEA capture-recovery uncertainty.
    R501.H2_recovery = _DFBR_PSA_RECOVERY
    R501.H2_purity_dry = _DFBR_PSA_PURITY_DRY

    if combustor_oxidant == 'o2':
        R203.ins[1] = asu_oxygen
        R203.oxidant_n2_per_o2 = 0.0
        S302.ins[1] = asu_nitrogen
    else:
        R203.ins[1] = comb_air
        R203.oxidant_n2_per_o2 = _AIR_N2_PER_O2
        S302.ins[1] = _empty_nitrogen_to_cleaning
        asu_air.empty()

    syngas_to_chp = (
        _DFBR_SCENARIO3_SYNGAS_TO_CHP_FRACTION if scenario == 3
        else _DFBR_SYNGAS_TO_CHP_FRACTION_DEFAULT
    )
    S304.split = 1.0 - syngas_to_chp

    # Wu specifies 95% capture in the post-WGS MEA section. The uncertainty
    # model applies its shared capture-recovery parameter to A401 and CHP flue;
    # Rectisol remains an independent physical-solvent calculation.
    # One plant-wide capture specification: A401 controls shifted syngas,
    # gasifier flue, Rectisol acid gas, and (through S901) CHP/BT flue.
    A401.CO2_recovery = _CO2_RECOVERY_DEFAULT
    S901.enabled = ccs_enabled
    _route_dfbr_multisource_capture(ccs_enabled)
    if ccs_enabled:
        # Transport and storage are represented only by GCAM's
        # carbon-storage market.  Keep the delivered CO2 stream price-neutral
        # here so BioSTEAM does not embed a second T&S cost.
        ccs_CO2.price = 0.0
    else:
        # No capture: bypass A401 and send cooled, dewatered shifted
        # syngas directly to the PSA pressure-letdown train.
        F401.outs[0].disconnect_sink()
        V501.ins[0] = F401.outs[0]
        _clear_inactive_ccs_streams()
        ccs_CO2.price = 0.0

    process_units = [
        U101, U102, U103, U104, H101, R201, S201, M201, P201, M202, R202, S202,
        S203, M203, U201, R203, S204, H204, H205, F204, M204,
    ]
    process_units.extend([
        H301, M301, R301, H302, S301,
        H303, V301, F301, K301, F302, S302,]
    )

    process_units.extend([
        S304, P401, H400, M401, H401, R401, H402, R402, H403, F401,
    ])
    if ccs_enabled:
        process_units.extend([A401, *flue_preparation, M902, C401])
    process_units.extend([
        V501, H501, F501, R501, C501, M601, V901, M901,
        HXN, BT, S901, CWP, CT, PWC, ADP, CIP, FWT,
    ])
    system = bst.System.from_units('sys_hydrogen', units=process_units)
    system.set_tolerance(rmol=1e-6, mol=1e-4, maxiter=300)
    return system

def create_hydrogen_system(scenario=2, combustor_oxidant='o2'):
    """Return an independent flowsheet for the selected hydrogen scenario.

    Scenario 1 has no CCS; Scenario 2 adds CCS; Scenario 3 also diverts
    a fraction of clean syngas to the CHP. Unit and stream IDs are retained
    within each flowsheet. Use the returned system's registry for inspection.
    """
    if scenario not in (1, 2, 3):
        raise ValueError("scenario must be 1, 2, or 3")
    if combustor_oxidant not in ('o2', 'air'):
        raise ValueError("combustor_oxidant must be 'o2' or 'air'")
    _install_fired_utility_stream_guard()
    flowsheet = bst.Flowsheet(f'bioh2_s{scenario}_{combustor_oxidant}_{next(_flowsheet_ids)}')
    with flowsheet.temporary():
        return _build_hydrogen_system(scenario, combustor_oxidant)


# Convenience instance for interactive use. Factory calls never rebind it.
sys_hydrogen = create_hydrogen_system()


def __getattr__(name):
    """Support legacy unit/stream lookup on the default system only."""
    if not name.startswith('_'):
        flowsheet = sys_hydrogen.flowsheet
        for registry in (flowsheet.unit, flowsheet.stream):
            if name in registry:
                return registry[name]
        if name == 'ccs_enabled':
            return flowsheet.unit.S901.enabled
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
