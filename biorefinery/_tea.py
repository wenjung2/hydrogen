# -*- coding: utf-8 -*-
"""
TEA for the hydrogen biorefinery.

Sales revenue uses product stream prices (e.g. ``hydrogen_product``).
Tax credits (45Q / 45Z) are not modeled here; apply those in GCAM or
another downstream model.
"""

import numpy as np
import pandas as pd
import biosteam as bst
from thermosteam.exceptions import UndefinedChemicalAlias
from biosteam._tea import (
    NPV_with_sales,
    add_all_replacement_costs_to_cashflow_array,
    cashflow_columns,
    taxable_earnings_with_fowarded_losses,
    loan_principal_with_interest,
    solve_payment,
)
from biorefineries.tea.cellulosic_ethanol_tea import CellulosicEthanolTEA

__all__ = (
    'HydrogenTEA',
    'FOAKHydrogenTEA',
    'add_itemized_cost_sheet',
)


def _flowsheet_stream(tea, name):
    """Return a registered flowsheet stream by ID, or None."""
    registry = tea.system.flowsheet.stream
    return registry[name] if name in registry else None


class HydrogenTEA(CellulosicEthanolTEA):
    """
    Cellulosic-style TEA for the hydrogen biorefinery with an H2A-style
    specific-item cost breakdown (:meth:`itemized_cost_table`).

    ``land_cost`` is a fixed non-depreciable indirect cost [USD], replacing
    the cellulosic-ethanol ``other_indirect_costs`` fraction of DPI.
    """

    __slots__ = ('land_cost',)

    def __init__(self, *args, **kwargs):
        # CellulosicEthanolTEA predates bst.TEA inflation kwargs; apply after super().
        land_cost = kwargs.pop('land_cost', 0.0)
        kwargs.setdefault('other_indirect_costs', 0.0)
        inflation_rate = kwargs.pop('inflation_rate', None)
        start_year = kwargs.pop('start_year', None)
        accumulate_interest_during_construction = kwargs.pop(
            'accumulate_interest_during_construction', None
        )
        super().__init__(*args, **kwargs)
        self.land_cost = float(land_cost)
        if inflation_rate is not None:
            self.inflation_rate = float(inflation_rate)
        if start_year is not None:
            self.start_year = start_year
        if accumulate_interest_during_construction is not None:
            self.accumulate_interest_during_construction = (
                accumulate_interest_during_construction
            )

    def _nondepreciable_indirect_costs(self, DPI):
        return self.land_cost

    def _discount_factors(self):
        duration = self._get_duration_array()
        return (1.0 + self.discount_rate) ** duration

    def _escalated_operating_array(self, base_annual, startup_fraction):
        """Return inflated annual operating cash outflow [USD/yr] by venture year."""
        start = self._start
        years = self._years
        length = start + years
        arr = np.zeros(length, dtype=float)
        if not base_annual:
            return arr
        w0 = self._startup_time % 1
        w1 = 1.0 - w0
        end_start = start + int(self._startup_time)
        arr[end_start] = (
            w0 * startup_fraction * base_annual + w1 * base_annual
        )
        arr[start:end_start] = startup_fraction * base_annual
        arr[end_start + 1:] = base_annual
        arr *= self._get_inflation_factors()
        return arr

    def _npv_cashflow(self, taxable_cashflow, nontaxable_cashflow, depreciation):
        """Venture NPV [USD] from taxable / nontaxable arrays."""
        tax = np.zeros_like(taxable_cashflow, dtype=float)
        incentives = tax.copy()
        bst.TEA._fill_tax_and_incentives(
            self,
            incentives,
            taxable_earnings_with_fowarded_losses(taxable_cashflow),
            nontaxable_cashflow,
            tax,
            depreciation,
        )
        cashflow = nontaxable_cashflow + taxable_cashflow + incentives - tax
        return (cashflow / self._discount_factors()).sum()

    def _after_tax_present_value_operating_cost(self, base_annual, startup_fraction):
        """After-tax PV of an operating outflow (FOC / VOC) [USD]."""
        if not base_annual:
            return 0.0
        cost_arr = self._escalated_operating_array(base_annual, startup_fraction)
        taxcf, nontax, dep = self._taxable_nontaxable_depreciation_cashflows()
        npv_base = self._npv_cashflow(taxcf, nontax, dep)
        npv_without = self._npv_cashflow(taxcf - cost_arr, nontax, dep)
        return npv_base - npv_without

    def _after_tax_present_value_sales_credit(self, base_annual, startup_fraction):
        """After-tax PV benefit of positive coproduct revenue [USD]."""
        if not base_annual:
            return 0.0
        sales_arr = self._escalated_operating_array(base_annual, startup_fraction)
        taxcf, nontax, dep = self._taxable_nontaxable_depreciation_cashflows()
        npv_base = self._npv_cashflow(taxcf, nontax, dep)
        npv_without = self._npv_cashflow(taxcf - sales_arr, nontax, dep)
        return npv_base - npv_without

    def _after_tax_present_value_disposal_cost(self, base_annual, startup_fraction):
        """After-tax PV of negative product sales such as CO₂ T&S [USD]."""
        if not base_annual:
            return 0.0
        sales_arr = self._escalated_operating_array(base_annual, startup_fraction)
        taxcf, nontax, dep = self._taxable_nontaxable_depreciation_cashflows()
        npv_base = self._npv_cashflow(taxcf, nontax, dep)
        npv_without = self._npv_cashflow(taxcf + sales_arr, nontax, dep)
        return npv_without - npv_base

    def _marginal_sales_npv_per_dollar(self):
        """Change in venture NPV [USD] per USD/yr of additional base-year sales."""
        taxcf, nontax, dep = self._taxable_nontaxable_depreciation_cashflows()
        args = (
            taxcf,
            nontax,
            dep,
            self._sales_coefficients(),
            self._discount_factors(),
            self._fill_tax_and_incentives,
        )
        marginal = NPV_with_sales(1.0, *args) - NPV_with_sales(0.0, *args)
        if marginal <= 0.0:
            raise ValueError('marginal sales NPV factor must be positive')
        return marginal

    def _capital_cashflow_arrays(self):
        """Build capital-related cashflow arrays (same logic as :meth:`get_cashflow_table`)."""
        TDC0 = self.TDC
        FCI = self._FCI(TDC0)
        start = self._start
        years = self._years
        length = start + years
        inflation_factors = self._get_inflation_factors()
        TDC_nom = (
            TDC0 * self.construction_schedule * inflation_factors[:start]
        ).sum()
        C_FC = np.zeros(length, dtype=float)
        C_WC = np.zeros(length, dtype=float)
        L = np.zeros(length, dtype=float)
        LP = np.zeros(length, dtype=float)
        D = np.zeros(length, dtype=float)
        self._fill_depreciation_array(D, start, years, TDC_nom)
        WC = self.WC_over_FCI * FCI
        C_FC[:start] = FCI * self._construction_schedule
        system = self.system
        lang_factor = system.lang_factor
        if isinstance(system, bst.AgileSystem):
            unit_capital_costs = system.unit_capital_costs.values()
        else:
            unit_capital_costs = system.cost_units
        for unit in unit_capital_costs:
            add_all_replacement_costs_to_cashflow_array(
                unit, C_FC, years, start, lang_factor
            )
        C_FC *= inflation_factors
        C_WC[start - 1] = WC * inflation_factors[start - 1]
        C_WC[-1] = -WC
        if self.finance_interest:
            interest = self.finance_interest
            finance_years = self.finance_years
            end = start + finance_years
            L[:start] = self.finance_fraction * C_FC[:start]
            if self.accumulate_interest_during_construction:
                loan_principal = loan_principal_with_interest(L[:start], interest)
            else:
                loan_principal = L[:start].sum()
            LP[start:end] = solve_payment(loan_principal, interest, finance_years)
        return C_FC, C_WC, L, LP, D

    def _capital_after_tax_present_value(self):
        """After-tax present value of capital-related cash flows [USD], as a positive cost."""
        C_FC, C_WC, L, LP, D = self._capital_cashflow_arrays()
        taxable = -D - LP
        nontaxable = D - C_FC - C_WC + L
        if self.finance_interest and not self.accumulate_interest_during_construction:
            start = self._start
            nontaxable[:start] -= L[:start] * self.finance_interest
        tax = np.zeros_like(taxable, dtype=float)
        incentives = np.zeros_like(taxable, dtype=float)
        bst.TEA._fill_tax_and_incentives(
            self,
            incentives,
            taxable_earnings_with_fowarded_losses(taxable),
            nontaxable,
            tax,
            D,
        )
        capital_cashflow = taxable + nontaxable - tax
        return -(capital_cashflow / self._discount_factors()).sum()

    def _resolve_product_stream(self, product):
        if product is None:
            for name in ('hydrogen_product', 'hydrogen'):
                stream = _flowsheet_stream(self, name)
                if stream is not None:
                    return stream
            raise ValueError(
                "could not find a hydrogen product stream; pass `product` explicitly"
            )
        return product

    def _resolve_feedstock_stream(self, feedstock_ID):
        stream = _flowsheet_stream(self, feedstock_ID)
        if stream is None:
            raise ValueError(
                f"feedstock stream {feedstock_ID!r} not found on the flowsheet"
            )
        return stream

    def _h2_production_coefficients(self):
        """Yearly H₂ production ramp (startup); matches :meth:`~biosteam.TEA.solve_sales`."""
        start = self._start
        length = start + self._years
        coefficients = np.ones(length, dtype=float)
        coefficients[:start] = 0.0
        w0 = self._startup_time % 1
        end_start = start + int(self._startup_time)
        coefficients[end_start] = w0 * self.startup_salesfrac + (1.0 - w0)
        coefficients[start:end_start] = self.startup_salesfrac
        return coefficients

    def _sales_coefficients(self):
        """Revenue escalation weights used in :meth:`~biosteam.TEA.solve_sales`."""
        return self._h2_production_coefficients() * self._get_inflation_factors()

    def levelized_cost_denominator_kg(self, product=None):
        """
        Present-value contained-H2 kg basis for converting after-tax cost to
        ``USD/kg H2``.

        Uses the marginal after-tax NPV of H₂ sales from
        :meth:`~biosteam.TEA.solve_price` (includes tax on revenue, startup
        ramp, and inflation).
        """
        product = self._resolve_product_stream(product)
        price2cost = self.system._price2cost(product)
        if price2cost == 0.0:
            raise ValueError('cannot compute USD/kg for an empty product stream')
        purity = float(product.imass['H2']) / float(product.F_mass)
        if purity <= 0.0:
            raise ValueError('hydrogen mass fraction must be positive')
        return price2cost * purity * self._marginal_sales_npv_per_dollar()

    def _annual_operating_costs(self, product, feedstock_ID):
        system = self.system
        feedstock = self._resolve_feedstock_stream(feedstock_ID)
        feedstock_annual = system.get_market_value(feedstock)
        material_annual = system.material_cost

        # Natural gas is purchased through the boiler and, when required, the
        # Area-200 combustor. Restrict this category to those explicit fuel
        # streams so methane-bearing process streams are never misclassified.
        natural_gas_annual = 0.0
        for ID in ('natural_gas', 'combustor_ng'):
            stream = _flowsheet_stream(self, ID)
            if stream is not None and stream in system.feeds and stream.price:
                natural_gas_annual += system.get_market_value(stream)

        # Count priced, essentially pure-water feeds (e.g., MEA makeup water)
        # separately from the ProcessWaterCenter's named water utilities.
        water_feed_annual = 0.0
        for stream in system.feeds:
            if stream is feedstock or not stream.price or stream.F_mass <= 0.0:
                continue
            try:
                water_mass = float(stream.imass['Water'])
            except (KeyError, UndefinedChemicalAlias):
                continue
            nonwater_mass = max(0.0, float(stream.F_mass) - water_mass)
            if water_mass > 0.0 and nonwater_mass <= 1e-9 * stream.F_mass:
                water_feed_annual += system.get_market_value(stream)

        water_utility_hourly = 0.0
        water_utility_names = frozenset(('Process water', 'Reverse osmosis water'))
        for unit in system.cost_units:
            ins = unit.ins
            for name, index in unit._inlet_utility_indices.items():
                stream = ins[index]
                if name in water_utility_names and stream.price == 0.0:
                    water_utility_hourly += (
                        stream.F_mass * bst.stream_prices[name]
                    )
        water_utility_annual = water_utility_hourly * system.operating_hours
        water_annual = water_feed_annual + water_utility_annual

        # Material cost already includes all priced feeds and registered inlet
        # fees. The residual therefore contains every other purchased material
        # (catalysts, solvents, olivine, MgO, lime, chemicals, etc.).
        nonenergy_material_annual = (
            material_annual
            - feedstock_annual
            - natural_gas_annual
            - water_feed_annual
        )
        if abs(nonenergy_material_annual) < 1e-9 * max(material_annual, 1.0):
            nonenergy_material_annual = 0.0

        # Separate water and net electricity so GCAM can price their physical
        # coefficients without counting them again in the non-energy residual.
        electricity_annual = (
            system.power_utility.cost * system.operating_hours
        )
        utility_annual = (
            system.utility_cost - water_utility_annual - electricity_annual
        )
        foc_annual = self.FOC
        byproduct_credit_annual = 0.0
        disposal_cost_annual = 0.0
        for stream in system.products:
            if stream is product or not stream.price:
                continue
            market_value = system.get_market_value(stream)
            if market_value > 0.0:
                byproduct_credit_annual += market_value
            elif market_value < 0.0:
                disposal_cost_annual += -market_value
        return {
            'feedstock': feedstock_annual,
            'natural_gas': natural_gas_annual,
            'water': water_annual,
            'nonenergy_material': nonenergy_material_annual,
            'electricity': electricity_annual,
            'other_variable': utility_annual,
            'fixed_om': foc_annual,
            'byproduct_credit': byproduct_credit_annual,
            'disposal_cost': disposal_cost_annual,
        }

    def itemized_cost_table(
        self,
        product=None,
        feedstock_ID='feedstock',
        dataframe=True,
    ):
        """
        H2A-style specific item cost table.

        Returns after-tax present values, percent of total production cost, and
        USD/kg H₂ for:

        * Capital-related costs
        * Fixed O&M
        * Feedstock costs (biomass ``feedstock`` stream by default)
        * Natural gas costs
        * Water costs
        * Non-energy material costs (all other purchased materials)
        * Net electricity costs
        * Byproduct credits
        * Other product costs (negative product sales)
        * Other variable costs (utilities excluding water and electricity)
        * Tax and loss-carryforward interaction

        Decommissioning is excluded.

        Parameters
        ----------
        product :
            Main H₂ product stream. Defaults to ``hydrogen_product``.
        feedstock_ID :
            Flowsheet ID of the biomass feed stream.
        dataframe :
            If True, return a :class:`pandas.DataFrame`; otherwise return a dict.

        Notes
        -----
        Operating rows isolate each cash-flow component with the same tax model
        as :meth:`~biosteam.TEA.solve_price`. Capital uses the full discounted
        capital cashflow with depreciation tax shields and loss forwarding.

        ``USD/kg H2`` uses :meth:`levelized_cost_denominator_kg`, the same basis
        as :meth:`~biosteam.TEA.solve_price`.
        """
        product = self._resolve_product_stream(product)
        annual = self._annual_operating_costs(product, feedstock_ID)
        rows = (
            ('Capital-related costs', self._capital_after_tax_present_value()),
            (
                'Fixed O&M',
                self._after_tax_present_value_operating_cost(
                    annual['fixed_om'], self.startup_FOCfrac
                ),
            ),
            (
                'Feedstock costs',
                self._after_tax_present_value_operating_cost(
                    annual['feedstock'], self.startup_VOCfrac
                ),
            ),
            (
                'Natural gas costs',
                self._after_tax_present_value_operating_cost(
                    annual['natural_gas'], self.startup_VOCfrac
                ),
            ),
            (
                'Water costs',
                self._after_tax_present_value_operating_cost(
                    annual['water'], self.startup_VOCfrac
                ),
            ),
            (
                'Non-energy material costs',
                self._after_tax_present_value_operating_cost(
                    annual['nonenergy_material'], self.startup_VOCfrac
                ),
            ),
            (
                'Net electricity costs',
                self._after_tax_present_value_operating_cost(
                    annual['electricity'], self.startup_VOCfrac
                ),
            ),
            (
                'Byproduct credits',
                -self._after_tax_present_value_sales_credit(
                    annual['byproduct_credit'], self.startup_salesfrac
                ),
            ),
            (
                'Other product costs',
                self._after_tax_present_value_disposal_cost(
                    annual['disposal_cost'], self.startup_salesfrac
                ),
            ),
            (
                'Other variable costs (utilities excluding water and electricity)',
                self._after_tax_present_value_operating_cost(
                    annual['other_variable'], self.startup_VOCfrac
                ),
            ),
        )
        denominator_kg = self.levelized_cost_denominator_kg(product)
        if denominator_kg <= 0.0:
            raise ValueError('hydrogen production rate is zero')
        itemized_atpv = sum(atpv for _, atpv in rows)
        purity = float(product.imass['H2']) / float(product.F_mass)
        reference_atpv = self.solve_price(product) / purity * denominator_kg
        # Taxes with forwarded losses are nonlinear, so independently removing
        # each cost component does not add exactly to solve_price. Report that
        # interaction explicitly rather than proportionally rescaling every row.
        rows = rows + ((
            'Tax and loss-carryforward interaction',
            reference_atpv - itemized_atpv,
        ),)
        total_atpv = reference_atpv
        data = []
        for name, atpv in rows:
            pct = 100.0 * atpv / total_atpv if total_atpv else 0.0
            data.append(
                {
                    'Cost component': name,
                    'After-tax present value [USD]': atpv,
                    '% of total': pct,
                    'USD/kg H2': atpv / denominator_kg,
                }
            )
        data.append(
            {
                'Cost component': 'Total (MSP)',
                'After-tax present value [USD]': total_atpv,
                '% of total': 100.0,
                'USD/kg H2': total_atpv / denominator_kg,
            }
        )
        if dataframe:
            return pd.DataFrame(data).set_index('Cost component')
        return {row['Cost component']: row for row in data}


class FOAKHydrogenTEA(HydrogenTEA):
    """
    Transparent, non-RAND first-of-a-kind hydrogen-plant TEA.

    This class changes financial, construction, startup, and availability
    assumptions only. It does not apply a RAND capital-growth multiplier or a
    second equipment-level process contingency. The inherited ``contingency``
    is the single plant-wide contingency.

    Defaults
    --------
    * Target IRR: 15%
    * Operating days after startup: 300 d/yr
    * Construction: four years (5%, 25%, 40%, 30%)
    * Startup: 21 months
    * Startup fixed cost / variable cost / sales: 110% / 90% / 25%
    * Working capital: 10% of FCI
    * Debt interest / term / fraction: 10% / 12 yr / 40%
    * General plant contingency: 30% of DPI in the inherited capital model
    * Interest during construction is capitalized

    All defaults may be overridden explicitly. Project duration is deliberately
    supplied by the caller because it depends on the plant-design year.
    """

    __slots__ = ()

    tea_basis = 'FOAK (transparent non-RAND)'
    uses_rand = False
    default_assumptions = {
        'IRR': 0.15,
        'operating_days': 300.0,
        'construction_schedule': (0.05, 0.25, 0.40, 0.30),
        'startup_months': 21.0,
        'startup_FOCfrac': 1.10,
        'startup_VOCfrac': 0.90,
        'startup_salesfrac': 0.25,
        'WC_over_FCI': 0.10,
        'finance_interest': 0.10,
        'finance_years': 12,
        'finance_fraction': 0.40,
        'contingency': 0.30,
        'accumulate_interest_during_construction': True,
    }

    def __init__(self, *args, **kwargs):
        for name, value in self.default_assumptions.items():
            kwargs.setdefault(name, value)

        # Older BioSTEAM releases reject startup_months > 12 even though the
        # cash-flow array can represent multi-year startup. Initialize through
        # the public setter with at most 12 months, then store the full period.
        startup_months = float(kwargs.pop('startup_months'))
        if not np.isfinite(startup_months) or startup_months < 0.0:
            raise ValueError('startup_months must be a finite nonnegative value')
        kwargs['startup_months'] = min(startup_months, 12.0)
        super().__init__(*args, **kwargs)
        self._startup_time = startup_months / 12.0

    def _taxable_nontaxable_depreciation_cashflows(self):
        """Return cash flows with explicit support for multi-year startup."""
        TDC = self.TDC
        FCI = self._FCI(TDC)
        C_FC, C_WC, loans, loan_payments, depreciation = (
            self._capital_cashflow_arrays()
        )
        operating_cost = (
            self._escalated_operating_array(self.VOC, self.startup_VOCfrac)
            + self._escalated_operating_array(self.FOC, self.startup_FOCfrac)
        )
        sales = self._escalated_operating_array(
            self.sales, self.startup_salesfrac
        )
        if self.finance_interest:
            taxable = sales - operating_cost - depreciation - loan_payments
            nontaxable = depreciation + loans - C_FC - C_WC
            if not self.accumulate_interest_during_construction:
                start = self._start
                nontaxable[:start] -= loans[:start] * self.finance_interest
        else:
            taxable = sales - operating_cost - depreciation
            nontaxable = depreciation - C_FC - C_WC
        return taxable, nontaxable, depreciation

    def get_cashflow_table(self):
        """Return the full FOAK cash-flow table, including multi-year startup."""
        TDC = self.TDC
        FCI = self._FCI(TDC)
        start = self._start
        years = self._years
        length = start + years
        duration = self._get_duration_array()
        inflation = self._get_inflation_factors()

        data = np.zeros((19, length), dtype=float)
        (
            depreciable_capital,
            fixed_capital,
            working_capital,
            depreciation,
            loans,
            loan_interest,
            loan_payments,
            loan_principal,
            operating_cost,
            sales,
            tax,
            incentives,
            taxed_earnings,
            forwarded_losses,
            net_earnings,
            cashflow,
            discount_factor,
            npv,
            cumulative_npv,
        ) = data

        fixed_capital[:], working_capital[:], loans[:], loan_payments[:], depreciation[:] = (
            self._capital_cashflow_arrays()
        )
        depreciable_capital[:start] = (
            TDC * self._construction_schedule * inflation[:start]
        )
        operating_cost[:] = (
            self._escalated_operating_array(self.VOC, self.startup_VOCfrac)
            + self._escalated_operating_array(self.FOC, self.startup_FOCfrac)
        )
        sales[:] = self._escalated_operating_array(
            self.sales, self.startup_salesfrac
        )

        if self.finance_interest:
            principal = 0.0
            end = min(length, start + self.finance_years)
            for year in range(end):
                interest = (
                    (principal + loans[year]) * self.finance_interest
                    if self.accumulate_interest_during_construction or year >= start
                    else loans[year] * self.finance_interest
                )
                loan_interest[year] = interest
                principal = principal + loans[year] + interest - loan_payments[year]
                loan_principal[year] = principal

        taxable, nontaxable, _ = (
            self._taxable_nontaxable_depreciation_cashflows()
        )
        taxed_earnings[:] = taxable_earnings_with_fowarded_losses(taxable)
        forwarded_losses[1:] = (taxable - taxed_earnings).cumsum()[:-1]
        self._fill_tax_and_incentives(
            incentives,
            taxed_earnings,
            nontaxable,
            tax,
            depreciation,
        )
        net_earnings[:] = taxable + incentives - tax
        cashflow[:] = net_earnings + nontaxable
        discount_factor[:] = 1.0 / self._discount_factors()
        npv[:] = cashflow * discount_factor
        cumulative_npv[:] = npv.cumsum()

        # Monetary columns are reported in million USD; discount factor stays
        # dimensionless, matching BioSTEAM's standard cash-flow table.
        discount_factor *= 1e6
        data /= 1e6
        return pd.DataFrame(data.transpose(), index=duration, columns=cashflow_columns)


def add_itemized_cost_sheet(
    file,
    tea,
    product=None,
    feedstock_ID='feedstock',
    sheet_name='Specific item costs',
):
    """
    Append or replace the H2A-style itemized cost sheet in an Excel report.

    Parameters
    ----------
    file : str
        Path to an existing or new Excel workbook.
    tea : HydrogenTEA
        TEA object for the hydrogen system.
    product :
        Main H₂ product stream.
    feedstock_ID :
        Biomass feed stream ID (default ``'feedstock'``).
    sheet_name :
        Worksheet name.
    """
    table = tea.itemized_cost_table(
        product=product,
        feedstock_ID=feedstock_ID,
        dataframe=True,
    )
    with pd.ExcelWriter(
        file,
        engine='openpyxl',
        mode='a',
        if_sheet_exists='replace',
    ) as writer:
        table.to_excel(writer, sheet_name=sheet_name)
