# -*- coding: utf-8 -*-
"""
TEA for the hydrogen biorefinery.

Sales revenue uses product stream prices (e.g. ``hydrogen_product``).
Tax credits are applied in :class:`HydrogenIncentivesTEA` only:

- **45Q** — CO₂ captured/sequestered (``compressed_CO2`` or ``concentrated_CO2``)
- **45Z** — clean hydrogen production (``hydrogen_product``)

Do not put 45Q/45Z values on those streams' ``.price`` or credits will be double-counted.
"""

from biorefineries.tea.cellulosic_ethanol_tea import CellulosicEthanolTEA as HydrogenTEA

__all__ = ('HydrogenTEA', 'HydrogenIncentivesTEA')


def _flowsheet_stream(tea, name):
    """Return a registered flowsheet stream by ID, or None."""
    registry = tea.system.flowsheet.stream
    return registry[name] if name in registry else None


class HydrogenIncentivesTEA(HydrogenTEA):
    """
  Tax credits for hydrogen and captured CO₂ (45Z and 45Q style).

  Parameters
  ----------
  carbon_credit : float
      USD per tonne CO₂ (default 85, 45Q-style).
  carbon_credit_years : int
      Operating years receiving the carbon credit after construction.
  hydrogen_credit : float
      USD per kg H₂ (default 3, 45Z-style).
  hydrogen_credit_years : int
      Operating years receiving the hydrogen credit after construction.
  """

    __slots__ = (
        'carbon_credit',
        'carbon_credit_years',
        'hydrogen_credit',
        'hydrogen_credit_years',
    )

    def __init__(
        self,
        *args,
        carbon_credit=85.0,
        carbon_credit_years=12,
        hydrogen_credit=3.0,
        hydrogen_credit_years=10,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.carbon_credit = float(carbon_credit)
        self.carbon_credit_years = int(carbon_credit_years)
        self.hydrogen_credit = float(hydrogen_credit)
        self.hydrogen_credit_years = int(hydrogen_credit_years)

    @property
    def operating_hours_per_year(self):
        return self.operating_days * 24.0

    def _annual_kg(self, stream):
        if stream is None or stream.isempty():
            return 0.0
        return stream.F_mass * self.operating_hours_per_year

    @property
    def co2_captured_tonnes_per_year(self):
        """Captured CO₂ sent to storage [tonne/yr] from amine + compression train."""
        for name in ('compressed_CO2', 'concentrated_CO2'):
            stream = _flowsheet_stream(self, name)
            if stream is None:
                continue
            if 'CO2' in stream.chemicals.IDs:
                co2_kg = float(stream.imass['CO2'])
            else:
                co2_kg = stream.F_mass
            return co2_kg * self.operating_hours_per_year / 1000.0
        return 0.0

    @property
    def hydrogen_production_kg_per_year(self):
        """H₂ product rate used for 45Z [kg/yr]."""
        for name in ('hydrogen_product', 'hydrogen'):
            stream = _flowsheet_stream(self, name)
            if stream is not None:
                return self._annual_kg(stream)
        stream = _flowsheet_stream(self, 'hydrogen_for_credit')
        if stream is not None:
            return self._annual_kg(stream)
        return 0.0

    # Backwards-compatible aliases
    @property
    def carbon_amount_utilized(self):
        return self.co2_captured_tonnes_per_year

    @property
    def hydrogen_for_credit_amount(self):
        return self.hydrogen_production_kg_per_year

    @property
    def annual_credit_carbon(self):
        return self.co2_captured_tonnes_per_year * self.carbon_credit

    @property
    def annual_credit_hydrogen(self):
        return self.hydrogen_production_kg_per_year * self.hydrogen_credit

    def _fill_tax_and_incentives(
        self,
        incentives,
        taxable_cashflow,
        nontaxable_cashflow,
        tax,
        depreciation,
    ):
        super()._fill_tax_and_incentives(
            incentives, taxable_cashflow, nontaxable_cashflow, tax, depreciation
        )
        start = self._start
        annual_carbon = self.annual_credit_carbon
        annual_hydrogen = self.annual_credit_hydrogen
        for year in range(len(incentives)):
            if year < start:
                continue
            project_year = year - start + 1
            if project_year <= self.carbon_credit_years:
                incentives[year] += annual_carbon
            if project_year <= self.hydrogen_credit_years:
                incentives[year] += annual_hydrogen
