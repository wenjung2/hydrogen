# Biohydrogen TEA cost basis and GCAM transfer boundary

This file records the central assumptions used by `biorefinery/model.py` and
the boundary between BioSTEAM and GCAM. Monetary quantities are 2016 USD unless
otherwise noted.

| Item | Central assumption | Treatment and provenance |
|---|---:|---|
| Real project IRR | 10% | Fixed, not sampled. Retained as the study's H2A-style financing case; an 8% robustness case may be reported separately. |
| Federal corporate income tax | 21% | Fixed central US federal rate. IRS Publication 542: https://www.irs.gov/publications/p542 |
| Operating time | 330 days/yr | Fixed central design availability. |
| Debt fraction / interest / term | 60% / 3.7% / 10 yr | Fixed project-finance assumptions; report explicitly because they materially affect MSP. |
| Direct installed equipment | BioSTEAM unit cost algorithms | Scaled from each unit's documented design and cost correlations. |
| Proratable / field / construction / contingency | 15% / 2% / 10% / 15% of installed cost | Existing project assumptions. These factors require a primary design-report citation before publication; they are not inferred from simulation outputs. |
| Land | USD 2,751,813 | Existing project assumption. Replace or justify from the selected plant/site design basis before publication. |
| Working capital | 5% of FCI | Existing project assumption. |
| Labor | USD 3,651,112/yr at 2,205 dry short ton/day | Scales linearly with sampled dry feed rate. Linear scaling is a transparent approximation and should be tested against a staffing-based estimate. |
| Corn stover | USD 0.068682/kg as received | About USD 77.9/dry short ton at 20 wt% moisture. Used only for standalone MSP; GCAM prices biomass endogenously. DOE biomass-gasification targets use H2A assumptions and publish a biomass-price basis: https://www.energy.gov/cmei/fuels/doe-technical-targets-hydrogen-production-biomass-gasification |
| Natural gas and electricity | 2016–2023 EIA industrial averages | Used only for standalone MSP. GCAM prices these market inputs endogenously, so their prices are excluded from process-innovation uncertainty transferred to GCAM. EIA series are linked in `_process_settings.py`. |
| Water | Separate GCAM input coefficient | Excluded from the GCAM non-energy input cost to avoid double counting. |
| Non-energy chemicals/catalysts | Itemized stream prices | Included in GCAM non-energy cost. Olivine and MEA dominate the present model; their price and makeup ranges should receive primary supplier/report validation. |
| CO2 transport and storage | Excluded from BioSTEAM | GCAM's carbon-storage market supplies this cost. No T&S cost or impact is added in BioSTEAM. |
| GCAM non-energy input cost | Capital + fixed O&M + non-energy materials + other non-market variable costs + disposal/coproduct effects + tax interaction | Feedstock, natural gas, water, purchased electricity, and CO2 T&S are excluded to avoid double counting GCAM market inputs. GCAM documentation defines technology `input-cost` in 1975 USD/GJ: https://jgcri.github.io/gcam-doc/v5.1/en_technologies.html |
| 2016-to-1975 conversion | 0.272543959759891 1975 USD per 2016 USD | Preserves the currency conversion in the existing project GCAM add-ons (7.339085525 becomes 2.00022343). This exact factor must be tied to the study's selected deflator series in the manuscript/data supplement before publication. |

The itemized MSP table contains an explicit **tax and loss-carryforward
interaction**. It reconciles the independently perturbed cost rows to the exact
`solve_price` result without proportionally rescaling physical cost categories.
