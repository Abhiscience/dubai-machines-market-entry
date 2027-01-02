# Dubai Machines: GCC market entry analysis

## ▶ Play it live (no download needed)

- **[Market entry simulator](https://abhiscience.github.io/dubai-machines-market-entry/6_presentation_and_simulator/Entry_Simulator.html)**: change the settings and watch the entry verdict update
- **[The FDI Summit](https://abhiscience.github.io/dubai-machines-market-entry/fdi-summit/)**: interactive presentation and simulation on foreign direct investment


MBA international business consultancy project (Curtin University Dubai, Alpha Advisory team, 2026) for Dubai Machines, a Dubai-based office and industrial equipment supplier assessing entry into Saudi Arabia and Qatar.

**Team:** Abhinav Sharma (Engagement Manager), Dhruv Verma, Joel John, Dip Valji Kerai, Disha Sarkar.

**Recommendation:** test in Qatar, scale in Saudi Arabia, through installer partners, with spend released in gated steps.

## Final deliverables (`7_final_deliverables/`)
- Internationalisation Strategy Report (.docx)
- Road to Market 15-minute pitch and Week 12 Final Recommendation decks (.pptx)

Market scoring sheets for each product line are in `1_raw_data/market_scoring_sheets/`.

---

## Full analysis backup (31 October 2026)

All modelling uses real data: UN Comtrade imports by supplier country (Saudi Arabia, Qatar, Kenya, Tanzania;
HS 847290, 847982, 852859, 852862, 901060; 2019–2024) and World Bank supplier data. Dubai Machines' own sales
records were not available; the Dubai side uses real records of UAE-based exporters. The only non-data figure is
the USD 168,670 break-even yardstick (334 units × USD 505) from the earlier cost model, used only as a threshold.

## Start here
- `Dubai_Machines_Predicted_Inventory_Model.xlsx` – every result table, a README sheet and a live calculator.
- `5_charts/` – backtests, market forecasts, ABC–XYZ transitions, newcomer outcomes, price forecasts, entry ranking.

## Folders
| Folder | Contents |
|---|---|
| 1_raw_data | Comtrade extracts as fetched (ct_part1/2 with checksums), assembled comtrade.csv, World Bank, country centroids, M49 codes |
| 2_clean_data | clean_flows.csv (2,546 rows), model_table.csv (features), manatex_factors.csv |
| 3_code | assemble → pipeline → frameworks → insights → competition (earlier model); forecast → price_sim → build_outputs (new model) |
| 4_outputs/earlier_competition_model | 12-model comparison, ABC–XYZ, Porter, openness index, positioning |
| 4_outputs/predicted_inventory_and_price | backtests, 2025–27 market and supplier forecasts, ABC–XYZ actual vs predicted, price forecasts, newcomer evidence, entry simulation and ranking. `superseded_first_attempt/` = a first one-level model that under-predicted totals; kept for audit only |
| 6_presentation_and_simulator | 50-slide deck (pptx), offline simulator and step links. Note: built before the predicted-inventory model; does not yet include it |

## Run order (Python 3, pandas, scikit-learn, xgboost, statsmodels, matplotlib, openpyxl)
1. `python 3_code/forecast.py` – market-total and supplier-share models, backtest, 1,000-path forecast, ABC–XYZ actual vs predicted
2. `python 3_code/price_sim.py` – unit-value cleaning, price models, newcomer evidence, 5,000-draw entry simulation, ranking
3. `python 3_code/build_outputs.py` – charts and workbook
(Paths inside the scripts point to the original working folders; change IN/OUT at the top to this folder's paths.)

## Key results
- Selected models: market total = mean of last 3 years (median error 31%); supplier share = mean of last 3 shares
  (gradient boosting was more accurate but overfit, gap 41%); price = last year's price (median error 44%).
- 106 real newcomers (first-year sales ≥ USD 5,594, Qatar's reporting floor): median first-year sales Qatar USD 40,044,
  Saudi Arabia USD 30,029; markets differ (p = 0.012); entry price does not (p = 0.66).
- Entry odds (reach USD 169k in 3 years × market grows 2024→27): Qatar projectors 20%, Qatar office machines 20%,
  Qatar displays 17%, Saudi office machines 13%, Qatar industrial shredders 12%, Saudi projectors 10%.

## Local supplier analysis (added 1 November 2026)
- `Dubai_Machines_Local_Supplier_Analysis.xlsx`; raw listings in `1_raw_data/local_sellers/`; code `3_code/local_suppliers.py`; charts 07–08.
- Real data: live shelf listings of local sellers (Jarir, Amazon.sa, Noon, trendyol, Jazp via Pricena) and UN Comtrade Saudi exports vs re-exports.
- Listing counts measure assortment, not sales; no local seller publishes unit sales.
