"""One Excel workbook holding every dataset used for modelling, with a data dictionary and sources."""
import pandas as pd, numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
S = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/'
MK = {'SAU': 'Saudi Arabia', 'QAT': 'Qatar', 'KEN': 'Kenya', 'TZA': 'Tanzania'}
HS = {'852859': 'Displays & signage', '852862': 'Projectors', '901060': 'Projector screens', '847290': 'Office machines (paper shredders, banknote counters)', '847982': 'Industrial shredders (metal, plastic)'}
raw = pd.read_csv(S + 'ds2/raw/comtrade.csv', dtype={'hs': str})
cl = pd.read_csv(S + 'ds2/out/clean_flows.csv', dtype={'hs': str})
mt = pd.read_csv(S + 'ds2/out/model_table.csv', dtype={'hs': str})
wb_ = pd.read_csv(S + 'ds2/raw/wb.csv')
nw = pd.read_csv(S + 'ds3/out/newcomers_first_year.csv', dtype={'hs': str})
uq = pd.read_csv(S + 'ds3/out/unit_value_quality.csv', dtype={'hs': str})
mx = pd.read_csv(S + 'ds2/out/manatex_factors.csv')
for d in (raw, cl, mt, nw, uq):
    d.insert(1, 'market_name', d.market.map(MK)); d.insert(3, 'product_group', d.hs.map(HS))
# forecasting panel (same construction as forecast.py)
fy = cl.groupby(['market', 'hs']).year.min()
keys = cl[['market', 'hs', 'iso3']].drop_duplicates()
P = pd.DataFrame([(k.market, k.hs, k.iso3, y) for _, k in keys.iterrows() for y in range(fy[(k.market, k.hs)], 2025)], columns=['market', 'hs', 'iso3', 'year'])
P = P.merge(cl.groupby(['market', 'hs', 'iso3', 'year']).agg(value=('value', 'sum'), kg=('kg', 'sum'), unit_value_usd_kg=('uv', 'median')).reset_index(), how='left')
P['value'] = P.value.fillna(0); P['recorded'] = P.kg.notna().astype(int)
P['market_total'] = P.groupby(['market', 'hs', 'year']).value.transform('sum'); P['share'] = P.value / P.market_total
P.insert(1, 'market_name', P.market.map(MK)); P.insert(3, 'product_group', P.hs.map(HS))
used = set(mt.iso3) | set(cl.iso3)
wbu = wb_[wb_.iso3.isin(used | set(MK))].rename(columns={'gdp_musd': 'gdp_usd_million', 'gdppc_usd': 'gdp_per_person_usd', 'lpi': 'logistics_performance_index'})
counts = pd.DataFrame([
 ('Raw_Comtrade', len(raw), 'UN Comtrade public API, imports (flow M), reporters SAU QAT KEN TZA, partners = all countries, 2019-2024, HS6 codes 847290 847982 852859 852862 901060. Fetched 2026-10; parts checksum-verified.'),
 ('Clean_Flows', len(cl), 'Raw minus World totals, aggregates (E19, _X, SGS, VAT), re-imports, 1 zero row; Other Asia nes (S19) mapped to Taiwan; 50 unit-value outliers capped.'),
 ('Model_Features', len(mt), 'Clean flows joined to supplier data (World Bank), distance between country centroids, GCC/EAC/Arab League pairs, MANATEX market scores.'),
 ('Forecast_Panel', len(P), 'Every supplier x market x product x year from the market\'s first year; a year with no record = 0 sales. Used by forecast.py.'),
 ('Newcomers', len(nw), 'Suppliers that entered a market x product after its first year, first-year sales >= USD 5,594 (Qatar\'s smallest recorded flow), usable unit value. Used by price_sim.py.'),
 ('Unit_Value_Quality', len(uq), 'Per market x product x year: rows with an estimated customs weight (same USD/kg for 3+ suppliers) are excluded from price models.'),
 ('World_Bank', len(wbu), 'World Bank WDI: GDP (USD m), GDP per person (USD), Logistics Performance Index; latest available year at fetch.'),
 ('MANATEX_Factors', len(mx), 'MANATEX 2026 scores by product and country (client workbooks). Used only in the earlier model and the MANATEX check.')], columns=['sheet', 'rows', 'source and processing'])
DICT = pd.DataFrame([
 ('market', 'Importing country code (SAU, QAT, KEN, TZA)'), ('hs', 'Customs product code, 6 digits (Harmonized System 2017/2022)'), ('year', 'Calendar year of the import'),
 ('iso3', 'Supplier (exporting) country code'), ('value', 'Import value, US dollars (CIF), as reported'), ('netwgt / kg', 'Net weight, kilograms'),
 ('reported', '1 = quantity reported by customs, 0 = estimated by Comtrade'), ('src', 'Raw file part the row came from'), ('uv', 'Unit value = value / kg (USD per kg)'),
 ('luv', 'Natural log of unit value'), ('y', 'Natural log of (1 + value): model target in the earlier model'), ('log_distance', 'Log km between supplier and market centroids'),
 ('sup_log_gdp / sup_log_gdppc', 'Log supplier GDP / GDP per person (World Bank)'), ('sup_lpi', 'Supplier Logistics Performance Index (1-5)'),
 ('gcc_pair / eac_pair / arab_pair', '1 if supplier and market share the GCC customs union / East African Community / Arab League'),
 ('is_china / is_uae', '1 if supplier is China / the UAE'), ('gdppc_gap', 'Absolute log gap in GDP per person, supplier vs market'),
 ('mkt_*', 'MANATEX market scores (earlier model only)'), ('share', 'Supplier value / market total that year'),
 ('rel_price', 'Log of entrant unit value / market median unit value in its entry year'), ('s0', 'Entrant\'s first year in that market x product'),
 ('mtot / market_total', 'Sum of all supplier values for that market x product x year')], columns=['field', 'meaning'])
wb = Workbook(); F = Font(name='Arial', size=10); FB = Font(name='Arial', size=10, bold=True); FH = Font(name='Arial', size=10, bold=True, color='FFFFFF'); HF = PatternFill('solid', fgColor='0B1F33')
def put(ws, df, r0=1):
    for j, c in enumerate(df.columns, 1):
        x = ws.cell(row=r0, column=j, value=c); x.font = FH; x.fill = HF; x.alignment = Alignment(wrap_text=True)
        ws.column_dimensions[get_column_letter(j)].width = max(10, min(40, len(str(c)) + 4))
    for i, row in enumerate(df.itertuples(index=False), r0 + 1):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and np.isnan(v): v = None
            elif isinstance(v, np.integer): v = int(v)
            elif isinstance(v, np.floating): v = float(v)
            ws.cell(row=i, column=j, value=v).font = F
    ws.freeze_panes = ws.cell(row=r0 + 1, column=1)
ws = wb.active; ws.title = 'About'
ws['A1'] = 'Dubai Machines · data used for modelling · Alpha Advisory · 1 November 2026'; ws['A1'].font = Font(name='Arial', size=12, bold=True)
ws['A2'] = 'All rows are real records. Dubai Machines\' own sales were not available; UAE-based exporters (iso3 = ARE) are the Dubai channel.'; ws['A2'].font = F
put(ws, counts, 4); ws.column_dimensions['C'].width = 140
put(wb.create_sheet('Data_Dictionary'), DICT); wb['Data_Dictionary'].column_dimensions['B'].width = 90
for name, df in [('Raw_Comtrade', raw), ('Clean_Flows', cl), ('Model_Features', mt), ('Forecast_Panel', P), ('Newcomers', nw), ('Unit_Value_Quality', uq), ('World_Bank', wbu), ('MANATEX_Factors', mx)]:
    put(wb.create_sheet(name), df)
out = S + 'ds3/Dubai_Machines_Modelling_Data.xlsx'; wb.save(out); print(out, counts[['sheet', 'rows']].to_dict('records'))
