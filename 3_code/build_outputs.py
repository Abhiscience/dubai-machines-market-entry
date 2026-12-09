"""Charts (PNG) and the results workbook (xlsx) from the forecast and price-simulation outputs."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds3/'
O = B + 'out/'; C = B + 'charts/'
import os; os.makedirs(C, exist_ok=True)
HS = {'852859': 'Displays & signage', '852862': 'Projectors', '901060': 'Projector screens', '847290': 'Office machines', '847982': 'Industrial shredders'}
MK = {'SAU': 'Saudi Arabia', 'QAT': 'Qatar', 'KEN': 'Kenya', 'TZA': 'Tanzania'}
NAVY, TEAL, ORANGE, GREY, PURPLE = '#0B1F33', '#00838A', '#D9480F', '#9DB0BE', '#7A3B8F'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9DB0BE'})
rd = lambda f: pd.read_csv(O + f, dtype={'hs': str})

# 1 backtests
bt = rd('backtest_market_totals.csv'); bs = rd('backtest_shares.csv'); bp = rd('backtest_price.csv')
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, d, col, title, best in [(ax[0], bt, 'median_ape', 'Market total: median % error (2021–24)', bt.iloc[0].model),
                               (ax[1], bs, 'wmae_pts', 'Supplier share: weighted error, pts (2023–24)', None),
                               (ax[2], bp, 'median_ape', 'Market price: median % error (2021–24)', bp.iloc[0].model)]:
    d = d.sort_values(col)
    sel = best or json.load(open(O + 'forecast_meta.json'))['share_model']
    v = d[col] * (100 if 'ape' in col else 1)
    a.barh(d.model, v, color=[ORANGE if m == sel else TEAL for m in d.model]); a.invert_yaxis(); a.set_title(title, fontsize=11, loc='left')
    for i, x in enumerate(v): a.text(x, i, f' {x:.1f}', va='center', fontsize=9)
fig.suptitle('Backtests on real 2019–2024 data · orange = selected model', x=0.01, ha='left', fontsize=13, fontweight='bold'); fig.tight_layout(); fig.savefig(C + '01_backtests.png', dpi=160); plt.close()

# 2 fan charts Saudi + Qatar
act = rd('actual_market.csv'); fc = rd('forecast_market.csv')
fig, axs = plt.subplots(2, 5, figsize=(17, 6.5))
for i, m in enumerate(['SAU', 'QAT']):
    for j, h in enumerate(HS):
        a = axs[i, j]; ac = act[(act.market == m) & (act.hs == h)]; f = fc[(fc.market == m) & (fc.hs == h)]
        a.plot(ac.year, ac.actual / 1e6, color=NAVY, marker='o', ms=3)
        x = [ac.year.max()] + list(f.year); y = [ac.actual.iloc[-1] / 1e6] + list(f.pred_point / 1e6)
        a.fill_between(f.year, f.p05 / 1e6, f.p95 / 1e6, color=TEAL, alpha=.18, lw=0)
        a.plot(x, y, color=TEAL, ls='--', marker='o', ms=3)
        a.set_title(f'{MK[m]} · {HS[h]}', fontsize=9.5, loc='left'); a.set_xticks([2019, 2021, 2023, 2025, 2027]); a.tick_params(labelsize=8)
        if j == 0: a.set_ylabel('USD m')
fig.suptitle('Predicted inventory: imports by product, actual 2019–24 and forecast 2025–27 (90% band from real backtest errors)', x=0.01, ha='left', fontsize=13, fontweight='bold')
fig.tight_layout(); fig.savefig(C + '02_market_forecasts.png', dpi=160); plt.close()

# 3 ABC-XYZ transitions
ax_ = rd('abc_xyz_actual_vs_predicted.csv'); order = ['AX', 'AY', 'AZ', 'BX', 'BY', 'BZ', 'CX', 'CY', 'CZ']
ct = pd.crosstab(ax_.actual_class, ax_.pred_class).reindex(index=order, columns=order, fill_value=0)
fig, a = plt.subplots(figsize=(7.5, 6.2)); a.imshow(np.log1p(ct.values), cmap='Blues')
for r in range(9):
    for c in range(9):
        v = ct.values[r, c]
        if v: a.text(c, r, v, ha='center', va='center', fontsize=9, color='white' if v > 40 else NAVY)
a.set_xticks(range(9), order); a.set_yticks(range(9), order); a.set_xlabel('Predicted class 2025–27'); a.set_ylabel('Actual class 2019–24')
a.set_title('ABC–XYZ class of every supplier, actual vs predicted\n(780 supplier × market × product combinations)', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(C + '03_abc_xyz_transitions.png', dpi=160); plt.close()

# 4 newcomers
nw = rd('newcomers_first_year.csv'); reg = json.load(open(O + 'newcomer_regression.json')); kt = json.load(open(O + 'newcomer_market_test.json'))
fig, a = plt.subplots(figsize=(9, 4.6)); ms = ['QAT', 'SAU', 'KEN', 'TZA']
data = [nw[nw.market == m].value / 1e3 for m in ms]
bp_ = a.boxplot(data, vert=False, tick_labels=[f'{MK[m]} (n={len(d)})' for m, d in zip(ms, data)], patch_artist=True, showfliers=True)
for p, c in zip(bp_['boxes'], [PURPLE, TEAL, GREY, GREY]): p.set_facecolor(c); p.set_alpha(.5)
a.set_xscale('log'); a.set_xlabel('First-year sales of real new suppliers, USD thousand (log scale)'); a.invert_yaxis()
a.set_title(f'New suppliers that entered 2020–24 (sales ≥ USD {reg["floor_usd"]:,.0f}, Qatar\'s reporting floor)\nMarkets differ (Kruskal–Wallis p = {kt["p_value"]:.3f}); entry price does not (p = {reg["price_p_value"]:.2f})', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(C + '04_newcomers.png', dpi=160); plt.close()

# 5 price forecasts
pa = rd('price_actual.csv'); pf = rd('price_forecast.csv')
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for a, (m, h) in zip(axs, [('SAU', '852862'), ('QAT', '852862'), ('SAU', '847982'), ('QAT', '847982')]):
    x = pa[(pa.market == m) & (pa.hs == h)]; f = pf[(pf.market == m) & (pf.hs == h)]
    a.fill_between(x.year, x.p20, x.p80, color=GREY, alpha=.3, lw=0, label='20th–80th pct of suppliers')
    a.plot(x.year, x.p50, color=NAVY, marker='o', ms=3, label='Market median')
    a.fill_between(f.year, f.median_p05, f.median_p95, color=TEAL, alpha=.18, lw=0, label='Forecast 90% band')
    a.plot([x.year.max()] + list(f.year), [x.p50.iloc[-1]] + list(f.median_point), color=TEAL, ls='--', marker='o', ms=3)
    a.set_title(f'{MK[m]} · {HS[h]}', loc='left', fontsize=10); a.set_ylabel('USD per kg'); a.set_xticks([2019, 2021, 2023, 2025, 2027])
axs[0].legend(fontsize=8, frameon=False, loc='upper left')
fig.suptitle('Price prediction: unit value (USD/kg), value-weighted; estimated customs weights removed', x=0.01, ha='left', fontsize=13, fontweight='bold')
fig.tight_layout(); fig.savefig(C + '05_price_forecasts.png', dpi=160); plt.close()

# 6 entry ranking
er = rd('entry_ranking.csv').head(12)
lab = [f'{MK[m]} · {HS[h]}' for m, h in zip(er.market, er.hs)]
fig, a = plt.subplots(figsize=(10, 5.2))
a.barh(lab, er.entry_odds * 100, color=[PURPLE if m == 'QAT' else TEAL if m == 'SAU' else GREY for m in er.market]); a.invert_yaxis()
for i, (o, p1, p2) in enumerate(zip(er.entry_odds, er.p_cum3_ge_169k, er.p_grow_2024_2027)): a.text(o * 100, i, f'  {o*100:.0f}%  (reach {p1*100:.0f}% × grow {p2*100:.0f}%)', va='center', fontsize=9)
a.set_xlabel('Entry odds, %'); a.set_xlim(0, 40)
a.set_title('Where entry should happen: chance a new entrant reaches USD 169k in 3 years\nAND the market grows 2024→2027 (5,000 draws from real entrants; 1,000 forecast paths)', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(C + '06_entry_ranking.png', dpi=160); plt.close()
print('charts done')

# ---------------- workbook ----------------
wb = Workbook(); F = Font(name='Arial', size=10); FB = Font(name='Arial', size=10, bold=True); FH = Font(name='Arial', size=10, bold=True, color='FFFFFF')
HF = PatternFill('solid', fgColor='0B1F33'); INP = Font(name='Arial', size=10, color='0000FF')
def sheet(name, df, note, widths=None):
    ws = wb.create_sheet(name[:31]); ws['A1'] = note; ws['A1'].font = Font(name='Arial', size=10, italic=True, color='4F6476')
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(row=3, column=j, value=c); cell.font = FH; cell.fill = HF; cell.alignment = Alignment(wrap_text=True, vertical='center')
    for i, row in enumerate(df.itertuples(index=False), 4):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and np.isnan(v): v = None
            if isinstance(v, (np.integer,)): v = int(v)
            if isinstance(v, (np.floating,)): v = float(v)
            ws.cell(row=i, column=j, value=v).font = F
    for j, c in enumerate(df.columns, 1): ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(c, max(11, min(34, len(str(c)) + 3)))
    ws.freeze_panes = 'A4'; return ws
add = lambda df: df.assign(market_name=df.market.map(MK), product=df.hs.map(HS)) if 'market' in df and 'hs' in df else df

ws = wb.active; ws.title = 'README'
lines = [('Dubai Machines · predicted inventory and entry simulation · Alpha Advisory · 31 Oct 2026', True),
 ('', False),
 ('Data (all real): UN Comtrade imports by supplier country, Saudi Arabia, Qatar, Kenya, Tanzania, HS 847290, 847982, 852859, 852862, 901060, 2019-2024; World Bank supplier data; great-circle distance.', False),
 ('No judgement inputs are used in the models. The only non-data figure is the USD 168,670 yardstick (334 units x USD 505), carried from the earlier screen model (management cost figures); it is used only as a threshold.', False),
 ('Dubai Machines has no sales records in this data. The Dubai side uses the real records of UAE exporters (sheet UAE_Exporters) and the UAE supplier profile in the simulation.', False),
 ('', False), ('Sheets', True),
 ('Backtest_Totals / Backtest_Shares / Backtest_Price: model comparisons on held-back real years; selected model = lowest error within the overfit rule.', False),
 ('ABC_XYZ_Suppliers: every supplier in every market x product, actual 2019-24 class and predicted 2025-27 class.', False),
 ('UAE_Exporters: the same for UAE-based exporters (the Dubai channel).', False),
 ('Market_Forecast / Supplier_Forecast: predicted inventory 2025-27 with 90% bands from 1,000 paths of real backtest errors.', False),
 ('Price_Actual / Price_Forecast / Rival_Prices: unit values (USD/kg), estimated customs weights removed (Unit_Value_Quality).', False),
 ('Newcomers / Newcomer_Rampup: 106 real suppliers that entered a market 2020-24 above Qatar\'s reporting floor; survival and 3-year multiple.', False),
 ('Entry_Simulation / Entry_Ranking: Dubai Machines entering each market x product in 2026; entry odds = P(reach yardstick in 3 years) x P(market grows).', False),
 ('Calculator: change the blue inputs to test your own break-even yardstick.', False),
 ('', False), ('Code: forecast.py, price_sim.py, build_outputs.py (folder code/). Charts: folder charts/.', False)]
for i, (t, b) in enumerate(lines, 1):
    ws.cell(row=i, column=1, value=t).font = FB if b else F
ws.column_dimensions['A'].width = 150

sheet('Backtest_Totals', bt, 'Market-total models, rolling-origin backtest 2021-2024 (69 forecasts). Lower error is better.')
sheet('Backtest_Shares', bs, 'Supplier-share models, train on years before t, test t = 2023 and 2024. wmae_pts = value-weighted mean abs error in share points. Overfit rule: gap <= 35%.')
sheet('Backtest_Price', bp, 'Market median unit-value models, rolling-origin backtest.')
sheet('ABC_XYZ_Suppliers', add(ax_), 'A = top 80% of value, B = next 15%, C = rest. X = CV <= 0.5, Y <= 1.0, Z > 1.0. Predicted XYZ uses the spread of 1,000 simulated paths.')
sheet('UAE_Exporters', add(ax_[ax_.iso3 == 'ARE']), 'Real records of UAE-based exporters into each market (the Dubai channel). Not Dubai Machines itself.')
sheet('Market_Forecast', add(fc), 'Predicted market totals (USD). p05/p50/p95 from 1,000 paths re-sampling real backtest errors.')
sheet('Market_Actual', add(act), 'Actual market totals (USD), sum of supplier records.')
sheet('Supplier_Forecast', add(rd('forecast_supplier.csv')), 'Predicted value per supplier (USD) 2025-27.')
sheet('P_Market_Growth', add(rd('p_market_growth.csv')), 'Share of 1,000 forecast paths in which 2027 imports exceed 2024.')
sheet('Price_Actual', add(pa), 'Value-weighted unit value percentiles (USD/kg) per year; rows with estimated weights removed.')
sheet('Price_Forecast', add(pf), 'Predicted market median unit value with 90% band; p20/p80 band from the last 3 years.')
sheet('Rival_Prices', add(rd('rival_prices_recent.csv')), 'Top five suppliers 2022-24 and their value-weighted unit value.')
sheet('Unit_Value_Quality', add(rd('unit_value_quality.csv')), 'Rows whose unit value was identical for 3+ suppliers (weight estimated by customs) are excluded from price work.')
sheet('Newcomers', add(nw), 'Real suppliers that entered after a market x product\'s first year, first-year sales >= Qatar\'s reporting floor.')
sheet('Newcomer_Models', rd('newcomer_model_cv.csv'), 'Can price and profile predict a newcomer\'s first-year sales? 5-fold CV. No model beats the average, so the simulation re-samples real outcomes.')
sheet('Newcomer_Rampup', rd('newcomer_rampup.csv'), 'Real newcomers: share still selling in years 2 and 3; median 3-year total / year-1 sales.')
sim = add(rd('entry_simulation_all.csv'))
sheet('Entry_Simulation', sim, 'Dubai Machines enters in 2026 at a price tier; 5,000 draws of real entrant outcomes, rescaled to the forecast market and capped at the largest real entrant share.')
er_all = add(rd('entry_ranking.csv'))
ws = sheet('Entry_Ranking', er_all.drop(columns=['entry_odds']), 'Best price tier per market x product. entry_odds (last column) is a live formula: P(reach yardstick) x P(market grows).')
cols = list(er_all.drop(columns=['entry_odds']).columns); c1 = get_column_letter(cols.index('p_cum3_ge_169k') + 1); c2 = get_column_letter(cols.index('p_grow_2024_2027') + 1); oc = len(cols) + 1
h = ws.cell(row=3, column=oc, value='entry_odds'); h.font = FH; h.fill = HF
for r in range(4, 4 + len(er_all)): ws.cell(row=r, column=oc, value=f'={c1}{r}*{c2}{r}').font = F
calc = wb.create_sheet('Calculator')
rows = [('Break-even yardstick calculator', None, None), ('Blue cells are inputs. Defaults: earlier screen model (management cost figures).', None, None), (None, None, None),
        ('Test cost (USD)', 29000, 'MANATEX entry cost USD 26-32k, mid-point'), ('Profit per unit (USD)', 87, 'Earlier pricing model median'), ('Price per unit (USD)', 505, 'Earlier pricing model'),
        ('Units to break even', '=B4/B5', 'Formula'), ('Sales to break even (USD)', '=B7*B6', 'Formula'),
        ('Real median first-year sales of a new entrant, Qatar (USD)', float(nw[nw.market == 'QAT'].value.median()), 'Sheet Newcomers'),
        ('Real median first-year sales of a new entrant, Saudi Arabia (USD)', float(nw[nw.market == 'SAU'].value.median()), 'Sheet Newcomers'),
        ('Years to break even at the Qatar median', '=B8/B9', 'Formula'), ('Years to break even at the Saudi median', '=B8/B10', 'Formula')]
for i, (a, b, c) in enumerate(rows, 1):
    calc.cell(row=i, column=1, value=a).font = FB if i == 1 else F
    if b is not None: calc.cell(row=i, column=2, value=b).font = INP if i in (4, 5, 6) else F
    if c: calc.cell(row=i, column=3, value=c).font = Font(name='Arial', size=9, italic=True, color='4F6476')
calc.column_dimensions['A'].width = 60; calc.column_dimensions['B'].width = 16; calc.column_dimensions['C'].width = 45
for r in (4, 6, 8, 9, 10): calc.cell(row=r, column=2).number_format = '#,##0'
for r in (7, 11, 12): calc.cell(row=r, column=2).number_format = '0.0'
wb.save(B + 'Dubai_Machines_Predicted_Inventory_Model.xlsx'); print('workbook done')
