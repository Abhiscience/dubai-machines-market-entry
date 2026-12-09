"""Country frameworks computed from the trade data + World Bank + MANATEX: Porter (quantified),
CAGE (UAE -> market), PESTEL (indicator view), and new-entrant openness. Output feeds SWOT / 5 Whys."""
import json, numpy as np, pandas as pd
B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/'
fl = pd.read_csv(B + 'out/clean_flows.csv', dtype={'hs': str})
ms = pd.read_csv(B + 'out/market_structure.csv', dtype={'hs': str})
tier = pd.read_csv(B + 'out/price_tiers.csv', dtype={'hs': str})
mt = pd.read_csv(B + 'out/model_table.csv', dtype={'hs': str})
wb = pd.read_csv(B + 'raw/wb.csv').set_index('iso3')
HS = {'901060': 'Projector screens', '852862': 'Projectors', '852859': 'Displays & signage', '847290': 'Office machines', '847982': 'Industrial shredders'}

# new-entrant openness: share of suppliers selling in the last 2 years that did not sell in the first 2 years
ent = []
for (m, h), g in fl.groupby(['market', 'hs']):
    ys = sorted(g.year.unique())
    early = set(g[g.year.isin(ys[:2])].iso3); late = g[g.year.isin(ys[-2:])]
    new = late[~late.iso3.isin(early)]
    ent.append(dict(market=m, hs=h, new_supplier_share_of_suppliers=late[~late.iso3.isin(early)].iso3.nunique() / late.iso3.nunique(),
                    new_supplier_value_share=new.value.sum() / late.value.sum()))
ent = pd.DataFrame(ent)
por = ms.merge(ent, on=['market', 'hs'])
bud = tier[tier.tier == 'Budget'][['market', 'hs', 'share', 'growth']].rename(columns={'share': 'budget_share', 'growth': 'budget_growth'})
mid = tier[tier.tier == 'Mid'][['market', 'hs', 'share', 'growth']].rename(columns={'share': 'mid_share', 'growth': 'mid_growth'})
pre = tier[tier.tier == 'Premium'][['market', 'hs', 'share', 'growth']].rename(columns={'share': 'premium_share', 'growth': 'premium_growth'})
por = por.merge(bud, on=['market', 'hs'], how='left').merge(mid, on=['market', 'hs'], how='left').merge(pre, on=['market', 'hs'], how='left')
# Porter scores 1 (weak force, good for us) .. 5 (strong force), from the data
def sc(v, lo, hi, rev=False):
    if pd.isna(v): return np.nan
    x = (min(max(v, lo), hi) - lo) / (hi - lo); x = 1 - x if rev else x
    return round(1 + 4 * x, 1)
por['rivalry'] = por.n_suppliers.apply(lambda v: sc(v, 10, 80))             # more suppliers = more rivalry
por['dominant_rival'] = por.top1_share.apply(lambda v: sc(v, 0.15, 0.8))     # one supplier dominates
por['buyer_power'] = por.uv_spread.apply(lambda v: sc(v, 0.6, 3.0))          # wide price choice = buyer power
por['substitute_cheap'] = por.budget_share.apply(lambda v: sc(v, 0.1, 0.8))  # budget tier pressure
por['entry_threat'] = por.new_supplier_share_of_suppliers.apply(lambda v: sc(v, 0.1, 0.6))
por['hs_name'] = por.hs.map(HS)
por.to_csv(B + 'out/porter.csv', index=False)

# CAGE from UAE to each market, and PESTEL indicator view
first = mt.groupby('market').first()
uae = mt[mt.iso3 == 'ARE'].groupby('market').first()
rec = json.load(open(B + '../work/records2.json'))
CN = {'Saudi Arabia': 'SAU', 'Qatar': 'QAT', 'Kenya': 'KEN', 'Tanzania': 'TZA'}
man = {}
for k, r in rec.items():
    c = CN[k.split('|')[1]]
    man.setdefault(c, []).append(r)
rows = []
for m in ['SAU', 'QAT', 'KEN', 'TZA']:
    rs = pd.DataFrame([{**{'pol': r['S6 Political and Economic Index'], 'inc': r['S4 Income level (GDP)'], 'cult': r['S5 Cultural Index'],
                          'reg': r['S4 Regulatory Friction Score'], 'ease': r['S4 Ease of Doing business'], 'risk': r['S4 Risk rating scale'],
                          'infl': r['S4 Inflation rate, average consumer prices'], 'ta': r['S7 Trade Agreements'], 'dem': r['S4 Existing Demand'],
                          'total': r['TOTAL']}} for r in man[m]]).mean()
    u = uae.loc[m] if m in uae.index else None
    tot = fl[fl.market == m].groupby('year').value.sum()
    rows.append(dict(market=m,
        imports_5groups_avg_usd=float(tot.mean()), imports_cagr=float((tot.iloc[-1] / tot.iloc[0]) ** (1 / (tot.index[-1] - tot.index[0])) - 1),
        uae_share_all=float(fl[(fl.market == m) & (fl.iso3 == 'ARE')].value.sum() / fl[fl.market == m].value.sum()),
        china_share_all=float(fl[(fl.market == m) & (fl.iso3 == 'CHN')].value.sum() / fl[fl.market == m].value.sum()),
        cage_distance_km=float(np.exp(u.log_distance)) if u is not None else np.nan,
        cage_admin_gcc=int(u.gcc_pair) if u is not None else np.nan, cage_admin_eac=0,
        cage_cultural_arab=int(u.arab_pair) if u is not None else np.nan,
        cage_economic_gdppc_gap=float(u.gdppc_gap) if u is not None else np.nan,
        pestel_P_political_economic=rs.pol, pestel_E_income=rs.inc, pestel_E_inflation=rs.infl, pestel_S_cultural=rs.cult,
        pestel_T_market_lpi=float(wb.loc[m, 'lpi']) if pd.notna(wb.loc[m, 'lpi']) else np.nan,
        pestel_L_regulatory=rs.reg, pestel_L_ease_business=rs.ease, risk=rs.risk, trade_agreements=rs.ta,
        existing_demand=rs.dem, manatex_total_avg=rs.total, gdppc_usd=float(wb.loc[m, 'gdppc_usd'])))
cty = pd.DataFrame(rows)
cty.to_csv(B + 'out/country_frameworks.csv', index=False)
pd.set_option('display.width', 250)
print(cty.round(3).T.to_string())
print(por[['market', 'hs_name', 'cagr', 'hhi', 'top1', 'top1_share', 'uae_share', 'budget_share', 'budget_growth', 'mid_share', 'mid_growth', 'premium_share', 'premium_growth', 'new_supplier_share_of_suppliers', 'rivalry', 'dominant_rival', 'buyer_power', 'substitute_cheap', 'entry_threat']].round(2).to_string())
