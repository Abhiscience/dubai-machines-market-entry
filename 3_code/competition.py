"""Competition per country: who supplies each market today (the competitors), their price position and trend,
and an entry-openness index per market x product built only from the import records."""
import json, numpy as np, pandas as pd
B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/'
fl = pd.read_csv(B + 'out/clean_flows.csv', dtype={'hs': str})
inv = pd.read_csv(B + 'out/inventory_abc_xyz.csv', dtype={'hs': str})
por = pd.read_csv(B + 'out/porter.csv', dtype={'hs': str})
HS = {'901060': 'Projector screens', '852862': 'Projectors', '852859': 'Displays & signage', '847290': 'Office machines', '847982': 'Industrial shredders'}
MK = {'SAU': 'Saudi Arabia', 'QAT': 'Qatar', 'KEN': 'Kenya', 'TZA': 'Tanzania'}

# competitor trend: average yearly value in last 2 years vs first 2 years of the market's data
def trend(g, years):
    e = g[g.year.isin(years[:2])].value.sum() / 2; l = g[g.year.isin(years[-2:])].value.sum() / 2
    return (l / e - 1) if e > 0 else np.nan
comp = []
for (m, h), g in fl.groupby(['market', 'hs']):
    ys = sorted(g.year.unique()); muv = np.exp(g.luv.median())
    for iso, s in g.groupby('iso3'):
        r = inv[(inv.market == m) & (inv.hs == h) & (inv.iso3 == iso)].iloc[0]
        suv = np.exp(s.luv.median()) if s.luv.notna().any() else np.nan
        comp.append(dict(market=m, country=MK[m], hs=h, product=HS[h], supplier=iso, value=r.value, share=r.share, cls=r['class'],
                         uv_usd_kg=suv, price_vs_market=(suv / muv) if pd.notna(suv) else np.nan,
                         price_position=('Cheaper' if suv < 0.8 * muv else 'Pricier' if suv > 1.25 * muv else 'At market') if pd.notna(suv) else 'n/a',
                         trend=trend(s, ys), years_active=int(r.active_years)))
comp = pd.DataFrame(comp)
comp['key'] = comp.market + '|' + comp.hs + '|' + comp.supplier
top = comp.sort_values('value', ascending=False).groupby(['market', 'hs']).head(5)
top.to_csv(B + 'out/competitors_top5.csv', index=False)

# entry-openness index (0-100) per market x product, from five measured signals
o = por[['market', 'hs', 'hs_name', 'avg_annual', 'cagr', 'hhi', 'top1', 'top1_share', 'new_supplier_share_of_suppliers', 'budget_share', 'mid_share', 'premium_share', 'mid_growth']].copy()
o['above_budget_share'] = o.mid_share.fillna(0) + o.premium_share.fillna(0)
mm = lambda s: (s - s.min()) / (s.max() - s.min())
o['s_growth'] = mm(o.cagr.clip(-0.3, 0.3))
o['s_low_concentration'] = mm(1 - o.hhi)
o['s_no_dominant_rival'] = mm(1 - o.top1_share)
o['s_newcomers_accepted'] = mm(o.new_supplier_share_of_suppliers)
o['s_room_above_budget'] = mm(o.above_budget_share)
S = ['s_growth', 's_low_concentration', 's_no_dominant_rival', 's_newcomers_accepted', 's_room_above_budget']
o['openness'] = 100 * o[S].mean(axis=1)
o['size_weight'] = o.avg_annual / o.groupby('market').avg_annual.transform('sum')
o['country'] = o.market.map(MK)
o = o.sort_values('openness', ascending=False)
o.to_csv(B + 'out/openness.csv', index=False)
cty = o.groupby(['market', 'country']).apply(lambda g: pd.Series({'openness_size_weighted': float((g.openness * g.size_weight).sum()),
      'openness_simple': float(g.openness.mean()), 'market_usd_year': float(g.avg_annual.sum()),
      'best_product': g.sort_values('openness', ascending=False).hs_name.iloc[0], 'best_product_openness': float(g.openness.max())})).reset_index()
cty = cty.sort_values('openness_size_weighted', ascending=False)
cty['openness_rank'] = cty.openness_size_weighted.rank(ascending=False).astype(int)
cty['size_rank'] = cty.market_usd_year.rank(ascending=False).astype(int)
cty['combined'] = (cty.openness_rank + cty.size_rank) / 2          # equal weight: how open x how big
cty = cty.sort_values(['combined', 'openness_rank'])
cty['rank'] = range(1, len(cty) + 1)
cty.to_csv(B + 'out/openness_country.csv', index=False)
# robustness: does the country ranking change if any one signal is dropped?
rk = []
for drop in S:
    keep = [s for s in S if s != drop]
    t = o.assign(op=100 * o[keep].mean(axis=1)).groupby('market').apply(lambda g: (g.op * g.size_weight).sum()).sort_values(ascending=False)
    rk.append(dict(dropped=drop, order=' > '.join(t.index)))
pd.DataFrame(rk).to_csv(B + 'out/openness_robustness.csv', index=False)
pd.set_option('display.width', 250)
print(cty.round(1).to_string()); print(pd.DataFrame(rk).to_string())
print(o[['market', 'hs_name', 'openness', 'cagr', 'hhi', 'top1', 'top1_share', 'new_supplier_share_of_suppliers', 'above_budget_share']].round(2).to_string())
print(top[top.market.isin(['SAU', 'QAT']) & (top.hs == '901060')][['market', 'supplier', 'share', 'cls', 'uv_usd_kg', 'price_position', 'trend']].round(2).to_string())

# ---- Positioning per country, ranked by size-weighted entry openness (figures filled from the tables) ----
p = lambda v: (f"{v*100:.1f}%" if abs(v) < 0.1 else f"{v*100:.0f}%")
oo = o.set_index(['market', 'hs']); cc = cty.set_index('market')
def best2(m): return o[o.market == m].sort_values('openness', ascending=False).head(2)
txt = {}
b = best2('QAT'); s = oo.loc[('QAT', '901060')]
txt['QAT'] = ("Premium-grade screens and industrial shredders below the leading supplier's price, next-day from Dubai",
  f"Most open market overall (index {cc.loc['QAT'].openness_size_weighted:.0f}). Most open lines: {b.iloc[0].hs_name} ({b.iloc[0].openness:.0f}; top supplier {b.iloc[0].top1} only {p(b.iloc[0].top1_share)}) and {b.iloc[1].hs_name} ({b.iloc[1].openness:.0f}). In screens the US leads with {p(s.top1_share)} and {p(s.above_budget_share)} of value sits above the budget tier, so quality at a lower price than the US is the gap.")
b = best2('SAU'); s = oo.loc[('SAU', '901060')]
txt['SAU'] = ("Enter through the less-contested lines, then mid-tier screens with fast delivery and installer service",
  f"Largest market (USD {cc.loc['SAU'].market_usd_year/1e6:.0f}m a year across the five groups) but more contested (index {cc.loc['SAU'].openness_size_weighted:.0f}). Open lines: {b.iloc[0].hs_name} ({b.iloc[0].openness:.0f}, growing {p(b.iloc[0].cagr)} a year) and {b.iloc[1].hs_name} ({b.iloc[1].openness:.0f}, top supplier only {p(b.iloc[1].top1_share)}). Screens are contested ({s.openness:.0f}): {s.top1} holds {p(s.top1_share)}, so compete only above the budget tier ({p(s.above_budget_share)} of value).")
b = best2('KEN'); s = oo.loc[('KEN', '901060')]
txt['KEN'] = ("Distributor supply from Dubai stock in the open lines only",
  f"Index {cc.loc['KEN'].openness_size_weighted:.0f}, but the market is small (USD {cc.loc['KEN'].market_usd_year/1e6:.0f}m a year) and shrinking. Open: {b.iloc[0].hs_name} ({b.iloc[0].openness:.0f}); closed: screens ({s.openness:.0f}, {s.top1} {p(s.top1_share)}).")
b = best2('TZA')
txt['TZA'] = ("Opportunistic re-exports from Dubai",
  f"Index {cc.loc['TZA'].openness_size_weighted:.0f} and the smallest market (USD {cc.loc['TZA'].market_usd_year/1e6:.1f}m a year); value sits mostly in the budget tier. Best line: {b.iloc[0].hs_name} ({b.iloc[0].openness:.0f}).")
pos = [dict(market=m, rank=int(cc.loc[m]['rank']), usp=txt[m][0], positioning=txt[m][1]) for m in cc.index]
pd.DataFrame(pos).sort_values('rank').to_csv(B + 'out/positioning.csv', index=False)
print(pd.DataFrame(pos).sort_values('rank').to_string())
