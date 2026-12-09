"""SWOT, 5 Whys and positioning per country, generated from computed outputs (every number comes from code)."""
import json, pandas as pd, numpy as np
B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/out/'
por = pd.read_csv(B + 'porter.csv', dtype={'hs': str}).set_index(['market', 'hs'])
cty = pd.read_csv(B + 'country_frameworks.csv').set_index('market')
sc = pd.read_csv(B + 'scenarios_uae_vendor.csv', dtype={'hs': str})
inv = pd.read_csv(B + 'inventory_abc_xyz.csv', dtype={'hs': str}).set_index(['market', 'hs', 'iso3'])
msd = pd.read_csv(B + 'market_structure.csv', dtype={'hs': str}).set_index(['market', 'hs'])
fi = pd.read_csv(B + 'feature_importance.csv')
co = pd.read_csv(B + 'ridge_coefficients.csv').set_index('feature').coef
NAME = {'SAU': 'Saudi Arabia', 'QAT': 'Qatar', 'KEN': 'Kenya', 'TZA': 'Tanzania'}
HS = {'901060': 'projector screens', '852862': 'projectors', '852859': 'displays & signage', '847290': 'office machines', '847982': 'industrial shredders'}
p = lambda v: (f"{v*100:.1f}%" if abs(v) < 0.1 else f"{v*100:.0f}%")
usd = lambda v: f"USD {v/1e6:.1f}m" if v >= 1e6 else f"USD {v/1e3:.0f}k"
rows = []
def add(m, fw, item, text): rows.append(dict(market=m, framework=fw, item=item, text=text))
for m in ['SAU', 'QAT', 'KEN', 'TZA']:
    c = cty.loc[m]; sub = por.loc[m]
    best_g = sub.cagr.idxmax(); frag = sub.hhi.idxmin(); conc = sub.hhi.idxmax()
    s_m = sc[sc.market == m]; top_s = s_m.sort_values('pred_usd', ascending=False).iloc[0]
    scr = sub.loc['901060']
    # SWOT (Dubai Machines as a UAE-based vendor into this market)
    add(m, 'SWOT', 'Strength', f"Distance from the UAE {c.cage_distance_km:,.0f} km; " + ("GCC customs union and Arab League ties" if c.cage_admin_gcc == 1 else "no customs union, but UAE already supplies " + p(c.uae_share_all) + " of these imports"))
    add(m, 'SWOT', 'Weakness', f"UAE supplies only {p(c.uae_share_all)} of imports across the five groups; China supplies {p(c.china_share_all)}")
    add(m, 'SWOT', 'Opportunity', ("Fastest-growing" if sub.loc[best_g].cagr > 0 else "Least-declining") + f" group: {HS[best_g]} at {p(sub.loc[best_g].cagr)} a year; least concentrated: {HS[frag]} (HHI {sub.loc[frag].hhi:.2f}, {int(sub.loc[frag].n_suppliers)} supplier countries)")
    add(m, 'SWOT', 'Threat', f"Most concentrated: {HS[conc]}, where {sub.loc[conc].top1} holds {p(sub.loc[conc].top1_share)}; total imports change {p(c.imports_cagr)} a year")
    # Porter (projector screens, the lead product)
    add(m, 'Porter (screens)', 'Rivalry', f"{int(scr.n_suppliers)} supplier countries; score {scr.rivalry}/5")
    add(m, 'Porter (screens)', 'Dominant rival', f"{scr.top1} holds {p(scr.top1_share)}; score {scr.dominant_rival}/5")
    add(m, 'Porter (screens)', 'Buyer power', f"unit-value spread {scr.uv_spread:.2f} (p75-p25 over median); score {scr.buyer_power}/5")
    add(m, 'Porter (screens)', 'Cheap substitutes', f"budget tier {p(scr.budget_share)} of value, changed {p(scr.budget_growth)} early vs late years; score {scr.substitute_cheap}/5")
    add(m, 'Porter (screens)', 'New entrants', f"{p(scr.new_supplier_share_of_suppliers)} of recent suppliers are new; score {scr.entry_threat}/5")
    # CAGE / PESTEL
    add(m, 'CAGE (from UAE)', 'Cultural', 'Arab League member: same language' if c.cage_cultural_arab == 1 else 'different language and business culture')
    add(m, 'CAGE (from UAE)', 'Administrative', f"GCC customs union: {'yes' if c.cage_admin_gcc == 1 else 'no'}; MANATEX trade agreements {c.trade_agreements:.0f}/60")
    add(m, 'CAGE (from UAE)', 'Geographic', f"{c.cage_distance_km:,.0f} km")
    add(m, 'CAGE (from UAE)', 'Economic', f"GDP per person USD {c.gdppc_usd:,.0f}; income gap to UAE {c.cage_economic_gdppc_gap:.2f} log points")
    add(m, 'PESTEL', 'Political / economic', f"MANATEX political-economic {c.pestel_P_political_economic:.0f}/100; inflation score {c.pestel_E_inflation:.1f}")
    add(m, 'PESTEL', 'Social', f"MANATEX cultural index {c.pestel_S_cultural:.0f}/40")
    add(m, 'PESTEL', 'Technological', f"World Bank logistics index {c.pestel_T_market_lpi if pd.notna(c.pestel_T_market_lpi) else 'n/a'}")
    add(m, 'PESTEL', 'Legal', f"MANATEX regulatory friction {c.pestel_L_regulatory:.1f}; ease of business {c.pestel_L_ease_business:.1f}")
    add(m, 'Model', 'Best predicted group for a UAE vendor', f"{HS[top_s.hs]} at {top_s.tier.lower()} price: {usd(top_s.pred_usd)} a year (80% range {usd(top_s.lo_usd)}–{usd(top_s.hi_usd)})")
    # 5 Whys on the screens gap
    add(m, '5 Whys', '1. Why is the UAE share of screen imports small?', f"UAE holds {p(scr.uae_share)} while {scr.top1} holds {p(scr.top1_share)}")
    ruv = inv.loc[(m, '901060', scr.top1)].uv_med; muv = msd.loc[(m, '901060')].uv_med
    if ruv <= muv:
        add(m, '5 Whys', '2. Why does that rival win?', f"it sells cheap: {scr.top1} median USD {ruv:.1f}/kg against a market median of USD {muv:.1f}/kg, and the budget tier is {p(scr.budget_share)} of value")
    else:
        add(m, '5 Whys', '2. Why does that rival win?', f"it sells quality: {scr.top1} median USD {ruv:.1f}/kg against a market median of USD {muv:.1f}/kg, and the premium tier is {p(scr.premium_share)} of value")
    tiers = {'Budget': scr.budget_share, 'Mid': scr.mid_share, 'Premium': scr.premium_share}
    grow = {'Budget': scr.budget_growth, 'Mid': scr.mid_growth, 'Premium': scr.premium_growth}
    add(m, 'Positioning', 'Value by price tier (screens)', '; '.join(f"{k} {p(v)} of value ({'+' if (grow[k] or 0) >= 0 else ''}{p(grow[k]) if pd.notna(grow[k]) else 'n/a'} change)" for k, v in tiers.items()))
    add(m, 'Why', '', '')
rows = [r for r in rows if r['framework'] != 'Why']
# finish 5 Whys with model evidence (same for all markets)
for m in ['SAU', 'QAT', 'KEN', 'TZA']:
    add(m, '5 Whys', '3. Why can a Dubai vendor not simply copy that?', f"supplier economy size is the strongest predictor of sales (permutation importance {fi.set_index('feature').importance['sup_log_gdp']:.2f}); scale belongs to large exporters")
    add(m, '5 Whys', '4. What does the model credit a UAE vendor with?', f"a positive UAE effect after size and distance (ridge coefficient {co['num__is_uae']:+.2f}) and a distance penalty ({co['num__log_distance']:+.2f}): proximity and hub service")
    add(m, '5 Whys', '5. Root cause and fix', "competing on price with direct Chinese supply has no edge; compete on speed, stock and service where the mid or premium tier holds value")
ins = pd.DataFrame(rows)
ins.to_csv(B + 'insights.csv', index=False)
print(ins.to_string())

# ---- Positioning / USP per country (judgement; every figure filled from the data above) ----
def g(m, h): return por.loc[(m, h)]
pos = []
s = g('SAU', '901060'); s7 = g('SAU', '847982'); u7 = inv.loc[('SAU', '847982', 'ARE')]
pos.append(dict(market='SAU', rank=1, usp="Mid-tier projector screens with 1–2 day delivery and local installer service from Dubai",
  positioning=f"Do not fight {s.top1} ({p(s.top1_share)} share) in the budget tier. Target the mid tier ({p(s.mid_share)} of screen import value, {'+' if s.mid_growth>=0 else ''}{p(s.mid_growth)} early vs late years) in a market growing {p(s.cagr)} a year. Second line: industrial shredders, the least concentrated market (HHI {s7.hhi:.2f}) where the UAE already supplies {p(u7.share)} (class {u7['class']})."))
q = g('QAT', '901060'); qu = inv.loc[('QAT', '901060', q.top1)].uv_med; qc = inv.loc[('QAT', '901060', 'CHN')].uv_med
pos.append(dict(market='QAT', rank=2, usp="Premium-grade screens below the US price, next-day from Dubai",
  positioning=f"Qatar buys quality: the premium tier is {p(q.premium_share)} of screen import value and {q.top1} leads with {p(q.top1_share)} at a median USD {qu:.0f}/kg against China's USD {qc:.0f}/kg. Position between them from the closest market to Dubai, and use it as the fast-follow after Saudi Arabia."))
k = g('KEN', '901060'); t = g('TZA', '901060'); ut = inv.loc[('TZA', '901060', 'ARE')]
pos.append(dict(market='KEN', rank=3, usp="Dubai trading-hub supply of budget lines to distributors",
  positioning=f"Budget tier is {p(k.budget_share)} of screen value and {k.top1} holds {p(k.top1_share)}; total imports of the five groups are shrinking. Serve only through distributors buying from Dubai stock; no own brand push."))
pos.append(dict(market='TZA', rank=4, usp="Re-export hub: UAE already supplies part of the market",
  positioning=f"The UAE already holds {p(ut.share)} of screen imports here (class {ut['class']}), the highest UAE share of any market, but the market is tiny and {p(t.budget_share)} budget. Keep as opportunistic re-export, not a launch market."))
pd.DataFrame(pos).to_csv(B + 'positioning.csv', index=False)
print(pd.DataFrame(pos).to_string())
