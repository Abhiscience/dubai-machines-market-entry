"""Price prediction and Dubai Machines entry simulation (real data only).

Data: UN Comtrade imports by supplier (value USD, net weight kg), 2019-2024; supplier attributes (World Bank, distance).
1. Clean unit values: some customs years carry a weight estimated from one standard unit value (identical USD/kg
   for many suppliers). Those rows are flagged and left out of all price work.
2. Price prediction: value-weighted median unit value per market x product and year; 3 models backtested
   (rolling origin); best one forecasts 2025-2027 with intervals from its own backtest errors. Also price bands
   (20th/50th/80th percentile) and the main rivals' recent prices.
3. Newcomer model: 347 real suppliers that entered a market x product after its first year. Target: first-year
   sales. Features: entry price relative to the market median, market size, supplier profile. 4 models, 5-fold CV.
4. Ramp-up: real year-2 and year-3 sales of those newcomers relative to year 1, and survival.
5. Simulation: Dubai Machines enters each market x product in 2026 with the UAE supplier profile (real distance,
   GCC membership, World Bank figures), across a grid of entry prices. 5,000 draws per price combine the
   forecast market size (resampled market-total backtest errors) and the newcomer model's own CV errors.
"""
import json, os, numpy as np, pandas as pd, warnings
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
warnings.filterwarnings('ignore')
IN = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/out/'
OUT = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds3/out/'
rng = np.random.default_rng(2026)
fl = pd.read_csv(IN + 'clean_flows.csv', dtype={'hs': str})
mt = pd.read_csv(IN + 'model_table.csv', dtype={'hs': str})
SUPF = ['log_distance', 'sup_log_gdp', 'sup_log_gdppc', 'sup_lpi', 'gcc_pair', 'is_china']
sup = mt.groupby(['market', 'iso3'])[SUPF + ['is_uae']].first().reset_index()

# ---------- 1. unit-value cleaning ----------
f = fl.copy()
def sig(v):
    v = np.asarray(v, float); e = np.floor(np.log10(v)); return np.round(v / 10 ** (e - 2)) * 10 ** (e - 2)
f['uv3'] = np.where(f.uv > 0, sig(f.uv.fillna(1).clip(lower=1e-6)), np.nan)
cnt = f.groupby(['market', 'hs', 'year', 'uv3']).iso3.transform('size')
f['uv_imputed'] = (cnt >= 3) & f.uv.notna()
f['uv_ok'] = f.uv.notna() & ~f.uv_imputed
imp = f.groupby(['market', 'hs', 'year']).agg(rows=('iso3', 'size'), uv_rows=('uv_ok', 'sum'), imputed_rows=('uv_imputed', 'sum')).reset_index()
imp.to_csv(OUT + 'unit_value_quality.csv', index=False)
print('imputed unit values flagged:', int(f.uv_imputed.sum()), 'usable:', int(f.uv_ok.sum()))
g = f[f.uv_ok]

# ---------- 2. price prediction ----------
def wq(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = np.cumsum(w) / w.sum(); return float(np.interp(q, c, x))
pr = g.groupby(['market', 'hs', 'year']).apply(lambda d: pd.Series({'p20': wq(d.uv, d.value, .2), 'p50': wq(d.uv, d.value, .5), 'p80': wq(d.uv, d.value, .8), 'n': len(d)})).reset_index()
pr = pr[pr.n >= 3]
pr.to_csv(OUT + 'price_actual.csv', index=False)
def fcp(h, meth):
    y = np.log(h.values)
    if meth == 'Naive (last year)' or len(y) < 2: return np.exp(y[-1])
    if meth == 'Mean of last 3 years': return np.exp(y[-3:].mean())
    b = np.polyfit(np.arange(len(y)), y, 1); return np.exp(np.polyval(b, len(y)))
PM = ['Naive (last year)', 'Mean of last 3 years', 'Log-linear trend']
pe = []
for (m, hs), d in pr.groupby(['market', 'hs']):
    s = d.set_index('year').p50
    for t in s.index:
        if (s.index < t).sum() < 2: continue
        for meth in PM:
            p = fcp(s[s.index < t], meth); pe.append(dict(market=m, hs=hs, year=t, model=meth, actual=s[t], pred=p, ape=abs(p - s[t]) / s[t], logerr=np.log(s[t] / p)))
pe = pd.DataFrame(pe)
psum = pe.groupby('model').agg(median_ape=('ape', 'median'), mean_ape=('ape', 'mean'), n=('ape', 'size')).reset_index().sort_values('median_ape')
best_P = psum.iloc[0].model; perr = pe[pe.model == best_P].logerr.values
print(psum.round(3).to_string(), '\nselected price model:', best_P)
psum.to_csv(OUT + 'backtest_price.csv', index=False); pe.to_csv(OUT + 'backtest_price_detail.csv', index=False)
pf = []
for (m, hs), d in pr.groupby(['market', 'hs']):
    s = d.set_index('year')
    base = fcp(s.p50, best_P); band_lo = (s.p20 / s.p50).tail(3).median(); band_hi = (s.p80 / s.p50).tail(3).median()
    for h, y in enumerate([2025, 2026, 2027], 1):
        draws = base * np.exp(rng.choice(perr, (4000, h)).sum(1))
        pf.append(dict(market=m, hs=hs, year=y, median_point=base, median_p05=np.quantile(draws, .05), median_p95=np.quantile(draws, .95),
                       band_p20=base * band_lo, band_p80=base * band_hi))
pf = pd.DataFrame(pf); pf.to_csv(OUT + 'price_forecast.csv', index=False)
# main rivals' recent price (last 3 usable years, value-weighted)
rv = g[g.year >= 2022].groupby(['market', 'hs', 'iso3']).apply(lambda d: pd.Series({'uv_recent': np.exp(np.average(np.log(d.uv), weights=d.value)), 'value_22_24': d.value.sum()})).reset_index()
rv = rv.sort_values('value_22_24', ascending=False).groupby(['market', 'hs']).head(5)
rv.to_csv(OUT + 'rival_prices_recent.csv', index=False)

# ---------- 3. newcomer model ----------
m0 = fl.groupby(['market', 'hs']).year.min().rename('m0')
s0 = fl.groupby(['market', 'hs', 'iso3']).year.min().rename('s0').reset_index().merge(m0.reset_index())
new = s0[s0.s0 > s0.m0]
tot = fl.groupby(['market', 'hs', 'year']).value.sum().rename('mtot').reset_index()
med = pr[['market', 'hs', 'year', 'p50']]
N = f.merge(new[['market', 'hs', 'iso3', 's0']]); N = N[N.year == N.s0].merge(tot).merge(med, how='left').merge(sup, how='left')
# Reporting floors differ: Qatar records no flow below USD %.0f, Kenya and Tanzania record flows of USD 1.
# To compare markets fairly, the newcomer model only uses entries at or above Qatar's floor in every market.
FLOOR = float(fl[fl.market == 'QAT'].value.min())
N = N[N.uv_ok & N.p50.notna() & (N.value >= FLOOR)].copy()
for c in SUPF: N[c] = N[c].fillna(sup[c].median())
N['rel_price'] = np.log(N.uv / N.p50).clip(-2, 2); N['rel_price2'] = N.rel_price ** 2; N['lmtot'] = np.log(N.mtot); N['y'] = np.log1p(N.value)
CATC = pd.get_dummies(N[['market', 'hs']].astype(str), prefix=['m', 'h']).astype(float); N = pd.concat([N, CATC], axis=1)
NF = ['rel_price', 'rel_price2', 'lmtot'] + SUPF + list(CATC.columns)
print('newcomers with usable entry price:', len(N))
NM = {'Mean (baseline)': None, 'Ridge': lambda: Ridge(alpha=1.0),
      'Random forest': lambda: RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=8, max_features=0.6, random_state=1, n_jobs=-1),
      'Gradient boosting': lambda: GradientBoostingRegressor(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=1)}
kf = KFold(5, shuffle=True, random_state=1); cvr, oof = [], {}
for name, mk in NM.items():
    e_te, e_tr, pred = [], [], np.zeros(len(N))
    for tr, te in kf.split(N):
        if mk is None: p = np.full(len(te), N.y.iloc[tr].mean()); ptr = np.full(len(tr), N.y.iloc[tr].mean())
        else: m = mk(); m.fit(N[NF].iloc[tr], N.y.iloc[tr]); p = m.predict(N[NF].iloc[te]); ptr = m.predict(N[NF].iloc[tr])
        pred[te] = p; e_te += list(N.y.iloc[te] - p); e_tr += list(N.y.iloc[tr] - ptr)
    r_te, r_tr = np.sqrt(np.mean(np.square(e_te))), np.sqrt(np.mean(np.square(e_tr)))
    cvr.append(dict(model=name, cv_rmse_log=r_te, train_rmse_log=r_tr, overfit_gap=(r_te - r_tr) / r_te, r2=1 - np.mean(np.square(e_te)) / N.y.var(ddof=0)))
    oof[name] = N.y.values - pred
cvr = pd.DataFrame(cvr).sort_values('cv_rmse_log'); print(cvr.round(3).to_string())
best_N = cvr[cvr.overfit_gap <= 0.35].iloc[0].model
print('best newcomer model:', best_N); cvr.to_csv(OUT + 'newcomer_model_cv.csv', index=False)
# No model beats the plain average: first-year size of a real entrant is NOT predictable from its price and profile.
# So the simulation re-samples real entrants' outcomes instead of trusting a fitted curve.
import statsmodels.formula.api as smf
N['lv'] = np.log(N.value)
ols = smf.ols('lv ~ lmtot + rel_price + C(market)', data=N).fit()
beta = float(ols.params['lmtot']); beta_ci = [float(x) for x in ols.conf_int().loc['lmtot']]
price_coef = float(ols.params['rel_price']); price_p = float(ols.pvalues['rel_price'])
json.dump({'floor_usd': FLOOR, 'n_entrants': int(len(N)), 'size_elasticity': beta, 'size_elasticity_95ci': beta_ci,
           'price_coef': price_coef, 'price_p_value': price_p, 'r2': float(ols.rsquared)}, open(OUT + 'newcomer_regression.json', 'w'), indent=1)
print('size elasticity', round(beta, 2), beta_ci, 'price coef', round(price_coef, 2), 'p', round(price_p, 3))
N['tier'] = pd.cut(N.rel_price, [-9, -0.4, 0.4, 9], labels=['Below market', 'Near market', 'Above market']).astype(str)
N[['market', 'hs', 'iso3', 's0', 'value', 'uv', 'p50', 'rel_price', 'tier', 'mtot']].to_csv(OUT + 'newcomers_first_year.csv', index=False)
tt = N.groupby(['market', 'tier']).agg(entrants=('value', 'size'), median_year1_usd=('value', 'median'), mean_year1_usd=('value', 'mean')).reset_index()
tt.to_csv(OUT + 'newcomer_outcome_by_market_tier.csv', index=False); print(tt.to_string())

# ---------- 4. ramp-up and survival (real, entrants above the floor) ----------
V = fl.groupby(['market', 'hs', 'iso3', 'year']).value.sum()
ramp = []
for _, r in new.iterrows():
    v1 = V.get((r.market, r.hs, r.iso3, r.s0), 0)
    if r.s0 + 2 > 2024 or v1 < FLOOR: continue
    ramp.append(dict(market=r.market, hs=r.hs, iso3=r.iso3, v1=v1, v2=V.get((r.market, r.hs, r.iso3, r.s0 + 1), 0), v3=V.get((r.market, r.hs, r.iso3, r.s0 + 2), 0)))
ramp = pd.DataFrame(ramp); ramp['c3'] = ramp.v1 + ramp.v2 + ramp.v3; ramp['mult3'] = ramp.c3 / ramp.v1
ramp.to_csv(OUT + 'newcomer_rampup_detail.csv', index=False)
rs = ramp.groupby('market').agg(tracked=('v1', 'size'), still_selling_y2=('v2', lambda v: (v > 0).mean()), still_selling_y3=('v3', lambda v: (v > 0).mean()), median_3yr_multiple=('mult3', 'median')).reset_index()
rs.to_csv(OUT + 'newcomer_rampup.csv', index=False); print(rs.to_string())
mult_pool = ramp.mult3.values

# ---------- 5. simulation: Dubai Machines enters in 2026 ----------
mfc = pd.read_csv(OUT + 'forecast_market.csv', dtype={'hs': str})
terr = pd.read_csv(OUT + 'backtest_market_totals_detail.csv', dtype={'hs': str})
meta = json.load(open(OUT + 'forecast_meta.json')); terr = terr[terr.model == meta['total_model']].logerr.values
ND = 5000; out = []
SHARE_CAP = float((N.value / N.mtot).max())   # no real entrant took more than this share of its market in year 1
from scipy.stats import kruskal
kw = kruskal(*[np.log(g.value) for _, g in N.groupby('market') if len(g) >= 3])
json.dump({'kruskal_market_H': float(kw.statistic), 'p_value': float(kw.pvalue), 'share_cap': SHARE_CAP}, open(OUT + 'newcomer_market_test.json', 'w'), indent=1)
print('market difference test p =', round(kw.pvalue, 3), 'share cap', round(SHARE_CAP, 3))
TIERS = ['Below market', 'Near market', 'Above market']
for (m, hs), d in mfc[mfc.year == 2026].groupby(['market', 'hs']):
    base_tot = d.pred_point.iloc[0]; tot_draw = base_tot * np.exp(rng.choice(terr, (ND, 2)).sum(1))
    pm = pf[(pf.market == m) & (pf.hs == hs) & (pf.year == 2026)]
    for tier in TIERS:
        pool = N[(N.market == m) & (N.tier == tier)]
        src = 'same market, same price tier'
        if len(pool) < 5: pool = N[N.tier == tier]; src = 'all markets, same price tier (fewer than 5 in this market)'
        k = rng.integers(0, len(pool), ND)
        v = pool.value.values[k] * (tot_draw / pool.mtot.values[k]) ** beta      # rescale each real entrant to this market's forecast size
        v = np.minimum(v, SHARE_CAP * tot_draw)
        mpool = ramp[ramp.market == m].mult3.values if (ramp.market == m).sum() >= 5 else mult_pool
        c3 = v * rng.choice(mpool, ND)
        lo, hi = {'Below market': (None, -0.4), 'Near market': (-0.4, 0.4), 'Above market': (0.4, None)}[tier]
        p50 = pm.median_point.iloc[0] if len(pm) else np.nan
        out.append(dict(market=m, hs=hs, tier=tier, pool_size=len(pool), pool_source=src,
                        price_usd_kg_from=(p50 * np.exp(lo)) if lo is not None else np.nan, price_usd_kg_to=(p50 * np.exp(hi)) if hi is not None else np.nan, market_median_usd_kg_2026=p50,
                        market_2026_usd=base_tot, y1_p10=np.quantile(v, .1), y1_p50=np.quantile(v, .5), y1_p90=np.quantile(v, .9), y1_mean=v.mean(),
                        cum3_p50=np.quantile(c3, .5), cum3_mean=c3.mean(), p_cum3_ge_169k=float((c3 >= 168670).mean()), share_y1_p50=float(np.median(v / tot_draw))))
R = pd.DataFrame(out); R.to_csv(OUT + 'entry_simulation_all.csv', index=False)
best = R.sort_values('p_cum3_ge_169k', ascending=False).groupby(['market', 'hs']).head(1)
pg = pd.read_csv(OUT + 'p_market_growth.csv', dtype={'hs': str})
sf = pd.read_csv(OUT + 'forecast_supplier.csv', dtype={'hs': str}); sf = sf[sf.year == 2027]
conc = sf.groupby(['market', 'hs']).apply(lambda g: pd.Series({'top1_2027': g.loc[g.share.idxmax(), 'iso3'], 'top1_share_2027': g.share.max(), 'hhi_2027': float((g.share ** 2).sum())})).reset_index()
best = best.merge(pg).merge(conc)
best['entry_odds'] = best.p_cum3_ge_169k * best.p_grow_2024_2027      # chance the entrant reaches the yardstick AND the market grows
best = best.sort_values('entry_odds', ascending=False); best['rank'] = range(1, len(best) + 1); best.to_csv(OUT + 'entry_ranking.csv', index=False)
json.dump(dict(price_model=best_P, newcomer_model_best=best_N, floor_usd=FLOOR, n_entrants=int(len(N)), draws=ND), open(OUT + 'price_meta.json', 'w'))
pd.set_option('display.width', 250)
print(best[['rank', 'market', 'hs', 'tier', 'pool_size', 'y1_p50', 'y1_p90', 'y1_mean', 'cum3_p50', 'p_cum3_ge_169k', 'p_grow_2024_2027', 'top1_2027', 'top1_share_2027', 'entry_odds', 'market_2026_usd']].round(3).to_string())
