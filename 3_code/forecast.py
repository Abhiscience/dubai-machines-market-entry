"""Predicted inventory model (real data only: UN Comtrade imports by supplier country, 2019-2024; World Bank supplier data).

Two-level ("top-down") design, because one log-value model under-predicted market totals and handled the many zeros badly:
  A. Market total per market x product group: 4 time-series models, rolling-origin backtest 2021-2024, best by median abs % error.
  B. Each supplier's SHARE of that market: 6 models, backtest on 2023 and 2024 (train on earlier years only), best by mean abs error.
  Supplier forecast = predicted total x predicted share (shares re-normalised to 100%).
Uncertainty: 1,000 paths that re-sample the models' own backtest errors (no judgement inputs).
Then ABC-XYZ on actual 2019-2024 and on predicted 2025-2027 inventory.
"""
import json, os, numpy as np, pandas as pd, warnings
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
IN = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/out/'
OUT = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds3/out/'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
NB = 1000

fl = pd.read_csv(IN + 'clean_flows.csv', dtype={'hs': str})
mt = pd.read_csv(IN + 'model_table.csv', dtype={'hs': str})
SUPF = ['log_distance', 'sup_log_gdp', 'sup_log_gdppc', 'sup_lpi', 'gcc_pair', 'is_china', 'is_uae']
sup = mt.groupby(['market', 'iso3'])[SUPF].first().reset_index()

# ---------- panel ----------
first_year = fl.groupby(['market', 'hs']).year.min()
keys = fl[['market', 'hs', 'iso3']].drop_duplicates()
P = pd.DataFrame([(k.market, k.hs, k.iso3, y) for _, k in keys.iterrows() for y in range(first_year[(k.market, k.hs)], 2025)], columns=['market', 'hs', 'iso3', 'year'])
agg = fl.groupby(['market', 'hs', 'iso3', 'year']).agg(value=('value', 'sum'), luv=('luv', 'median')).reset_index()
P = P.merge(agg, how='left').merge(sup, how='left')
P['value'] = P.value.fillna(0)
for c in SUPF: P[c] = P[c].fillna(P[c].median())
tot = P.groupby(['market', 'hs', 'year']).value.sum().rename('mtot').reset_index()
P = P.merge(tot)
P['share'] = P.value / P.mtot
med_luv = P.groupby(['market', 'hs', 'year']).luv.transform('median')
P['rel_price'] = (P.luv - med_luv).fillna(0)          # log price relative to the market median that year
P = P.sort_values(['market', 'hs', 'iso3', 'year']).reset_index(drop=True)

# ================= A. market totals =================
T = tot.copy()
def fc_total(hist, method, h=1):
    y = np.log(hist.values); n = len(y)
    if method == 'Naive (last year)' or n < 2: return np.exp(y[-1])
    if method == 'Mean of last 3 years': return np.exp(y[-3:].mean())
    b = np.polyfit(np.arange(n), y, 1)
    trend = np.exp(np.polyval(b, n - 1 + h))
    if method == 'Log-linear trend': return trend
    if method == 'Damped trend (half)': return np.exp(0.5 * y[-1] + 0.5 * np.log(trend))
TM = ['Naive (last year)', 'Mean of last 3 years', 'Log-linear trend', 'Damped trend (half)']
te = []
for (m, hs), g in T.groupby(['market', 'hs']):
    g = g.set_index('year').mtot
    for t in g.index:
        if (g.index < t).sum() < 2: continue
        for meth in TM:
            p = fc_total(g[g.index < t], meth)
            te.append(dict(market=m, hs=hs, year=t, model=meth, actual=g[t], pred=p, ape=abs(p - g[t]) / g[t], logerr=np.log(g[t] / p)))
te = pd.DataFrame(te)
tsum = te.groupby('model').agg(median_ape=('ape', 'median'), mean_ape=('ape', 'mean'), n=('ape', 'size')).reset_index().sort_values('median_ape')
best_T = tsum.iloc[0].model
print(tsum.round(3).to_string(), '\nselected total model:', best_T)
te.to_csv(OUT + 'backtest_market_totals_detail.csv', index=False); tsum.to_csv(OUT + 'backtest_market_totals.csv', index=False)
tot_err = te[te.model == best_T].logerr.values

# ================= B. supplier shares =================
def feats(D):
    D = D.sort_values(['market', 'hs', 'iso3', 'year']).copy(); g = D.groupby(['market', 'hs', 'iso3'])
    D['s1'] = g.share.shift(1); D['s2'] = g.share.shift(2).fillna(D.s1); D['s3'] = g.share.shift(3).fillna(D.s2)
    D['sm3'] = D[['s1', 's2', 's3']].mean(axis=1)
    D['act3'] = sum((g.value.shift(k).fillna(0) > 0).astype(int) for k in (1, 2, 3))
    D['rp1'] = g.rel_price.shift(1).fillna(0)
    mg = D.groupby(['market', 'hs', 'year']).mtot.first(); mg = np.log(mg / mg.groupby(level=[0, 1]).shift(1)).groupby(level=[0, 1]).shift(1)
    D = D.drop(columns=['mgrow1'], errors='ignore').merge(mg.rename('mgrow1').reset_index(), how='left'); D['mgrow1'] = D.mgrow1.fillna(0)
    return D
P = feats(P)
CAT = pd.get_dummies(P[['market', 'hs']].astype(str), prefix=['m', 'h']).astype(float); P = pd.concat([P, CAT], axis=1)
FEAT = ['s1', 's2', 's3', 'sm3', 'act3', 'rp1', 'mgrow1'] + SUPF + list(CAT.columns)
SM = {'Naive (last share)': None, 'Mean of last 3 shares': None, 'Ridge': lambda: Ridge(alpha=1.0),
      'Random forest': lambda: RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=5, max_features=0.5, random_state=1, n_jobs=-1),
      'Gradient boosting': lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=1),
      'XGBoost': lambda: XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=1, n_jobs=4)}
def norm(df, col):
    df[col] = df[col].clip(lower=0); s = df.groupby(['market', 'hs'])[col].transform('sum'); df[col] = np.where(s > 0, df[col] / s, 0); return df
sb, sres = [], {k: [] for k in SM}
for t in [2023, 2024]:
    tr = P[(P.year < t) & P.s1.notna()]; ts = P[(P.year == t) & P.s1.notna()].copy()
    for name, mk in SM.items():
        if name.startswith('Naive'): p, ptr = ts.s1.values, tr.s1.values
        elif name.startswith('Mean'): p, ptr = ts.sm3.values, tr.sm3.values
        else:
            m = mk(); m.fit(tr[FEAT], tr.share); p = m.predict(ts[FEAT]); ptr = m.predict(tr[FEAT])
        ts['p'] = p; ts = norm(ts, 'p')
        e = ts.share - ts.p; sres[name] += list(zip(ts.act3.values > 0, e.values))
        top = ts.groupby(['market', 'hs']).apply(lambda g: g.loc[g.p.idxmax(), 'iso3'] == g.loc[g.share.idxmax(), 'iso3']).mean()
        top3 = ts.groupby(['market', 'hs']).apply(lambda g: len(set(g.nlargest(3, 'p').iso3) & set(g.nlargest(3, 'share').iso3)) / 3).mean()
        sb.append(dict(model=name, year=t, mae_pts=100 * np.mean(abs(e)), wmae_pts=100 * np.average(abs(e), weights=ts.share + 1e-9),
                       train_mae_pts=100 * np.mean(abs(tr.share - ptr)), top1_hit=top, top3_overlap=top3, n=len(ts)))
sb = pd.DataFrame(sb)
ssum = sb.groupby('model')[['mae_pts', 'wmae_pts', 'train_mae_pts', 'top1_hit', 'top3_overlap']].mean().reset_index()
ssum['overfit_gap'] = (ssum.mae_pts - ssum.train_mae_pts) / ssum.mae_pts
ssum = ssum.sort_values('wmae_pts')
best_S = ssum[ssum.overfit_gap <= 0.35].iloc[0].model
print(ssum.round(3).to_string(), '\nselected share model:', best_S)
sb.to_csv(OUT + 'backtest_shares_by_year.csv', index=False); ssum.to_csv(OUT + 'backtest_shares.csv', index=False)

final = SM[best_S]() if SM[best_S] else None
if final is not None:
    trn = P[P.s1.notna()]; final.fit(trn[FEAT], trn.share)
    if hasattr(final, 'feature_importances_'):
        pd.Series(final.feature_importances_, index=FEAT).sort_values(ascending=False).to_csv(OUT + 'share_model_importance.csv', header=['importance'])
r = pd.DataFrame(sres[best_S], columns=['active', 'e']); pool = {True: r[r.active].e.values, False: r[~r.active].e.values}

# ---------- forecast 2025-2027 ----------
BASE = ['market', 'hs', 'iso3', 'year', 'value', 'luv', 'mtot', 'share', 'rel_price'] + SUPF
def run(noise):
    D = P[BASE].copy(); tots = {}
    for h, y in enumerate([2025, 2026, 2027], start=1):
        last = D[D.year == y - 1]
        nx = last[['market', 'hs', 'iso3'] + SUPF].assign(year=y, value=np.nan, luv=np.nan, mtot=np.nan, share=np.nan, rel_price=0.0)
        X = feats(pd.concat([D, nx], ignore_index=True)); X = pd.concat([X, pd.get_dummies(X[['market', 'hs']].astype(str), prefix=['m', 'h']).astype(float).reindex(columns=CAT.columns, fill_value=0)], axis=1)
        row = X[X.year == y].copy()
        if final is None: row['p'] = row.s1 if best_S.startswith('Naive') else row.sm3
        else: row['p'] = final.predict(row[FEAT])
        if noise: row['p'] = row.p + np.array([rng.choice(pool[a > 0]) for a in row.act3])
        row = norm(row, 'p')
        for (m, hs), g in D[D.year <= y - 1].groupby(['market', 'hs']):
            hist = g.groupby('year').mtot.first()
            base_t = fc_total(hist, best_T)
            tots[(m, hs, y)] = base_t * (np.exp(rng.choice(tot_err)) if noise else 1.0)
        row['mtot'] = [tots[(a, b, y)] for a, b in zip(row.market, row.hs)]
        row['share'] = row.p; row['value'] = row.share * row.mtot
        D = pd.concat([D, row[BASE]], ignore_index=True)
    return D[D.year >= 2025]
point = run(False).rename(columns={'value': 'pred_point'})[['market', 'hs', 'iso3', 'year', 'pred_point', 'share']]
sims = []
for b in range(NB):
    s = run(True)[['market', 'hs', 'iso3', 'year', 'value']]; s['b'] = b; sims.append(s)
    if b % 200 == 0: print('path', b, flush=True)
S = pd.concat(sims)
qs = lambda x: pd.Series({'p05': x.quantile(.05), 'p50': x.quantile(.5), 'p95': x.quantile(.95)})
supq = S.groupby(['market', 'hs', 'iso3', 'year']).value.apply(qs).unstack().reset_index()
sup_fc = point.merge(supq); sup_fc.to_csv(OUT + 'forecast_supplier.csv', index=False)
mtq = S.groupby(['market', 'hs', 'year', 'b']).value.sum().groupby(['market', 'hs', 'year']).apply(qs).unstack().reset_index()
mk_fc = point.groupby(['market', 'hs', 'year']).pred_point.sum().reset_index().merge(mtq); mk_fc.to_csv(OUT + 'forecast_market.csv', index=False)
tot.rename(columns={'mtot': 'actual'}).to_csv(OUT + 'actual_market.csv', index=False)
last24 = tot[tot.year == 2024].set_index(['market', 'hs']).mtot
g27 = S[S.year == 2027].groupby(['market', 'hs', 'b']).value.sum().reset_index()
g27['grow'] = [v > last24[(m, h)] for m, h, v in zip(g27.market, g27.hs, g27.value)]
g27.groupby(['market', 'hs']).grow.mean().rename('p_grow_2024_2027').reset_index().to_csv(OUT + 'p_market_growth.csv', index=False)

# ---------- ABC-XYZ actual vs predicted ----------
def abcxyz(W):
    t = W.sum(axis=1); o = t.sort_values(ascending=False); prev = (o.cumsum() / o.sum()).shift(fill_value=0)
    abc = pd.Series(np.where(prev < .8, 'A', np.where(prev < .95, 'B', 'C')), index=o.index).reindex(W.index)
    cv = W.std(axis=1, ddof=0) / W.mean(axis=1).replace(0, np.nan)
    xyz = pd.Series(np.where(cv <= .5, 'X', np.where(cv <= 1.0, 'Y', 'Z')), index=W.index)
    return abc, xyz, t, cv
wa = P.pivot_table(index=['market', 'hs', 'iso3'], columns='year', values='value', fill_value=0)
wp = sup_fc.pivot_table(index=['market', 'hs', 'iso3'], columns='year', values='pred_point', fill_value=0)
# predicted XYZ uses the real spread of the simulated paths: CV of 2022-2024 actuals + 2025-2027 path, median over paths
act3 = P[P.year >= 2022].pivot_table(index=['market', 'hs', 'iso3'], columns='year', values='value', fill_value=0)
SW = S.pivot_table(index=['market', 'hs', 'iso3', 'b'], columns='year', values='value', fill_value=0)
SW = SW.join(act3, on=['market', 'hs', 'iso3'])
yy = [c for c in SW.columns]
cvb = SW[yy].std(axis=1, ddof=0) / SW[yy].mean(axis=1).replace(0, np.nan)
path_cv = cvb.groupby(level=[0, 1, 2]).median()
rows = []
for (m, hs), A in wa.groupby(level=[0, 1]):
    A = A.droplevel([0, 1]); A = A[[c for c in A.columns if A[c].sum() > 0]]; Pp = wp.loc[(m, hs)]
    a1, a2, at, acv = abcxyz(A); p1, p2, pt, pcv = abcxyz(Pp)
    pcv = path_cv.loc[(m, hs)].reindex(Pp.index) if (m, hs) in path_cv.index.droplevel(2) else pcv
    p2 = pd.Series(np.where(pcv <= .5, 'X', np.where(pcv <= 1.0, 'Y', 'Z')), index=Pp.index)
    for s in A.index:
        rows.append(dict(market=m, hs=hs, iso3=s, actual_value=at[s], actual_share=at[s] / at.sum(), actual_class=a1[s] + a2[s], actual_cv=acv[s],
                         pred_value=pt.get(s, 0), pred_share=pt.get(s, 0) / pt.sum(), pred_class=p1.get(s, 'C') + p2.get(s, 'Z'), pred_cv=pcv.get(s, np.nan)))
ax = pd.DataFrame(rows); ax['share_change_pts'] = 100 * (ax.pred_share - ax.actual_share)
ax.to_csv(OUT + 'abc_xyz_actual_vs_predicted.csv', index=False)
json.dump(dict(total_model=best_T, share_model=best_S, n_panel=int(len(P)), n_paths=NB), open(OUT + 'forecast_meta.json', 'w'))
A = tot.pivot_table(index=['market', 'hs'], columns='year', values='mtot') / 1e6
F = mk_fc.pivot_table(index=['market', 'hs'], columns='year', values=['pred_point', 'p05', 'p95']) / 1e6
print(pd.concat([A[[2022, 2023, 2024]], F['pred_point'], F['p05'][2027].rename('p05_27'), F['p95'][2027].rename('p95_27')], axis=1).round(1).to_string())
