"""Vendor-inventory model for Dubai Machines (data-scientist workflow, steps 1-12).

Question: which supplier ("vendor") countries win import sales of Dubai Machines' product groups in
Saudi Arabia, Qatar, Kenya and Tanzania, what drives that (PESTEL / CAGE / Porter factors, price tier),
and where a UAE-based vendor should position.

Data (all real; downloaded 31 Oct 2026):
  raw/comtrade.csv   UN Comtrade public API: imports, reporter x partner x HS6 x year, 2019-2024
  raw/partners.csv   UN Comtrade partner reference (code -> ISO3, name)
  raw/wb.csv         World Bank WDI: GDP, GDP per capita (latest <=2023), LPI (latest 2018/2022)
  raw/centroids.csv  country centroids (github.com/gavinr/world-countries-centroids)
  raw/m49.csv        ISO/M49 regions (github.com/lukes/ISO-3166-Countries-with-Regional-Codes)
  ../work/records2.json  MANATEX market-study scores per product x market (PESTEL/CAGE proxies)
Target Y = log(1 + import value, USD) for one supplier -> one market, one product group, one year.
"""
import json, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from math import radians, sin, cos, asin, sqrt
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds2/'
R, OUT = B + 'raw/', B + 'out/'
os.makedirs(OUT, exist_ok=True)
RS = 42
MKT = {682: 'SAU', 634: 'QAT', 404: 'KEN', 834: 'TZA'}
MKTNAME = {'SAU': 'Saudi Arabia', 'QAT': 'Qatar', 'KEN': 'Kenya', 'TZA': 'Tanzania'}
HSNAME = {'901060': 'Projector screens', '852862': 'Projectors', '852859': 'Displays & signage',
          '847290': 'Office machines', '847982': 'Industrial shredders'}
HS2P = {'901060': ['P6'], '852862': ['P5'], '852859': ['P1', 'P2'], '847290': ['P3', 'P4'], '847982': ['P7', 'P8']}
GCC = {'SAU', 'ARE', 'QAT', 'KWT', 'BHR', 'OMN'}
EAC = {'KEN', 'TZA', 'UGA', 'RWA', 'BDI', 'SSD', 'COD', 'SOM'}
ARAB = set('DZA BHR COM DJI EGY IRQ JOR KWT LBN LBY MRT MAR OMN PSE QAT SAU SOM SDN SYR TUN ARE YEM'.split())
log = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.append(s)

def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(radians, [la1, lo1, la2, lo2])
    return 6371 * 2 * asin(sqrt(sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2))

# ---------------- Step 2/3: load and audit ----------------
ct = pd.read_csv(R + 'comtrade.csv', dtype={'hs': str})
wb = pd.read_csv(R + 'wb.csv'); wb['gdp_usd'] = wb.gdp_musd * 1e6
cen = pd.read_csv(R + 'centroids.csv', keep_default_na=False)
m49 = pd.read_csv(R + 'm49.csv', keep_default_na=False)
audit = {'raw_rows': len(ct), 'raw_cols': ct.shape[1], 'years': sorted(ct.year.unique().tolist()),
         'duplicates': int(ct.duplicated(['market', 'hs', 'year', 'iso3']).sum()), 'missing': ct.isna().sum().to_dict()}
ct = ct.drop_duplicates(['market', 'hs', 'year', 'iso3'])
ct['iso3'] = ct.iso3.replace({'S19': 'TWN'})   # Comtrade 'Other Asia, nes' = Taiwan in practice
world = ct[ct.iso3 == 'WLD'][['market', 'hs', 'year', 'value']].rename(columns={'value': 'world_value'})
fl = ct[ct.iso3 != 'WLD'].copy()
agg_mask = fl.iso3.isin(['E19', '_X', 'SGS', 'VAT']) | (fl.iso3 == fl.market)
audit['partner_aggregate_or_reimport_rows_dropped'] = int(agg_mask.sum())
fl = fl[~agg_mask]
audit['zero_or_negative_value_rows_dropped'] = int((fl.value <= 0).sum())
fl = fl[fl.value > 0]
fl['kg'] = fl.netwgt.where(fl.netwgt > 0)
fl['uv'] = fl.value / fl.kg
audit['rows_missing_weight'] = int(fl.kg.isna().sum())
# outliers in unit value: winsorise log uv at 1st/99th pct within hs
fl['luv'] = np.log(fl.uv)
lo = fl.groupby('hs').luv.transform(lambda s: s.quantile(.01)); hi = fl.groupby('hs').luv.transform(lambda s: s.quantile(.99))
audit['uv_outliers_capped'] = int(((fl.luv < lo) | (fl.luv > hi)).sum())
fl['luv'] = fl.luv.clip(lo, hi)
audit['clean_rows'] = len(fl); audit['suppliers'] = int(fl.iso3.nunique())
audit['coverage'] = fl.groupby(['market', 'hs']).year.nunique().unstack().fillna(0).astype(int).to_dict()
audit['reported_share'] = float(fl.reported.mean())
fl.to_csv(OUT + 'clean_flows.csv', index=False)

# ---------------- Inventory view: ABC (value) x XYZ (year-to-year variability) ----------------
yrs_by = fl.groupby(['market', 'hs']).year.apply(lambda s: sorted(s.unique())).to_dict()
inv = []
for (m, h), g in fl.groupby(['market', 'hs']):
    tot = g.groupby('iso3').value.sum().sort_values(ascending=False)
    cum = tot.cumsum() / tot.sum(); prev = cum.shift(fill_value=0)
    years = yrs_by[(m, h)]
    for iso, v in tot.items():
        ser = g[g.iso3 == iso].groupby('year').value.sum().reindex(years, fill_value=0)
        cv = ser.std(ddof=0) / ser.mean() if ser.mean() > 0 else np.nan
        inv.append(dict(market=m, hs=h, iso3=iso, value=v, share=v / tot.sum(), cum=cum[iso],
                        ABC='A' if prev[iso] < .8 else ('B' if prev[iso] < .95 else 'C'), cv=cv, years=len(years),
                        active_years=int((ser > 0).sum()), uv_med=float(np.exp(g[g.iso3 == iso].luv.median()))))
inv = pd.DataFrame(inv)
inv['XYZ'] = np.where(inv.cv <= 0.5, 'X', np.where(inv.cv <= 1.0, 'Y', 'Z'))
inv['class'] = inv.ABC + inv.XYZ
inv.to_csv(OUT + 'inventory_abc_xyz.csv', index=False)

# ---------------- Porter / market structure per market x product ----------------
ms = []
for (m, h), g in fl.groupby(['market', 'hs']):
    sh = g.groupby('iso3').value.sum(); sh = sh / sh.sum()
    yv = g.groupby('year').value.sum()
    y0, y1 = yv.index.min(), yv.index.max()
    cagr = (yv[y1] / yv[y0]) ** (1 / (y1 - y0)) - 1 if y1 > y0 and yv[y0] > 0 else np.nan
    w = g.dropna(subset=['luv'])
    q = np.exp(np.percentile(w.luv, [25, 50, 75])) if len(w) else [np.nan] * 3
    ms.append(dict(market=m, hs=h, total_value=g.value.sum(), avg_annual=yv.mean(), cv_market=yv.std(ddof=0) / yv.mean(),
                   cagr=cagr, hhi=float((sh ** 2).sum()), n_suppliers=int(sh.size), top1=sh.idxmax(), top1_share=float(sh.max()),
                   china_share=float(sh.get('CHN', 0)), uae_share=float(sh.get('ARE', 0)),
                   uv_p25=q[0], uv_med=q[1], uv_p75=q[2], uv_spread=(q[2] - q[0]) / q[1] if q[1] else np.nan,
                   first_year=int(y0), last_year=int(y1)))
ms = pd.DataFrame(ms)
ms.to_csv(OUT + 'market_structure.csv', index=False)

# price tiers: tercile of log unit value within hs (all markets pooled); value share & growth by tier
fl['tier'] = fl.groupby('hs').luv.transform(lambda s: pd.qcut(s, 3, labels=['Budget', 'Mid', 'Premium']) if s.notna().sum() > 5 else np.nan)
tier = fl.dropna(subset=['tier']).groupby(['market', 'hs', 'tier'], observed=True).value.sum().reset_index()
tier['share'] = tier.value / tier.groupby(['market', 'hs']).value.transform('sum')
def tgrowth(g):
    ys = sorted(g.year.unique()); early, late = ys[:2], ys[-2:]
    e = g[g.year.isin(early)].groupby('tier', observed=True).value.sum() / len(early)
    l = g[g.year.isin(late)].groupby('tier', observed=True).value.sum() / len(late)
    return (l / e - 1)
tg = fl.dropna(subset=['tier']).groupby(['market', 'hs']).apply(tgrowth)
tg = tg.stack().reset_index() if isinstance(tg, pd.DataFrame) else tg.reset_index()
tg.columns = ['market', 'hs', 'tier', 'growth']
tier = tier.merge(tg, on=['market', 'hs', 'tier'], how='left')
tier.to_csv(OUT + 'price_tiers.csv', index=False)

# ---------------- Feature build (PESTEL / CAGE / Porter) ----------------
c2 = cen.merge(m49[['alpha-2', 'alpha-3', 'region', 'sub-region']], left_on='ISO', right_on='alpha-2', how='left')
c2 = c2.dropna(subset=['alpha-3']).drop_duplicates('alpha-3').set_index('alpha-3')
reg = m49.set_index('alpha-3')['sub-region'].to_dict()
wbi = wb.set_index('iso3')
rec = json.load(open(B + '../work/records2.json'))
CN = {'Saudi Arabia': 'SAU', 'Qatar': 'QAT', 'Kenya': 'KEN', 'Tanzania': 'TZA'}
mk = {}
FEATS_M = {'S6 Political and Economic Index': 'mkt_political_economic', 'S4 Income level (GDP)': 'mkt_income',
           'S5 Cultural Index': 'mkt_cultural', 'S4 Regulatory Friction Score': 'mkt_regulatory',
           'S4 Ease of Doing business': 'mkt_ease_business', 'S4 Market Entry Friction': 'mkt_entry_friction',
           'S4 Existing Demand': 'mkt_existing_demand', 'S7 Trade Agreements': 'mkt_trade_agreements',
           'S4 Risk rating scale': 'mkt_risk', 'S4 Inflation rate, average consumer prices': 'mkt_inflation',
           'S2 Market Size': 'mkt_size_score'}
for k, r in rec.items():
    p, c = k.split('|'); pc = p.split()[0]
    for h, ps in HS2P.items():
        if pc in ps:
            mk.setdefault((CN[c], h), []).append({v: r[s] for s, v in FEATS_M.items()})
mk = {k: pd.DataFrame(v).mean().to_dict() for k, v in mk.items()}

df = fl.groupby(['market', 'hs', 'year', 'iso3'], as_index=False).agg(value=('value', 'sum'), luv=('luv', 'median'))
df['y'] = np.log1p(df.value)
def frow(r):
    s, mkt = r.iso3, r.market
    d = hav(c2.loc[s, 'latitude'], c2.loc[s, 'longitude'], c2.loc[mkt, 'latitude'], c2.loc[mkt, 'longitude']) if s in c2.index else np.nan
    o = dict(log_distance=np.log(d) if d and d > 0 else np.nan,
             sup_log_gdp=np.log(wbi.loc[s, 'gdp_usd']) if s in wbi.index and pd.notna(wbi.loc[s, 'gdp_usd']) else np.nan,
             sup_log_gdppc=np.log(wbi.loc[s, 'gdppc_usd']) if s in wbi.index and pd.notna(wbi.loc[s, 'gdppc_usd']) else np.nan,
             sup_lpi=wbi.loc[s, 'lpi'] if s in wbi.index else np.nan,
             gcc_pair=int(s in GCC and mkt in GCC), eac_pair=int(s in EAC and mkt in EAC),
             arab_pair=int(s in ARAB and mkt in ARAB), same_subregion=int(reg.get(s) == reg.get(mkt)),
             is_china=int(s == 'CHN'), is_uae=int(s == 'ARE'))
    o['gdppc_gap'] = abs(o['sup_log_gdppc'] - np.log(wbi.loc[mkt, 'gdppc_usd'])) if pd.notna(o['sup_log_gdppc']) else np.nan
    o.update(mk.get((mkt, r.hs), {}))
    return pd.Series(o)
df = pd.concat([df, df.apply(frow, axis=1)], axis=1)
df.to_csv(OUT + 'model_table.csv', index=False)

NUM = ['luv', 'log_distance', 'sup_log_gdp', 'sup_log_gdppc', 'sup_lpi', 'gdppc_gap', 'gcc_pair', 'eac_pair', 'arab_pair',
       'same_subregion', 'is_china', 'is_uae', 'year'] + list(FEATS_M.values())
CAT = ['hs', 'market']
# ---------------- Step 4: variable table ----------------
vt = [('y', 'Dependent Y', 'continuous', 'log(1+import value USD) of a supplier into a market, product group, year')]
desc = {'luv': 'log unit value (USD/kg): price positioning of that supplier (Porter: price competition)',
        'log_distance': 'CAGE geographic distance supplier to market (km, log)',
        'sup_log_gdp': 'supplier economy size (WDI, log)', 'sup_log_gdppc': 'supplier income / technology level (WDI, log)',
        'sup_lpi': 'supplier logistics performance (WDI LPI)', 'gdppc_gap': 'CAGE economic distance (|log GDP per capita gap|)',
        'gcc_pair': 'CAGE administrative: both in GCC customs union', 'eac_pair': 'CAGE administrative: both in East African Community',
        'arab_pair': 'CAGE cultural: both Arab League (language)', 'same_subregion': 'CAGE geographic: same UN sub-region',
        'is_china': 'Porter: dominant low-cost rival flag', 'is_uae': 'Dubai re-export / home-base flag', 'year': 'time trend',
        'hs': 'product group (categorical)', 'market': 'importing country (categorical)'}
for v in FEATS_M.values(): desc[v] = 'PESTEL proxy from MANATEX market study (' + v.replace('mkt_', '') + ')'
for v in NUM + CAT: vt.append((v, 'Independent X', 'categorical' if v in CAT else ('binary' if df[v].nunique() <= 2 else 'continuous'), desc[v]))
for v, why in [('value', 'leakage: Y is its log'), ('iso3', 'identifier'), ('kg / qty', 'leakage: volume x price = value')]:
    vt.append((v, 'Excluded', '-', why))
vt = pd.DataFrame(vt, columns=['Variable', 'Role', 'Type', 'Reason'])
vt.to_csv(OUT + 'variable_table.csv', index=False)

# ---------------- Step 5: correlation ----------------
cor = []
for v in NUM:
    s = df[[v, 'y']].dropna()
    if s[v].nunique() > 1:
        cor.append(dict(var=v, pearson=stats.pearsonr(s[v], s.y)[0], spearman=stats.spearmanr(s[v], s.y)[0], n=len(s)))
cor = pd.DataFrame(cor).assign(abs_s=lambda d: d.spearman.abs()).sort_values('abs_s', ascending=False).drop(columns='abs_s')
cor.to_csv(OUT + 'correlation.csv', index=False)
anova = {c: dict(zip(['F', 'p'], stats.f_oneway(*[g.y.values for _, g in df.groupby(c)]))) for c in CAT}
hm = df[NUM + ['y']].corr(method='spearman')
plt.figure(figsize=(12, 10)); sns.heatmap(hm, cmap='RdBu_r', center=0, annot=False); plt.tight_layout(); plt.savefig(OUT + 'heatmap.png', dpi=110); plt.close()
hm.round(3).to_csv(OUT + 'heatmap_matrix.csv')
Xv = df[NUM].dropna(); Xv = Xv.loc[:, Xv.std() > 0]
Xv = (Xv - Xv.mean()) / Xv.std()
Xv.insert(0, 'const', 1.0)
vif = pd.DataFrame({'var': Xv.columns[1:], 'VIF': [variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1])]}).sort_values('VIF', ascending=False)
vif.to_csv(OUT + 'vif.csv', index=False)

# ---------------- Step 6/7: preprocess + split ----------------
# Drop market-level MANATEX features whose VIF is extreme (they are constant within market x product)
keep_num = [v for v in NUM if v in vif['var'].values and vif.set_index('var').VIF.get(v, 0) < 10] + ['luv', 'year']
keep_num = list(dict.fromkeys(keep_num))
X = df[keep_num + CAT]; y = df.y
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS)
pre = ColumnTransformer([('num', Pipeline([('imp', __import__('sklearn.impute', fromlist=['SimpleImputer']).SimpleImputer(strategy='median')), ('sc', StandardScaler())]), keep_num),
                         ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)])
models = {'Naive baseline (mean)': DummyRegressor(), 'Linear': LinearRegression(), 'Ridge': Ridge(alpha=1.0), 'Lasso': Lasso(alpha=0.01),
          'Decision Tree': DecisionTreeRegressor(max_depth=6, random_state=RS), 'Random Forest': RandomForestRegressor(400, min_samples_leaf=2, random_state=RS, n_jobs=-1),
          'Gradient Boosting': GradientBoostingRegressor(random_state=RS), 'XGBoost': XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=RS),
          'KNN': KNeighborsRegressor(10)}
kf = KFold(5, shuffle=True, random_state=RS)
def evaluate(name, est):
    p = Pipeline([('pre', pre), ('m', est)]).fit(Xtr, ytr)
    ptr, pte = p.predict(Xtr), p.predict(Xte)
    cv = -cross_val_score(Pipeline([('pre', pre), ('m', est)]), Xtr, ytr, cv=kf, scoring='neg_root_mean_squared_error')
    vte = np.expm1(yte); vpe = np.expm1(pte)
    return dict(model=name, train_rmse=mean_squared_error(ytr, ptr) ** .5, test_rmse=mean_squared_error(yte, pte) ** .5,
                mae=mean_absolute_error(yte, pte), mape_log=float(np.mean(np.abs((yte - pte) / yte))) , r2=r2_score(yte, pte),
                cv_rmse_mean=cv.mean(), cv_rmse_std=cv.std()), p
res, fitted = [], {}
for n, e in models.items():
    r, p = evaluate(n, e); res.append(r); fitted[n] = p
mt = pd.DataFrame(res)
# light tuning of top 2-3 (by CV RMSE, excluding baseline)
top = mt[mt.model != 'Naive baseline (mean)'].sort_values('cv_rmse_mean').model.head(3).tolist()
grids = {'Random Forest': {'m__min_samples_leaf': [5, 10, 20], 'm__max_features': [0.5, 1.0], 'm__max_depth': [8, 12]},
         'XGBoost': {'m__max_depth': [2, 3, 4], 'm__min_child_weight': [5, 10], 'm__reg_lambda': [1, 10]},
         'Gradient Boosting': {'m__max_depth': [2, 3, 4], 'm__n_estimators': [200, 400]},
         'Ridge': {'m__alpha': [0.1, 1, 10]}, 'Lasso': {'m__alpha': [0.001, 0.01, 0.1]}, 'Linear': {},
         'KNN': {'m__n_neighbors': [5, 10, 20]}, 'Decision Tree': {'m__max_depth': [4, 6, 8]}}
tuned = []
for n in top:
    gs = GridSearchCV(Pipeline([('pre', pre), ('m', models[n])]), grids.get(n, {}) or {'m__fit_intercept': [True]} if n == 'Linear' else grids[n], cv=kf, scoring='neg_root_mean_squared_error', n_jobs=-1).fit(Xtr, ytr)
    r, p = evaluate(n + ' (tuned)', gs.best_estimator_.named_steps['m']); r['params'] = json.dumps({k.replace('m__', ''): v for k, v in gs.best_params_.items()}); tuned.append(r); fitted[n + ' (tuned)'] = p
mt = pd.concat([mt, pd.DataFrame(tuned)], ignore_index=True)
mt['overfit_gap'] = (mt.test_rmse - mt.train_rmse) / mt.test_rmse
mt.to_csv(OUT + 'metrics.csv', index=False)

# ---------------- Step 10: select + diagnose ----------------
cand = mt[mt.model != 'Naive baseline (mean)'].copy()
cand['score'] = cand.cv_rmse_mean + cand.cv_rmse_std  # accuracy + stability
ok = cand[cand.overfit_gap <= 0.20]   # reject models whose test RMSE is >20% above train RMSE
best = (ok if len(ok) else cand).sort_values('score').iloc[0].model
bp = fitted[best]
names = list(bp.named_steps['pre'].get_feature_names_out())
pi = permutation_importance(bp, Xte, yte, n_repeats=20, random_state=RS, scoring='neg_root_mean_squared_error')
fi = pd.DataFrame({'feature': X.columns, 'importance': pi.importances_mean, 'std': pi.importances_std}).sort_values('importance', ascending=False)
fi.to_csv(OUT + 'feature_importance.csv', index=False)
lin = fitted.get('Ridge (tuned)', fitted['Ridge'])
coef = pd.DataFrame({'feature': lin.named_steps['pre'].get_feature_names_out(), 'coef': lin.named_steps['m'].coef_}).sort_values('coef', key=abs, ascending=False)
coef.to_csv(OUT + 'ridge_coefficients.csv', index=False)
pte = bp.predict(Xte)
diag = pd.DataFrame({'actual': yte.values, 'pred': pte, 'resid': yte.values - pte})
diag.to_csv(OUT + 'diagnostics.csv', index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(diag.pred, diag.actual, s=8, alpha=.5); ax[0].plot([diag.min().min(), diag.max().max()], [diag.min().min(), diag.max().max()], 'k--'); ax[0].set_xlabel('Predicted'); ax[0].set_ylabel('Actual'); ax[0].set_title('Actual vs predicted (test)')
ax[1].scatter(diag.pred, diag.resid, s=8, alpha=.5); ax[1].axhline(0, color='k', ls='--'); ax[1].set_xlabel('Predicted'); ax[1].set_ylabel('Residual'); ax[1].set_title('Residuals (test)')
plt.tight_layout(); plt.savefig(OUT + 'diagnostics.png', dpi=110); plt.close()

# ---------------- Step 11: retrain on all data; predict UAE-based vendor scenarios ----------------
final = Pipeline([('pre', pre), ('m', bp.named_steps['m'])]).fit(X, y)
oof = cross_val_predict(Pipeline([('pre', pre), ('m', bp.named_steps['m'])]), X, y, cv=kf)
rq = np.quantile(y - oof, [0.1, 0.9])
uae = df[df.iso3 == 'ARE'].iloc[0] if (df.iso3 == 'ARE').any() else None
scen = []
last = df.year.max()
for m in ['SAU', 'QAT', 'KEN', 'TZA']:
    for h in HSNAME:
        sub = df[(df.market == m) & (df.hs == h)]
        if sub.empty: continue
        base = frow(pd.Series({'iso3': 'ARE', 'market': m, 'hs': h}))
        q = np.percentile(sub.luv.dropna(), [20, 50, 80]) if sub.luv.notna().sum() >= 5 else [np.nan] * 3
        for tname, lv in zip(['Budget', 'Mid', 'Premium'], q):
            row = {**base.to_dict(), 'luv': lv, 'year': last, 'hs': h, 'market': m}
            pr = final.predict(pd.DataFrame([row])[X.columns])[0]
            scen.append(dict(market=m, hs=h, tier=tname, uv_usd_per_kg=float(np.exp(lv)), pred_log=pr,
                             pred_usd=float(np.expm1(pr)), lo_usd=float(np.expm1(pr + rq[0])), hi_usd=float(np.expm1(pr + rq[1]))))
scen = pd.DataFrame(scen)
scen.to_csv(OUT + 'scenarios_uae_vendor.csv', index=False)
assumed = {'supplier': 'United Arab Emirates (Dubai Machines exporting from Dubai)', 'year': int(last),
           'unit value tiers': '20th / 50th / 80th percentile of observed unit values in that market x product',
           'all other inputs': 'UAE actual WDI, LPI, distance, GCC/Arab League membership; MANATEX scores of that market'}
json.dump({'audit': audit, 'anova': anova, 'best_model': best, 'top_tuned': top, 'resid_q10_q90': rq.tolist(),
           'n_rows': len(df), 'train': len(Xtr), 'test': len(Xte), 'features_used': keep_num + CAT, 'assumed': assumed,
           'log': log}, open(OUT + 'summary.json', 'w'), indent=1, default=str)
print(json.dumps({'best': best, 'n': len(df), 'train': len(Xtr), 'test': len(Xte)}, default=str))
print(mt.round(3).to_string())
