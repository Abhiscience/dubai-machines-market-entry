"""Local supplier analysis, Saudi Arabia and Qatar (real data captured 1 Nov 2026).

Sources
- Live retail listings on Pricena (sa.pricena.com, qa.pricena.com), which aggregates the local sellers' own shops:
  Jarir, Amazon.sa, Noon, trendyol (Saudi Arabia); Noon, Jazp (Qatar). Captured with a browser: 2,000 projector-category
  and 1,200 shredder-category listings in Saudi Arabia, 1,600 and 19 in Qatar. Brand-level rows are kept here; the
  unbranded marketplace rows are kept as store-level counts and price percentiles (computed in the browser).
- UN Comtrade: Saudi Arabia's total exports (X) and re-exports (RX) of the same five customs codes, 2023-2024.
  Qatar reported no exports of these codes for 2022-2024.
Currencies: SAR 3.75 and QAR 3.64 per USD (both pegged).
"""
import numpy as np, pandas as pd, matplotlib, json
matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = '/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds4/'
import os; os.makedirs(B + 'out', exist_ok=True); os.makedirs(B + 'charts', exist_ok=True)
FX = {'SA': 3.75, 'QA': 3.64}
def load(f, country, product):
    d = pd.read_csv(B + 'raw/' + f, sep='|', header=None, names=['listing_id', 'seller', 'price_local', 'brand', 'product_name'])
    d['country'] = country; d['product'] = product; d['price_usd'] = d.price_local / FX[country]; return d
L = pd.concat([load('sa_projectors_branded.txt', 'SA', 'Projectors'), load('qa_projectors_branded.txt', 'QA', 'Projectors'),
               load('sa_shredders_branded_and_local.txt', 'SA', 'Paper shredders'), load('qa_shredders.txt', 'QA', 'Paper shredders')], ignore_index=True)
L['brand'] = L.brand.replace({'Nebula': 'Anker (Nebula)', 'Anker': 'Anker (Nebula)', 'Other': 'Unbranded / private label'})
# data-quality flags (real listings can carry wrong prices)
L['flag'] = ''
L.loc[L.product_name.str.contains('Filt|Slide Viewer', case=False), 'flag'] = 'accessory, not a projector'
rng = L.groupby('listing_id').price_usd.agg(['min', 'max'])
bad = rng[rng['max'] / rng['min'] > 5].index
L.loc[L.listing_id.isin(bad) & (L.price_usd == L.listing_id.map(rng['max'])), 'flag'] = 'price >5x the same item at another seller'
L.loc[(L.price_usd > 8000) & ~L.brand.isin(['BenQ', 'Epson', 'XGIMI', 'AWOL', 'Hisense', 'Formovie', 'Optoma', 'Anker (Nebula)', 'Aurzen']) & (L.flag == ''), 'flag'] = 'implausible price for brand'
L.loc[(L.brand == 'Aurzen'), 'flag'] = 'implausible price for brand'
bm = L[L.flag == ''].groupby(['country', 'brand']).price_usd.transform('median')
L.loc[(L.flag == '') & (L.price_usd > 10 * bm.reindex(L.index).fillna(np.inf)), 'flag'] = 'price >10x the brand median'
L.to_csv(B + 'out/local_listings_branded.csv', index=False)
C = L[L.flag == ''].copy()
print('rows', len(L), 'clean', len(C)); print(L[L.flag != ''][['country', 'seller', 'brand', 'price_local', 'flag']].to_string())

# ---- store-level view (all listings incl. unbranded; percentiles computed in the browser from every listing) ----
stores = pd.DataFrame([
 ('SA', 'Projectors', 'Jarir', 'Saudi-listed multi-brand retailer (62 showrooms)', 32, 32, 799, 1299, 2749, 5999, 11999),
 ('SA', 'Projectors', 'Amazon.sa', 'Marketplace (many third-party sellers)', 338, 39, 335, 1039.19, 2372.26, 5273.64, 9675.24),
 ('SA', 'Projectors', 'trendyol', 'Cross-border marketplace (Turkey)', 60, 33, 133.94, 200.06, 390.98, 793.98, 2418.3),
 ('SA', 'Projectors', 'Noon', 'Regional marketplace', 1, 1, 784.97, 784.97, 784.97, 784.97, 784.97),
 ('SA', 'Paper shredders', 'Amazon.sa', 'Marketplace (many third-party sellers)', 467, 31, 336.29, 966, 2619.59, 4873.09, 7956.89),
 ('SA', 'Paper shredders', 'Noon', 'Regional marketplace', 12, 3, 285, 289, 481.76, 875.89, 1099),
 ('SA', 'Paper shredders', 'Jarir', 'Saudi-listed multi-brand retailer (62 showrooms)', 4, 4, 1149, 1149, 1999, 2189, 2189),
 ('QA', 'Projectors', 'Noon', 'Regional marketplace', 832, 135, 204.03, 262.11, 452.05, 1151.22, 2848.41),
 ('QA', 'Paper shredders', 'Jazp', 'Qatari online office and electronics retailer', 12, 12, 715, 1150, 1589, 2399, 2949)],
 columns=['country', 'product', 'seller', 'seller_type', 'listings', 'branded_listings', 'p10_local', 'p25_local', 'median_local', 'p75_local', 'p90_local'])
for c in ['p10', 'p25', 'median', 'p75', 'p90']: stores[c + '_usd'] = stores[c + '_local'] / stores.country.map(FX)
stores['branded_share'] = stores.branded_listings / stores.listings
stores.to_csv(B + 'out/local_sellers_store_level.csv', index=False)

# ---- brand view: assortment share and price ladder at local sellers ----
br = C[C.brand != 'Unbranded / private label'].groupby(['country', 'product', 'brand']).agg(
    listings=('listing_id', 'nunique'), sellers=('seller', lambda s: ', '.join(sorted(set(s)))),
    min_usd=('price_usd', 'min'), median_usd=('price_usd', 'median'), max_usd=('price_usd', 'max')).reset_index()
br['share_of_branded'] = br.listings / br.groupby(['country', 'product']).listings.transform('sum')
br = br.sort_values(['country', 'product', 'listings'], ascending=[True, True, False])
def abc(g):
    cum = g.listings.cumsum() / g.listings.sum(); prev = cum.shift(fill_value=0)
    return pd.Series(np.where(prev < .8, 'A', np.where(prev < .95, 'B', 'C')), index=g.index)
br['abc_class'] = br.groupby(['country', 'product'], group_keys=False).apply(abc)
def tier(u, prod):
    lo, hi = (300, 1500) if prod == 'Projectors' else (150, 500)
    return 'Budget' if u < lo else ('Mid' if u <= hi else 'Premium')
br['main_tier'] = [tier(u, p) for u, p in zip(br.median_usd, br['product'])]
br.to_csv(B + 'out/local_brands.csv', index=False)
# tier x brand gap table (USD shelf price bands)
C['tier'] = [tier(u, p) for u, p in zip(C.price_usd, C['product'])]
gap = C.groupby(['country', 'product', 'tier']).agg(listings=('listing_id', 'nunique'), brands=('brand', lambda s: ', '.join(sorted(set(s) - {'Unbranded / private label'}))), median_usd=('price_usd', 'median')).reset_index()
gap.to_csv(B + 'out/local_price_tiers.csv', index=False)

# ---- local supply: is anything made locally? (Comtrade, Saudi Arabia) ----
HS = {'847290': 'Office machines', '847982': 'Industrial shredders', '852859': 'Displays & signage', '852862': 'Projectors', '901060': 'Projector screens'}
ex = pd.DataFrame([(2023, '847290', 192292.529, 192292.529), (2023, '847982', 3893904.969, 3822996.438), (2023, '852859', 2473358.605, 2433973.006),
                   (2023, '852862', 1406979.165, 1406979.165), (2023, '901060', 1279557.301, 1278623.968),
                   (2024, '847290', 88878.931, 87369.598), (2024, '847982', 2343747.675, 2276079.943), (2024, '852859', 3317755.917, 3152466.055),
                   (2024, '852862', 2499822.071, 2499822.071), (2024, '901060', 816851.98, 782816.78)], columns=['year', 'hs', 'exports_usd', 're_exports_usd'])
ex['domestic_exports_usd'] = ex.exports_usd - ex.re_exports_usd; ex['re_export_share'] = ex.re_exports_usd / ex.exports_usd
imp = pd.read_csv('/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds3/out/actual_market.csv', dtype={'hs': str})
imp = imp[imp.market == 'SAU'][['hs', 'year', 'actual']].rename(columns={'actual': 'imports_usd'})
ex = ex.merge(imp, on=['hs', 'year'], how='left'); ex['re_exports_as_share_of_imports'] = ex.re_exports_usd / ex.imports_usd; ex['product'] = ex.hs.map(HS)
ex.to_csv(B + 'out/saudi_local_supply_comtrade.csv', index=False)
print(ex.round(3).to_string()); print(br.round(1).to_string()); print(gap.round(0).to_string())

# ---- charts ----
NAVY, TEAL, ORANGE, GREY, PURPLE = '#0B1F33', '#00838A', '#D9480F', '#9DB0BE', '#7A3B8F'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(15, 6))
for a, (cty, col, nm) in zip(axs, [('SA', TEAL, 'Saudi Arabia'), ('QA', PURPLE, 'Qatar')]):
    d = C[(C.country == cty) & (C['product'] == 'Projectors') & (C.brand != 'Unbranded / private label')]
    order = d.groupby('brand').price_usd.median().sort_values().index
    for i, b in enumerate(order):
        v = d[d.brand == b].price_usd; a.scatter(v, [i] * len(v), s=28, color=col, alpha=.6); a.plot([v.median()] * 2, [i - .3, i + .3], color=NAVY, lw=2)
    a.set_yticks(range(len(order)), [f'{b} ({(d.brand == b).sum()})' for b in order], fontsize=8.5); a.set_xscale('log')
    for x in (300, 1500): a.axvline(x, color=ORANGE, ls='--', lw=1)
    a.set_xlabel('Shelf price, USD (log scale) · dashed lines = budget / mid / premium bands'); a.set_title(f'{nm}: branded projectors at local sellers\n(dots = listings, bar = brand median; number = listings)', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(B + 'charts/07_local_projector_price_ladder.png', dpi=160); plt.close()
fig, a = plt.subplots(figsize=(10, 4.8))
s = stores.copy(); s['lab'] = s.country.map({'SA': 'Saudi', 'QA': 'Qatar'}) + ' · ' + s['product'] + ' · ' + s.seller
s = s.sort_values(['product', 'median_usd'])
for i, r in enumerate(s.itertuples()):
    a.plot([r.p25_usd, r.p75_usd], [i, i], color=TEAL if r.country == 'SA' else PURPLE, lw=6, alpha=.5); a.plot(r.median_usd, i, 'o', color=NAVY)
    a.text(r.p75_usd * 1.08, i, f'{r.listings} listings · {r.branded_share*100:.0f}% branded', va='center', fontsize=8.5)
a.set_yticks(range(len(s)), s.lab, fontsize=9); a.set_xscale('log'); a.set_xlabel('Shelf price, USD (log): bar = middle half of listings, dot = median')
a.set_title('Local sellers: where each one prices (all listings, 1 Nov 2026)', loc='left', fontsize=11); a.set_xlim(20, 9000)
fig.tight_layout(); fig.savefig(B + 'charts/08_local_seller_price_bands.png', dpi=160); plt.close()
print('done')
