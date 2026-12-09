"""Adds projector screens and plastic shredders to the local supplier analysis (real data, 1 Nov 2026)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
B='/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds4/'
S=pd.read_csv(B+'out/local_screen_listings.csv')
st=S.groupby(['country','seller']).agg(listings=('listing_id','count'),brands=('brand',lambda s:', '.join(sorted(set(s)-{'Unbranded'}))),
   p25_usd=('price_usd',lambda v:v.quantile(.25)),median_usd=('price_usd','median'),p75_usd=('price_usd',lambda v:v.quantile(.75))).reset_index()
top=S[S.country=='SA'].groupby(['seller','brand']).agg(listings=('listing_id','count'),median_usd=('price_usd','median'),min_usd=('price_usd','min'),max_usd=('price_usd','max')).reset_index().sort_values('listings',ascending=False)
top['share_of_seller']=top.listings/top.groupby('seller').listings.transform('sum')
st.to_csv(B+'out/local_screens_store_level.csv',index=False); top.to_csv(B+'out/local_screens_brands_sa.csv',index=False)
P=pd.read_csv(B+'raw/plastic_shredder_local_players.csv')
el=pd.DataFrame([('Elite Sable Frame B2 120in fixed (budget)',2085.74),('Elite Sable Frame 2 120in fixed (mid-range)',3220.27),('Elite Starling 3 120in motorized',8248.44)],columns=['product','price_sar_20oct']); el['price_usd']=el.price_sar_20oct/3.75
el.to_csv(B+'out/elite_screens_20oct.csv',index=False)
# chart: Saudi screen price bands by seller/brand
d=S[S.country=='SA']; grp=d.groupby(['seller','brand']).filter(lambda g:len(g)>=4); order=grp.groupby(['seller','brand']).price_usd.median().sort_values().index
fig,a=plt.subplots(figsize=(10,4.8))
for i,(s,b) in enumerate(order):
    v=grp[(grp.seller==s)&(grp.brand==b)].price_usd; a.boxplot(v,positions=[i],vert=False,widths=.55,showfliers=False,patch_artist=True,boxprops=dict(facecolor='#9DB0BE' if s!='Jarir' else '#00838A',alpha=.6))
for x,lab in zip(el.price_usd,['Elite B2','Elite SF2','Elite Starling 3']): a.axvline(x,color='#D9480F',ls='--',lw=1); a.text(x,len(order)-.4,lab,rotation=90,fontsize=8,color='#D9480F',va='top')
a.set_yticks(range(len(order)),[f'{s} · {b} (n={len(grp[(grp.seller==s)&(grp.brand==b)])})' for s,b in order],fontsize=9); a.set_xscale('log'); a.set_xlabel('Shelf price, USD (log); dashed = Elite Screens at Amazon.sa/Jarir, 20 Oct 2026')
a.set_title('Saudi Arabia: projector screens at local sellers, 1 Nov 2026 (box = middle half of listings)',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(B+'charts/09_local_screens_sa.png',dpi=160); plt.close()
wb=load_workbook(B+'Dubai_Machines_Local_Supplier_Analysis.xlsx')
for name,df in [('Screens_Store_Level',st),('Screens_Brands_SA',top),('Screens_Listings',S),('Elite_Screens_20Oct',el),('Plastic_Shredder_Players',P)]:
    if name in wb.sheetnames: del wb[name]
    ws=wb.create_sheet(name)
    for j,c in enumerate(df.columns,1):
        x=ws.cell(1,j,c); x.font=Font(name='Arial',size=10,bold=True,color='FFFFFF'); x.fill=PatternFill('solid',fgColor='0B1F33'); x.alignment=Alignment(wrap_text=True)
        ws.column_dimensions[x.column_letter].width=max(11,min(55,max([len(str(v)) for v in df[c].head(60)]+[len(c)])+2))
    for i,r in enumerate(df.itertuples(index=False),2):
        for j,v in enumerate(r,1):
            if isinstance(v,float) and np.isnan(v): v=None
            ws.cell(i,j,v).font=Font(name='Arial',size=10)
    ws.freeze_panes='A2'
rd=wb['README']; n=rd.max_row
for k,t in enumerate(['Added: projector screens (Saudi Arabia: Jarir, Amazon.sa, trendyol; Qatar: Noon had a single screen listing) and plastic shredders.',
                      'Plastic shredders are sold business-to-business: sheet Plastic_Shredder_Players lists the local sellers (foreign makers selling direct) and buyers (recyclers), each with its source; one unverifiable list was excluded.'],1):
    rd.cell(n+k,1,t).font=Font(name='Arial',size=10)
wb.save(B+'Dubai_Machines_Local_Supplier_Analysis.xlsx'); print(st.round(0)); print(top.head(8).round(2))
