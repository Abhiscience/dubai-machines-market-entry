import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
B='/tmp/claude-0/-home-claude/ba71e86d-12ef-59dd-8351-9468a81d908d/scratchpad/ds4/'
readme=pd.DataFrame({'Dubai Machines · local supplier analysis · Saudi Arabia and Qatar · captured 1 November 2026':[
 'Sources: live listings of local sellers via Pricena (sa.pricena.com, qa.pricena.com): Jarir, Amazon.sa, Noon, trendyol (Saudi Arabia); Noon, Jazp (Qatar).',
 'Captured with a browser: 2,000 projector-category and 1,200 shredder-category listings (Saudi Arabia); 1,600 and 19 (Qatar). Accessories, night lights and screens removed.',
 'Listings sheet = every branded listing plus local-store shredder listings; Store_Level = all listings incl. unbranded marketplace items (percentiles computed from every listing).',
 'Prices are shelf prices incl. VAT where charged; SAR 3.75 and QAR 3.64 per USD. A listing count is not a sales figure: no local seller publishes unit sales.',
 'Flags: prices >5x the same item at another seller, >10x the brand median, or accessories are flagged and excluded from the brand and tier tables.',
 'Saudi_Local_Supply = UN Comtrade Saudi exports and re-exports of the five customs codes; re-exports ≈ 95-100% of exports, so local sellers resell imports.',
 'Industrial shredders are sold business-to-business and are not listed by retailers; see the report section Local sellers for the B2B players.']})
with pd.ExcelWriter(B+'Dubai_Machines_Local_Supplier_Analysis.xlsx', engine='openpyxl') as w:
    readme.to_excel(w,sheet_name='README',index=False)
    for n,f in [('Store_Level','local_sellers_store_level.csv'),('Brands','local_brands.csv'),('Price_Tiers','local_price_tiers.csv'),('Listings','local_listings_branded.csv'),('Saudi_Local_Supply','saudi_local_supply_comtrade.csv')]:
        pd.read_csv(B+'out/'+f).to_excel(w,sheet_name=n,index=False)
wb=load_workbook(B+'Dubai_Machines_Local_Supplier_Analysis.xlsx')
for ws in wb:
    for row in ws.iter_rows():
        for c in row: c.font=Font(name='Arial',size=10,bold=(c.row==1),color='FFFFFF' if c.row==1 and ws.title!='README' else None)
    if ws.title!='README':
        for c in ws[1]: c.fill=PatternFill('solid',fgColor='0B1F33'); c.alignment=Alignment(wrap_text=True)
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=max(11,min(45,max(len(str(c.value or '')) for c in col[:50])+2))
        ws.freeze_panes='A2'
    else: ws.column_dimensions['A'].width=160
wb.save(B+'Dubai_Machines_Local_Supplier_Analysis.xlsx'); print('ok')
