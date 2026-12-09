import pandas as pd, glob
M={'S':'SAU','Q':'QAT','K':'KEN','T':'TZA'}; H=['901060','852862','852859','847290','847982']
rows=[]
for f in sorted(glob.glob('raw/ct_part*.txt')):
    for l in open(f).read().strip().split('\n'):
        k,iso,v,kg,rep=l.split(',')
        rows.append(dict(market=M[k[0]],hs=H[int(k[1])],year=2000+int(k[2:]),iso3=iso.strip(),value=float(v),netwgt=float(kg),reported=int(rep),src=f.split('/')[-1]))
df=pd.DataFrame(rows)
df.to_csv('raw/comtrade.csv',index=False)
print(df.shape); print(df.groupby(['market','hs']).year.agg(['min','max','nunique']).unstack('hs')['nunique'])
