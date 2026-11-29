import pandas as pd, numpy as np
px=pd.read_csv('SPY_TLT_daily_2004_2026.csv',parse_dates=['Date'],index_col=0); px=px[px.index<'2026-11-01']
r=px.pct_change().dropna(); spread=r.SPY-r.TLT
ym=px.index.to_period('M'); me=px.groupby(ym).apply(lambda g:g.index.max())
pos={d:i for i,d in enumerate(px.index)}; C=0.0008
def st(x,label):
    x=pd.Series(x); 
    a=x[x.index<2025] if False else None
    print(f"{label:55s} n={len(x):4d} avg={x.mean()*100:+.2f}% win={(x>0).mean()*100:.0f}% t={x.mean()/x.std()*np.sqrt(len(x)):.2f}")
# A) threshold: first day in month |MTD gap|>T (before the last 5 days), trade against it for H days
for T in [0.02,0.03,0.04]:
  for H in [3,5]:
    out=[];yrs=[]
    for i in range(1,len(me)):
        prev=me.iloc[i-1]; end=me.iloc[i]; p0=px.loc[prev]
        days=px.index[(px.index>prev)&(px.index<=end)]
        for d in days[:-6]:
            g=(px.loc[d,'SPY']/p0.SPY-1)-(px.loc[d,'TLT']/p0.TLT-1)
            if abs(g)>T:
                j=pos[d]; f=px.iloc[min(j+H,len(px)-1)]; c=px.iloc[j]
                fwd=(f.SPY/c.SPY-1)-(f.TLT/c.TLT-1); out.append(-np.sign(g)*fwd-C); yrs.append(d.year); break
    s=pd.Series(out,index=yrs)
    st(s[s.index<=2024],f"Mid-month drift trigger >{T:.0%}, hold {H}d  2004-24"); st(s[s.index>=2025],f"   same, 2025-26")
# B) turn-of-month reversal: first 3 days of new month, trade WITH last month's gap direction (pressure unwinds)
out=[];yrs=[]
for i in range(1,len(me)-1):
    prev=me.iloc[i-1]; end=me.iloc[i]; p0=px.loc[prev]; pe=px.loc[end]
    g=(pe.SPY/p0.SPY-1)-(pe.TLT/p0.TLT-1); j=pos[end]; f=px.iloc[j+3]
    fwd=(f.SPY/pe.SPY-1)-(f.TLT/pe.TLT-1); out.append(np.sign(g)*fwd-C); yrs.append(end.year)
s=pd.Series(out,index=yrs); st(s[s.index<=2024],"Turn-of-month: follow last month's gap, 3 days  2004-24"); st(s[s.index>=2025],"   same, 2025-26")
