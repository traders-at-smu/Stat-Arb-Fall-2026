import yfinance as yf, pandas as pd, numpy as np
px=yf.download(['SPY','TLT','IEF','AGG'],start='2004-01-01',end='2026-11-21',progress=False,auto_adjust=True)['Close'].dropna()
r=px.pct_change().dropna()
df=pd.DataFrame(index=r.index); df['ym']=df.index.to_period('M')
df['dte']=df.groupby('ym').cumcount(ascending=False)  # 0 = last trading day of month
df['dom']=df.groupby('ym').cumcount()
out={}
def run(bond='TLT',entry=5,hold=None,ls=True,qonly=False,thr=0.0):
    # decision at close of day with dte==entry; hold from next day through month-end close (entry days)
    rows=[]
    for ym,g in df.groupby('ym'):
        if qonly and ym.month%3: continue
        if g['dte'].max()<entry+3: continue
        dec=g.index[g['dte']==entry][0]
        mstart=g.index[0]
        prev=px.index[px.index.get_loc(mstart)-1]
        mtd=px.loc[dec,'SPY']/px.loc[prev,'SPY']-(px.loc[dec,bond]/px.loc[prev,bond])
        win=g.index[g['dte']<entry]
        spy=(1+r.loc[win,'SPY']).prod()-1; b=(1+r.loc[win,bond]).prod()-1
        pnl_raw = (spy-b) if ls else spy
        sig=-np.sign(mtd) if abs(mtd)>thr else 0
        rows.append(dict(ym=ym,mtd=mtd,sig=sig,pnl=sig*pnl_raw,raw=pnl_raw,q=ym.month%3==0))
    return pd.DataFrame(rows).set_index('ym')
def stats(t,cost=0.0004):
    t=t[t.sig!=0]; p=t.pnl-cost*(2 if True else 1)
    n=len(p); m=p.mean(); s=p.std()
    return dict(n=n,mean_bp=round(m*1e4,1),hit=round((p>0).mean(),3),tstat=round(m/s*np.sqrt(n),2),ann_sharpe=round(m/s*np.sqrt(12*n/len(t) if len(t) else 12),2),cum=round((1+p).prod()-1,3))
res=[]
for bond in ['TLT','IEF','AGG']:
  for e in [3,5,8]:
    t=run(bond,e); res.append(dict(bond=bond,entry=e,set='all',**stats(t)))
    tq=run(bond,e,qonly=True); res.append(dict(bond=bond,entry=e,set='qtr-end',**stats(tq)))
R=pd.DataFrame(res); print(R.to_string())
base=run('TLT',5)
base.to_csv('base_tlt5.csv')
# subperiods
for a,b in [('2004','2014'),('2015','2024'),('2025','2026')]:
    s=base.loc[a:b]; print(a,b,stats(s))
# raw regression: next-window spread vs MTD spread
import statsmodels.api as sm
X=sm.add_constant(base.mtd); print(sm.OLS(base.raw,X).fit(cov_type='HAC',cov_kwds={'maxlags':3}).summary().tables[1])
# magnitude terciles
base['terc']=pd.qcut(base.mtd,3,labels=['stocks lagged','middle','stocks led'])
print(base.groupby('terc').raw.agg(['mean','count']).assign(mean_bp=lambda x:x['mean']*1e4))
# placebo: same signal, mid-month window (dom 5..9) 
