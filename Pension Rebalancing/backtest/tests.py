import pandas as pd, numpy as np, yfinance as yf
px=yf.download(['SPY','TLT','IEF','AGG'],start='2003-12-01',end='2026-11-01',progress=False,auto_adjust=True)['Close'].dropna()
me=px.groupby(px.index.to_period('M')).apply(lambda g:g.index.max())
idx={d:i for i,d in enumerate(px.index)}
COST=0.0008
def run(bond='TLT',entry=5,thr=0.0,mode='signal'):
    rows=[]
    for i in range(1,len(me)):
        end=me.iloc[i]; prev=me.iloc[i-1]; if_=idx[end]; sigd=px.index[if_-entry]
        if sigd.year<2004 or (sigd.year==2004 and end.month==1): continue
        gap=(px.loc[sigd,'SPY']/px.loc[prev,'SPY'])-(px.loc[sigd,bond]/px.loc[prev,bond])
        fwd=(px.loc[end,'SPY']/px.loc[sigd,'SPY'])-(px.loc[end,bond]/px.loc[sigd,bond])
        if mode=='signal': t=0 if abs(gap)<=thr else (-1 if gap>0 else 1)
        elif mode=='always_long_spy': t=1
        rows.append(dict(m=end.to_period('M'),y=end.year,gap=gap,fwd=fwd,t=t,ret=(t*fwd-COST) if t else 0.0))
    return pd.DataFrame(rows)
def st(d):
    x=d[d.t!=0].ret
    if len(x)<3: return dict(n=len(x))
    return dict(n=len(x),avg=round(x.mean()*100,2),win=round((x>0).mean()*100),t=round(x.mean()/x.std()*np.sqrt(len(x)),2),usd_yr=round(x.sum()*1e4/(len(d)/12)))
def both(d): return {'all':st(d),'2004-24':st(d[d.y<=2024]),'2025-26':st(d[d.y>=2025])}
out={}
base=run(); print('BASE',both(base)); base.to_csv('base_excel_logic.csv',index=False)
print('\nGAP FILTER'); 
pass
print('\nENTRY DAY')
for e in [2,3,5,8,10]: print(e,both(run(entry=e)))
print('\nBOND PROXY')
for b in ['IEF','AGG']: print(b,both(run(bond=b)))
print('\nNAIVE long SPY/short TLT every month-end',both(run(mode='always_long_spy')))
rng=np.random.default_rng(1); sims=[]
for _ in range(10000):
    s=np.where(rng.random(len(base))<.5,1,-1); sims.append((s*base.fwd-COST).mean())
print('placebo p',(np.array(sims)>=base.ret.mean()).mean(), 'p95 avg%',round(np.percentile(sims,95)*100,2))
# terciles of gap
base['bucket']=pd.qcut(base.gap,3,labels=['stocks lagged','in line','stocks led'])
print(base.groupby('bucket').fwd.agg(['mean','count']).assign(pct=lambda x:(x['mean']*100).round(2)))
# year pnl
print((base.groupby('y').ret.sum()*1e4).round(0).to_dict())
