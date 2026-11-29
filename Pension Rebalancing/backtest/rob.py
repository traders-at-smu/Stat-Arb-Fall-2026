import pandas as pd, numpy as np, yfinance as yf
b=pd.read_csv('base_tlt5.csv'); b['ym']=pd.PeriodIndex(b.ym,freq='M'); b=b.set_index('ym')
p=b.pnl-0.0008
def s(p): return dict(n=len(p),bp=round(p.mean()*1e4,1),t=round(p.mean()/p.std()*np.sqrt(len(p)),2),hit=round((p>0).mean(),3))
print('net all',s(p))
print('ex 2008-09',s(p[~((p.index.year>=2008)&(p.index.year<=2009))]))
print('winsor 5%',s(p.clip(p.quantile(.05),p.quantile(.95))))
print('drop top10 |pnl|',s(p.drop(p.abs().nlargest(10).index)))
print('long-SPY side only (stocks lagged)',s(p[b.sig>0]),' short side',s(p[b.sig<0]))
print('2020+',s(p['2020':]))
# yearly
y=p.groupby(p.index.year).sum()*1e4; print((y.round(0)).to_dict())
# placebo windows: same MTD signal but trade days 5-9 of month vs randomized sign
rng=np.random.default_rng(0); sims=[(np.where(rng.random(len(b))<.5,1,-1)*b.raw-0.0008).mean()*1e4 for _ in range(5000)]
print('random-sign mean bp 95th pct',np.percentile(sims,95).round(1),'p-value',(np.array(sims)>=p.mean()*1e4).mean())
# equity curve save
eq=pd.DataFrame({'strategy':(1+p).cumprod()}); eq.index=eq.index.to_timestamp('M'); eq.to_csv('equity.csv')
