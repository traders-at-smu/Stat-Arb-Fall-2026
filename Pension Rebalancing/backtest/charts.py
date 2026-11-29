import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
b=pd.read_csv('base_excel_logic.csv'); b['date']=pd.PeriodIndex(b.m,freq='M').to_timestamp('M')
BLUE,ORANGE,INK,MUTED,GRID='#2B6CB0','#D9822B','#14213D','#6B7280','#E5E1D8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.edgecolor':GRID,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8,'axes.axisbelow':True})
def title(ax,t,s=None):
    ax.set_title(t,loc='left',fontsize=14,fontweight='bold',color=INK,pad=22 if s else 10)
    if s: ax.text(0,1.02,s,transform=ax.transAxes,fontsize=10.5,color=MUTED)
usd=FuncFormatter(lambda v,_: ('−' if v<0 else '')+'$'+f'{abs(v):,.0f}')
pct=FuncFormatter(lambda v,_: ('−' if v<0 else '+' if v>0 else '')+f'{abs(v):.1f}%')
W=(9,4.2)
# 1 equity curve
fig,ax=plt.subplots(figsize=W); eq=(b.ret*10000).cumsum()
ax.axvspan(pd.Timestamp('2025-01-01'),b.date.max()+pd.Timedelta(days=20),color=ORANGE,alpha=.12,lw=0)
ax.plot(b.date,eq,color=BLUE,lw=2.2); ax.axhline(0,color=MUTED,lw=1)
ax.text(pd.Timestamp('2024-12-01'),eq.max()*0.3,'After the paper\n(2025–26)',ha='right',fontsize=10,color='#9A5512')
ax.annotate(f'+${eq.iloc[-1]:,.0f}',(b.date.iloc[-1],eq.iloc[-1]),xytext=(-6,10),textcoords='offset points',ha='right',fontsize=11,fontweight='bold',color=INK)
ax.yaxis.set_major_formatter(usd); title(ax,'Trade 1 made $14,968 over 22 years, then stalled','Cumulative P&L, $10,000 a side, after costs, Feb 2004 – Oct 2026')
fig.tight_layout(); fig.savefig('charts/1_equity.png',dpi=200); plt.close()
# 2 mechanism
fig,ax=plt.subplots(figsize=W); b['bucket']=pd.qcut(b.gap,3,labels=['Stocks lagged\n(pensions must buy)','In line','Stocks led\n(pensions must sell)'])
m=b.groupby('bucket',observed=True).fwd.mean()*100
bars=ax.bar(m.index.astype(str),m.values,color=[BLUE if v>0 else ORANGE for v in m.values],width=.55)
for r,v in zip(bars,m.values): ax.text(r.get_x()+r.get_width()/2,v+(0.05 if v>0 else -0.05),f'{v:+.2f}%'.replace('-','−'),ha='center',va='bottom' if v>0 else 'top',fontweight='bold',color=INK)
ax.axhline(0,color=MUTED,lw=1); ax.yaxis.set_major_formatter(pct); ax.set_ylim(-1.1,1.4); ax.grid(axis='x',visible=False)
title(ax,'Prices move the way forced rebalancing predicts','SPY minus TLT in the last 5 trading days, by how the month went (91 months each)')
fig.tight_layout(); fig.savefig('charts/2_mechanism.png',dpi=200); plt.close()
# 3 by year
fig,ax=plt.subplots(figsize=W); yr=b.groupby('y').ret.sum()*10000
ax.bar(yr.index.astype(str),yr.values,color=[BLUE if v>=0 else ORANGE for v in yr.values],width=.7)
ax.axhline(0,color=MUTED,lw=1); ax.yaxis.set_major_formatter(usd); ax.grid(axis='x',visible=False)
ax.set_xticks(range(len(yr))); ax.set_xticklabels([str(y) if i%2==0 or y==2026 else '' for i,y in enumerate(yr.index)],fontsize=9.5)
title(ax,'19 of 23 years were profitable','P&L by year, $10,000 a side (2026 through October)')
fig.tight_layout(); fig.savefig('charts/3_years.png',dpi=200); plt.close()
print('profitable years',(yr>0).sum(),len(yr))
# 4 periods
fig,ax=plt.subplots(figsize=(9,3.6)); per=[('2004–2014',b[b.y<=2014]),('2015–2024',b[(b.y>=2015)&(b.y<=2024)]),('2025–Oct 2026',b[b.y>=2025])]
vals=[p.ret.mean()*100 for _,p in per]; wins=[(p.ret>0).mean()*100 for _,p in per]
bars=ax.barh([p[0] for p in per][::-1],vals[::-1],color=[BLUE if v>0 else ORANGE for v in vals[::-1]],height=.5)
for r,v,w in zip(bars,vals[::-1],wins[::-1]): ax.text(max(v,0)+0.03,r.get_y()+r.get_height()/2,f'{v:+.2f}% a month · {int(w+0.5)}% of months won'.replace('-','−'),va='center',ha='left',fontsize=10.5,color=INK)
ax.axvline(0,color=MUTED,lw=1); ax.xaxis.set_major_formatter(pct); ax.set_xlim(-0.8,2.0); ax.grid(axis='y',visible=False)
title(ax,'Steady for 20 years; negative since the research came out','Average net return per month, trade 1')
fig.tight_layout(); fig.savefig('charts/4_periods.png',dpi=200); plt.close()
print([round(v,2) for v in vals],[round(w) for w in wins])
# 5 luck check
rng=np.random.default_rng(1); sims=np.array([(np.where(rng.random(len(b))<.5,1,-1)*b.fwd-0.0008).mean()*100 for _ in range(10000)])
fig,ax=plt.subplots(figsize=W); ax.hist(sims,bins=60,color='#C9D3E3',edgecolor='white')
real=b.ret.mean()*100; ax.axvline(real,color=BLUE,lw=2.5)
ax.text(real-0.01,ax.get_ylim()[1]*0.85,f'Our signal: {real:+.2f}% a month',ha='right',color=BLUE,fontweight='bold')
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:+.1f}%'.replace('-','−'))); ax.set_yticks([]); ax.grid(axis='y',visible=False); ax.spines['left'].set_visible(False)
title(ax,f'Not luck: {(sims>=real).mean()*100:.2f}% of 10,000 random strategies did as well','Average return of random buy/short choices on the same months, after costs')
fig.tight_layout(); fig.savefig('charts/5_luck.png',dpi=200); plt.close()
# 6 gap filter
fig,ax=plt.subplots(figsize=W); lab=['No filter','Gap > 1%','Gap > 2%','Gap > 3%','Gap > 5%']; a=[0.63,0.89,0.94,1.09,1.39]; c=[-0.43,-0.38,-0.45,0.34,-0.93]
x=np.arange(5); w=.36
b1=ax.bar(x-w/2,a,w,color=BLUE,label='2004–2024'); b2=ax.bar(x+w/2,c,w,color=ORANGE,label='2025–Oct 2026')
for rr,v in list(zip(b1,a))+list(zip(b2,c)): ax.text(rr.get_x()+rr.get_width()/2,v+(0.03 if v>0 else -0.03),f'{v:+.2f}'.replace('-','−'),ha='center',va='bottom' if v>0 else 'top',fontsize=9.5,color=INK)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.axhline(0,color=MUTED,lw=1); ax.yaxis.set_major_formatter(pct); ax.grid(axis='x',visible=False); ax.set_ylim(-1.2,1.7)
ax.legend(frameon=False,loc='upper left',ncol=2)
title(ax,'Bigger gaps paid more; only the 3% filter held up since 2025','Average net return per traded month, trade 1 (filters picked after seeing data: a lead)')
fig.tight_layout(); fig.savefig('charts/6_gapfilter.png',dpi=200); plt.close()
