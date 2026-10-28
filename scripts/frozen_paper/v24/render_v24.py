#!/usr/bin/env python3
"""V2.4 manuscript artwork: Fig12/S04 use ONLY interannual year-to-year variation
of ensemble means. S08 separately displays the ensemble member P10/P90 for
continuous forecast cases. No synthetic observations or inferred river names.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import shape,Polygon as GeoPolygon,MultiPolygon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPLPolygon,Patch
from matplotlib.lines import Line2D
from matplotlib.dates import YearLocator,DateFormatter

P=argparse.ArgumentParser();P.add_argument('--out',required=True);P.add_argument('--assets',required=True)
a=P.parse_args();OUT=Path(a.out);T=OUT/'tables';A=Path(a.assets)
for d in ['main','supp','metadata']:(OUT/d).mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':9.5,'axes.titlesize':9.6,'axes.labelsize':9,'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,'legend.fontsize':8.5,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
COL={'raw':'#687882','ml':'#0075B5','mpem':'#D67A35'};MONTH=list('JFMAMJJASOND')
GEO=OUT/'metadata'/'upstream_basins_verified.gpkg'
if not GEO.is_file():raise FileNotFoundError(GEO)
polys=gpd.read_file(GEO,layer='watersheds')
if polys.crs is None:raise RuntimeError('Accumulated basin GeoPackage has no CRS')
polys=polys.to_crs('EPSG:4326')
for c in ['continent','station_id','target_subid']:polys[c]=polys[c].astype(str)
CLIM=pd.read_parquet(T/'Fig12_S04_interannual_climatology_v24.parquet')
CASE=pd.read_parquet(T/'FigS08_continuous_casewise_ensemble_v24.parquet')
for d in [CLIM,CASE]:
  d['station_id']=d.station_id.astype(str);d['subid']=d.subid.astype(str)
REP=pd.read_csv(T/'annual_cycle_selection_v2.csv',dtype={'station_id':str,'subid':str})
BIG=pd.read_csv(T/'large_river_candidates_v2.csv',dtype={'station_id':str,'subid':str})


def save(fig,name,where):
  fig.savefig(OUT/where/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
  fig.savefig(OUT/where/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.07)
  plt.close(fig)

def shape_for(site):
  q=polys[(polys.continent==site.continent)&(polys.station_id==str(site.station_id))&(polys.target_subid==str(site.subid))]
  if len(q)!=1:raise RuntimeError(f'No unique audited accumulated basin geometry for {site.continent}/{site.station_id}')
  return q.geometry.iloc[0]

def plot_geometry(ax,geom,color,alpha=.65,lw=.45):
  geoms=([geom] if isinstance(geom,GeoPolygon) else list(geom.geoms))
  for g in geoms:
    if g.geom_type!='Polygon':continue
    xy=np.asarray(g.exterior.coords)
    if len(xy)>2:ax.add_patch(MPLPolygon(xy,closed=True,facecolor=color,edgecolor='#454545',linewidth=lw,alpha=alpha,zorder=3))

def detail(ax,geom,site,color,idx):
  plot_geometry(ax,geom,color,alpha=.68)
  ax.scatter([float(site.model_longitude)],[float(site.model_latitude)],s=11,c='black',zorder=5)
  xmin,ymin,xmax,ymax=geom.bounds
  padx=max(.18,(xmax-xmin)*.13);pady=max(.18,(ymax-ymin)*.13)
  ax.set_xlim(xmin-padx,xmax+padx);ax.set_ylim(ymin-pady,ymax+pady)
  ax.set_aspect('equal',adjustable='datalim');ax.set_xticks([]);ax.set_yticks([])
  ax.spines['top'].set_visible(True);ax.spines['right'].set_visible(True)
  ax.text(.03,.96,str(idx),ha='left',va='top',transform=ax.transAxes,fontsize=8.5,fontweight='bold')

def base_world(ax):
  # Precise original polygon boundaries from bundled NaturalEarth; no online access.
  geojson=json.loads((A/'naturalearth_lowres.geojson').read_text())
  for feat in geojson['features']:
    geom=shape(feat['geometry'])
    geoms=[geom] if geom.geom_type=='Polygon' else list(geom.geoms)
    for poly in geoms:
      xy=np.asarray(poly.exterior.coords)
      ax.add_patch(MPLPolygon(xy,facecolor='#eef0f1',edgecolor='#d4d7d9',linewidth=.13,zorder=0))
  ax.set_xlim(-180,180);ax.set_ylim(-60,85)
  ax.set_aspect('auto');ax.set_xticks([]);ax.set_yticks([])
  ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.spines['bottom'].set_visible(False);ax.spines['left'].set_visible(False)

def check(z,site,lead):
  z=z.sort_values('valid_month');n=len(z)
  if n!=12 or set(z.valid_month.astype(int))!=set(range(1,13)):
    raise RuntimeError(f'{site.continent}/{site.station_id}/lead {lead}: {n} calendar months, expected 12')
  if z.n_years.min()<12:raise RuntimeError(f'{site.station_id}: insufficient interannual years for lead {lead}')
  return z

def annual(ax,z,lead,show_ylabel=False):
  x=z.valid_month.to_numpy(int)
  def band(prefix,color,alpha):
    a=z[f'{prefix}_p10'].to_numpy(float);b=z[f'{prefix}_p90'].to_numpy(float)
    if np.any(a>b):raise RuntimeError('Interannual percentile reversal')
    ax.fill_between(x,a,b,color=color,alpha=alpha,linewidth=0)
    ax.plot(x,z[f'{prefix}_median'].to_numpy(float),color=color,lw=1.35,alpha=1)
  band('obs','#1c1c1c',.10)
  band('raw',COL['raw'],.19)
  band('ml',COL['ml'],.21)
  # MPEM preserves the center: its interannual band is IDENTICAL to ML.
  if not np.allclose(z[['ml_median','ml_p10','ml_p90']].values,z[['mpem_median','mpem_p10','mpem_p90']].values,atol=1e-4,rtol=0):
    raise RuntimeError('MPEM mean differences would make interannual bands distinct')
  ax.set_xlim(1,12);ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=7.5)
  ax.grid(alpha=.10);ax.set_title(f'Lead {lead}',loc='left',pad=2)
  if show_ylabel:ax.set_ylabel('Specific flow (mm d$^{-1}$)',labelpad=3)
  ax.tick_params(axis='y',pad=1.5)

def fig12():
  sel=REP.head(6).reset_index(drop=True);n=len(sel)
  colors=plt.get_cmap('tab10').colors
  # Dedicated map and legend rows prevent text/longitude/tick overlap.
  fig=plt.figure(figsize=(8.65,11.4),facecolor='white')
  gs=fig.add_gridspec(n+2,3,width_ratios=[.55,1.55,1.55],height_ratios=[1.26]+[1.13]*n+[.18],
      top=.982,bottom=.022,left=.105,right=.982,hspace=.53,wspace=.36)
  world=fig.add_subplot(gs[0,:]);base_world(world)
  for j,site in sel.iterrows():
    geom=shape_for(site);color=colors[j%10];plot_geometry(world,geom,color,.82,.2)
    world.scatter(float(site.model_longitude),float(site.model_latitude),s=12,c=[color],edgecolors='black',linewidths=.3,zorder=6)
    world.annotate(str(j+1),(site.model_longitude,site.model_latitude),xytext=(3,3),textcoords='offset points',fontsize=8,fontweight='bold')
    detail(fig.add_subplot(gs[j+1,0]),geom,site,color,j+1)
    for c,lead in enumerate([0,6],start=1):
      ax=fig.add_subplot(gs[j+1,c]);z=CLIM[(CLIM.continent==site.continent)&(CLIM.station_id.eq(site.station_id))&(CLIM.subid.eq(site.subid))&(CLIM.lead.eq(lead))]
      annual(ax,check(z,site,lead),lead,show_ylabel=(c==1))
      ax.text(0.99,.985,f'{site.continent.replace("-"," ").title()} · C{int(site.cluster)} · {float(site.Area):,.0f} km²',
           transform=ax.transAxes,ha='right',va='top',fontsize=7.6,alpha=.88)
  lax=fig.add_subplot(gs[-1,:]);lax.axis('off')
  leg=[Line2D([0],[0],color='#1c1c1c',label='Observed'),Line2D([0],[0],color=COL['raw'],label='Raw'),Line2D([0],[0],color=COL['ml'],label='ML (= MPEM center)'),
       Patch(facecolor='#1c1c1c',alpha=.10,label='Interannual P10–P90: observed'),Patch(facecolor=COL['raw'],alpha=.19,label='Raw'),Patch(facecolor=COL['ml'],alpha=.21,label='ML')]
  lax.legend(handles=leg,loc='center',ncol=6,frameon=False,fontsize=7.3,handlelength=1.4,columnspacing=.75)
  save(fig,'Fig12_representative_cycles_area_map','main')

def supp04():
  sites=BIG.merge(polys[['continent','station_id','target_subid']].rename(columns={'target_subid':'subid'}),on=['continent','station_id','subid'],how='inner')
  eu=sites[sites.continent.eq('europe')].sort_values('Area',ascending=False).head(3)
  other=sites[sites.continent.ne('europe')].sort_values('Area',ascending=False).head(6)
  sites=pd.concat([eu,other],ignore_index=True).head(8)
  if len(sites)<6:raise RuntimeError('Too few validated large-basin candidates')
  fig=plt.figure(figsize=(8.75,11.3),facecolor='white')
  gs=fig.add_gridspec(6,2,height_ratios=[1.32]+[1]*4+[.18],top=.985,bottom=.025,left=.087,right=.977,hspace=.58,wspace=.30)
  overview=fig.add_subplot(gs[0,:]);base_world(overview)
  colors=plt.get_cmap('tab10').colors
  qa=[]
  for j,site in sites.iterrows():
    geom=shape_for(site);color=colors[j%10];plot_geometry(overview,geom,color,.75,.18)
    overview.scatter(float(site.model_longitude),float(site.model_latitude),s=12,c=[color],edgecolors='black',linewidths=.3,zorder=5)
    overview.annotate(str(j+1),(site.model_longitude,site.model_latitude),xytext=(3,3),textcoords='offset points',fontsize=8)
    ax=fig.add_subplot(gs[1+j//2,j%2]);z=CLIM[(CLIM.continent==site.continent)&(CLIM.station_id.eq(site.station_id))&(CLIM.subid.eq(site.subid))&(CLIM.lead.eq(0))]
    z=check(z,site,0);annual(ax,z,0,show_ylabel=(j%2==0))
    river=str(site.get('river_name','')).strip();verified=(site.get('identification_status','')=='VERIFIED' and bool(river))
    label=river if verified else f'Model basin {site.station_id}'
    ax.set_title(f'{j+1}. {label} · {float(site.Area)/1e6:.2f} million km²',fontsize=8.3,pad=3)
    for prefix in ['obs','raw','ml']:
      width=z[f'{prefix}_p90'].to_numpy()-z[f'{prefix}_p10'].to_numpy()
      qa.append({'station_id':site.station_id,'continent':site.continent,'lead':0,'scenario':prefix,
        'min_years':int(z.n_years.min()),'mean_interannual_band_width_mmday':float(width.mean()),
        'months_width_lt_0_005':int((width<.005).sum()),
        'definition':'P10–P90 across YEARS of ensemble-mean monthly forecast, never within-case ensemble quantiles'})
  pd.DataFrame(qa).to_csv(T/'FigS04_INTERANNUAL_band_qc_v24.csv',index=False)
  lax=fig.add_subplot(gs[-1,:]);lax.axis('off')
  lax.legend(handles=[Line2D([0],[0],color='#1c1c1c',label='Observed'),Line2D([0],[0],color=COL['raw'],label='Raw'),Line2D([0],[0],color=COL['ml'],label='ML (= MPEM center)'),
           Patch(facecolor='#1c1c1c',alpha=.10,label='Observed interannual P10–P90'),Patch(facecolor=COL['raw'],alpha=.19,label='Raw'),Patch(facecolor=COL['ml'],alpha=.21,label='ML')],
           loc='center',frameon=False,ncol=3,fontsize=8)
  save(fig,'FigS04_large_rivers_annual_cycles','supp')

def figS08():
  # Explicitly different probability object from Figures 12 and S04: for each
  # verifying YEAR/MONTH, shaded P10–P90 are quantiles ACROSS 25 members.
  chosen=REP[REP.continent.isin(['n-america','africa','europe'])].head(3).reset_index(drop=True)
  if len(chosen)!=3:chosen=REP.head(3).reset_index(drop=True)
  fig,axs=plt.subplots(3,2,figsize=(9.2,8.7),sharex=False,constrained_layout=True)
  audit=[]
  for i,site in chosen.iterrows():
    for j,lead in enumerate([0,6]):
      ax=axs[i,j];z=CASE[(CASE.continent==site.continent)&CASE.station_id.eq(site.station_id)&CASE.subid.eq(site.subid)&CASE.lead.eq(lead)].sort_values('valid_time').copy()
      if z.empty:raise RuntimeError(f'S08 no cases: {site.station_id}/{lead}')
      years=sorted(z.valid_time.dt.year.unique().tolist())
      ends=range(min(years)+7,max(years)+1)
      options=[(len(z[z.valid_time.dt.year.between(y-7,y)]),y) for y in ends]
      if not options:raise RuntimeError(f'S08 no 8-year window: {site.station_id}/{lead}')
      _,end_year=max(options)   # maximum observation/forecast support, latest year on ties
      z=z[z.valid_time.dt.year.between(end_year-7,end_year)].copy()
      if len(z)<48:raise RuntimeError(f'S08 <48 verified cases within best 8-year window: {site.station_id}/{lead}')
      z['plot_month']=z.valid_time.dt.to_period('M').dt.to_timestamp()
      if z.plot_month.duplicated().any():raise RuntimeError(f'S08 multiple forecasts for one verifying month: {site.station_id}/{lead}')
      # Insert missing calendar months explicitly: Matplotlib breaks lines at NaN.
      z=z.set_index('plot_month').reindex(pd.date_range(pd.Timestamp(end_year-7,1,1),pd.Timestamp(end_year,12,1),freq='MS'))
      x=z.index
      # Raw and two corrected intervals all come directly from the casewise member distribution.
      for prefix,color,alpha in [('raw',COL['raw'],.12),('ml',COL['ml'],.14),('mpem',COL['mpem'],.17)]:
        lo=z['raw_p10' if prefix=='raw' else f'corrected_p10_{prefix}'].to_numpy(float)
        hi=z['raw_p90' if prefix=='raw' else f'corrected_p90_{prefix}'].to_numpy(float)
        if np.any(lo>hi):raise RuntimeError(f'Casewise member quantiles reversed: {site.station_id}/{prefix}')
        ax.fill_between(x,lo,hi,color=color,alpha=alpha,lw=0,label=prefix+' ensemble P10–P90')
      ax.plot(x,z.qobs_specific_mmday,'k-',lw=1.12,label='Observed')
      ax.plot(x,z.raw_mean,color=COL['raw'],lw=.85,label='Raw mean')
      ax.plot(x,z.corrected_mean_ml,color=COL['ml'],lw=1.15,label='ML/MPEM mean')
      ax.set_title(f'{site.continent.replace("-"," ").title()}, A={float(site.Area):,.0f} km², lead {lead}',fontsize=9)
      ax.set_ylabel('Specific flow (mm d$^{-1}$)' if j==0 else '')
      ax.xaxis.set_major_locator(YearLocator(2));ax.xaxis.set_major_formatter(DateFormatter('%Y'));ax.grid(alpha=.1)
      audit.append({'station_id':site.station_id,'lead':lead,'n_cases':int(z.valid_time.notna().sum()),'start':str(z.valid_time.min()),'end':str(z.valid_time.max()),
         'width_raw':float((z.raw_p90-z.raw_p10).mean()),'width_ml':float((z.corrected_p90_ml-z.corrected_p10_ml).mean()),'width_mpem':float((z.corrected_p90_mpem-z.corrected_p10_mpem).mean())})
  handles=[Line2D([0],[0],color='k',label='Observed'),Line2D([0],[0],color=COL['raw'],label='Raw mean'),Line2D([0],[0],color=COL['ml'],label='ML/MPEM mean'),
           Patch(color=COL['raw'],alpha=.17,label='Raw ensemble P10–P90'),Patch(color=COL['ml'],alpha=.2,label='ML ensemble P10–P90'),Patch(color=COL['mpem'],alpha=.23,label='MPEM ensemble P10–P90')]
  fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.105),ncol=3,frameon=False,fontsize=8)
  pd.DataFrame(audit).to_csv(T/'FigS08_continuous_ensemble_spread_QC.csv',index=False)
  save(fig,'FigS08_continuous_timeseries_ensemble_spread','supp')

fig12();print('RENDER Fig12 INTERANNUAL OK',flush=True)
supp04();print('RENDER FigS04 INTERANNUAL OK',flush=True)
figS08();print('RENDER FigS08 CASEWISE ENSEMBLE OK',flush=True)
