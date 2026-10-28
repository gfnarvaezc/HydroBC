#!/usr/bin/env python3
"""WW-HYPE ML + MPEM manuscript figure pipeline — production V2.

Dependencies on Freja: pandas, numpy, pyarrow, matplotlib, geopandas, shapely,
                     xgboost; all figures are sourced from frozen products.
Run modes: audit, prepare, explain, render, qc. Never trains a model.
"""
import argparse, json, os, sys, re, shutil, traceback, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import PathPatch, Patch, Rectangle
from matplotlib.path import Path as MplPath

P=argparse.ArgumentParser()
P.add_argument('--mode',required=True,choices=['audit','prepare','explain','render','qc'])
P.add_argument('--root',required=True); P.add_argument('--run',required=True)
P.add_argument('--out',required=True); P.add_argument('--assets',required=True)
P.add_argument('--strict',action='store_true',help='abort render on any nonoptional figure failure')
a=P.parse_args()
ROOT=Path(a.root); RUN=Path(a.run); OUT=Path(a.out); ASSETS=Path(a.assets)
PREV=ROOT/'PAPER_FINAL_FIGURES_ML_MPEM_20261014'
SPM=ROOT/'final_outer_test'/'evaluation'
SPP=ROOT/'C1b_final_monthly_spread_calibration'/'mean_preserving_v2'/'evaluation'
TEMPS=ROOT/'MPEM_temporal_validation_1990_2005_to_2006_2016'/'summary'
FREEZE=RUN/'final_monthly_freeze_20261013'
SRC=RUN/'final_paper_figures'
CONT=['africa','asia','europe','ice-greenland','n-america','oceania','s-america']
LABEL={'africa':'Africa','asia':'Asia','europe':'Europe','ice-greenland':'Iceland/Greenland','n-america':'N. America','oceania':'Oceania','s-america':'S. America'}
SUFF='by_initial_month_mean_log_residual_ensemble_mean_shift'
RAW='Raw WW-HYPE'; ML='ML-corrected'; MPEM='ML-corrected + MPEM'
COL={RAW:'#6b7580',ML:'#187bb2',MPEM:'#d76b36'}
MONTH=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
METRICS=['KGE','NSE','RMSE','MAE','correlation','variability_ratio','bias_ratio','CRPS','CRPSS_raw','Brier_low','Brier_high','BSS_raw_low','BSS_raw_high','spread_skill_ratio','coverage_80','coverage_90']
for name in ['main','supp','tables','logs','metadata']:(OUT/name).mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'pdf.fonttype':42,'savefig.facecolor':'white'})

def filename(kind,c):return f'forecast_{kind}_{c}_{SUFF}.parquet'
def source_path(section,kind,c):return (SPM if section=='ml' else SPP)/filename(kind,c)
def status(name,value,info=''):
    with (OUT/'logs'/'status.tsv').open('a') as w:w.write(f'{name}\t{value}\t{info.replace(chr(10)," ")}\n')
    print(name,value,info,flush=True)
def save(fig,name,area='main'):
    for extension in ['pdf','png']:
        fig.savefig(OUT/area/f'{name}.{extension}',dpi=(220 if extension=='png' else 130),bbox_inches='tight')
    plt.close(fig)
def ready():return pd.read_parquet(OUT/'tables'/'group_metrics.parquet')
def get(g,sc,metric,exp='spatial'):
    z=g[(g.scenario==sc)&(g.metric==metric)&(g.experiment==exp)].copy()
    z['value']=pd.to_numeric(z.value,errors='coerce')
    return z[np.isfinite(z.value)]
def med_iqr(g,sc,m,exp='spatial'):
    x=get(g,sc,m,exp)
    s=x.groupby('lead').value.agg(['median',lambda v:v.quantile(.25),lambda v:v.quantile(.75),'size']).reindex(range(7))
    if s['median'].isna().any():raise RuntimeError(f'Empty lead support {exp}/{sc}/{m}')
    return (s['median'].to_numpy(float),s.iloc[:,1].to_numpy(float),s.iloc[:,2].to_numpy(float),s['size'].to_numpy(int))
def line(ax,g,m,scenarios,exp='spatial',ref=None,iqr=True):
    for sc in scenarios:
        y,lo,hi,n=med_iqr(g,sc,m,exp)
        ax.plot(range(7),y,'o-',color=COL[sc],lw=1.8,ms=3.5,label=sc)
        if iqr:ax.fill_between(range(7),lo,hi,color=COL[sc],alpha=.13,lw=0)
    if ref is not None:ax.axhline(ref,color='k',ls=':',lw=.9)
    ax.set_xlabel('Lead month');ax.set_xticks(range(7));ax.grid(alpha=.18)
def heat(ax,data,title,vmin=None,vmax=None,cmap='RdBu_r',ylabel=True,annotate=False):
    x=np.asarray(data,float)
    if vmin is None:
        mx=max(.001,np.nanpercentile(abs(x),95));vmin=-mx;vmax=mx
    im=ax.imshow(x,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto',interpolation='nearest')
    ax.set_title(title);ax.set_xticks(range(7));ax.set_xlabel('Lead month')
    ax.set_yticks(range(12));ax.set_yticklabels(MONTH if ylabel else ['']*12)
    if ylabel:ax.set_ylabel('Initialization month')
    if annotate:
        for i in range(12):
            for j in range(7):
                if np.isfinite(x[i,j]):ax.text(j,i,f'{x[i,j]:.2f}',ha='center',va='center',fontsize=6)
    return im

def schema(f):
    import pyarrow.parquet as pq
    return pq.read_schema(f).names

def audit():
    required=[PREV/'tables'/'official_group_metrics.parquet',PREV/'tables'/'anomaly_LOYO_ubRMSE_by_group.parquet',PREV/'tables'/'station_coordinates.parquet',TEMPS/'MPEM_temporal_current_metrics_2006plus.parquet',TEMPS/'MPEM_temporal_calibrated_metrics_2006plus.parquet']
    for c in CONT:
        for part in [SPM,SPP]:required.extend([part/filename('metrics',c),part/filename('verification_cases',c)])
    missing=[str(f) for f in required if not f.exists()]
    geo=ASSETS/'naturalearth_lowres.geojson'
    if not geo.exists():missing.append(str(geo))
    report={'required_count':len(required),'missing':missing,'models_discovered':len(list(FREEZE.rglob('model.json'))) if FREEZE.exists() else 0,'geography':str(geo),'source_root':str(SRC)}
    (OUT/'logs'/'audit.json').write_text(json.dumps(report,indent=2))
    if missing:raise FileNotFoundError('Required files missing; see logs/audit.json: '+'; '.join(missing[:4]))
    for c in CONT:
        for d in [SPM,SPP]:
            m=schema(d/filename('metrics',c)); q=schema(d/filename('verification_cases',c))
            assert {'station_id','initial_month','lead','metric','value','product','Area','model_latitude','model_longitude'}.issubset(m),(d,c,'metrics',m)
            assert {'station_id','valid_time','valid_month','lead','qobs_specific_mmday','raw_mean','corrected_mean','raw_p10','corrected_p90'}.issubset(q),(d,c,'cases',q)
    if not {'metric','value','product','lead'}.issubset(schema(TEMPS/'MPEM_temporal_current_metrics_2006plus.parquet')):raise RuntimeError('Missing temporal metric columns')
    support_file=TEMPS/'MPEM_temporal_case_support.csv'
    if support_file.exists():
        case_support=pd.read_csv(support_file)
        n_cases=int(case_support.common_cases_2006plus.sum())
        if n_cases != 716793:raise RuntimeError(f'Strict test case support drift: expected 716793, got {n_cases}')
        print('Strict test support verified:',n_cases,flush=True)
    else:raise FileNotFoundError(f'Missing independently derived strict temporal case support: {support_file}')
    print('PREFLIGHT PASS — core files and columns; optional river names/cluster files independently audited.',flush=True)

def prepare():
    # Reuse only frozen tables from previous completed official pipeline, not old Global-PH artwork.
    shutil.copy2(PREV/'tables'/'official_group_metrics.parquet',OUT/'tables'/'group_metrics.parquet')
    shutil.copy2(PREV/'tables'/'anomaly_LOYO_ubRMSE_by_group.parquet',OUT/'tables'/'anomaly_LOYO.parquet')
    shutil.copy2(PREV/'tables'/'station_coordinates.parquet',OUT/'tables'/'coordinates.parquet')
    # Strict temporal tables independently verified in the MPEM temporal run.
    pieces=[]
    for scen,file in [(ML,'MPEM_temporal_current_metrics_2006plus.parquet'),(MPEM,'MPEM_temporal_calibrated_metrics_2006plus.parquet')]:
        d=pd.read_parquet(TEMPS/file)
        d=d[d['metric'].isin(METRICS)&d['product'].eq('corrected')].copy()
        d['experiment']='temporal';d['scenario']=scen;pieces.append(d)
        if scen==ML:
            r=pd.read_parquet(TEMPS/file);r=r[r.metric.isin(METRICS)&r['product'].eq('raw')].copy()
            r['experiment']='temporal';r['scenario']=RAW;pieces.append(r)
    temporal=pd.concat(pieces,ignore_index=True)
    temporal.to_parquet(OUT/'tables'/'temporal_metrics.parquet',index=False)
    g=ready();a=pd.read_parquet(OUT/'tables'/'anomaly_LOYO.parquet')
    if not {'delta_ub_raw','delta_ub_ml','improve_ml_vs_raw','initial_month','lead','station_id'}.issubset(a.columns):raise RuntimeError('Previous anomaly table schema invalid')
    cv=OUT/'tables'/'group_metrics.parquet'; geo=OUT/'tables'/'coordinates.parquet'
    for f in [cv,geo]:print('TABLE',f,f.stat().st_size,flush=True)
    # Canonical geometadata from official spatial metrics at L0 (Area and coordinates).
    pieces=[]
    for c in CONT:
        f=SPM/filename('metrics',c)
        d=pd.read_parquet(f,columns=['continent','station_id','subid','Area','model_latitude','model_longitude','initial_month','lead','metric','product'])
        d=d[(d.lead==0)&(d.initial_month==1)&(d.metric=='KGE')&(d['product']=='corrected')].drop_duplicates(['continent','station_id','subid'])
        pieces.append(d[['continent','station_id','subid','Area','model_latitude','model_longitude']])
    meta=pd.concat(pieces,ignore_index=True);meta['station_id']=meta.station_id.astype(str);meta['subid']=meta.subid.astype(str)
    meta.to_parquet(OUT/'tables'/'station_area_coordinates.parquet',index=False)
    # Locate canonical cluster file rather than assuming columns.
    direct=RUN/'hydrocluster_station_assignments.csv'
    candidates=[direct] if direct.exists() else list(RUN.rglob('hydrocluster_station_assignments.csv'))
    if not candidates:
        status('CLUSTERS','MISSING','No hydrocluster_station_assignments.csv under RUN; Fig09 needs manual path')
    else:
        clusters=pd.read_csv(candidates[0]); col=next((x for x in ['display_cluster','hydrocluster_display','cluster_display','cluster','cluster_id','hydrocluster','hydro_cluster'] if x in clusters.columns),None)
        idcol=next((x for x in ['station_id','station','Station_ID'] if x in clusters.columns),None)
        if col and idcol:
            keycols=[idcol,col]+(['continent'] if 'continent' in clusters.columns else [])
            cc=clusters[keycols].rename(columns={idcol:'station_id',col:'cluster'}).copy()
            cc['station_id']=cc.station_id.astype(str)
            if 'continent' in cc.columns:
                cc=cc.drop_duplicates(['continent','station_id'])
            else:cc=cc.drop_duplicates('station_id')
            vals=pd.to_numeric(cc.cluster,errors='coerce')
            if set(vals.dropna().astype(int).unique())==set(range(0,15)) and col!='display_cluster':
                status('CLUSTER_LABELS','WARNING',f'Cluster identifiers appear to be 0–14, not necessarily display labels; inspect and provide relabeling before publication')
            elif not set(vals.dropna().astype(int).unique()).issubset(set(range(1,16))):
                status('CLUSTER_LABELS','WARNING',f'Unexpected cluster identifiers in {candidates[0]}')
            cc.to_parquet(OUT/'tables'/'station_cluster.parquet',index=False)
            status('CLUSTERS','OK',f'{len(cc)} station IDs; column {col}; source {candidates[0]}')
        else:status('CLUSTERS','NEEDS_REVIEW',f'Actual columns: {list(clusters.columns)}')
    status('PREPARE','OK',f'{len(g):,} spatial metric rows; {len(temporal):,} strict temporal rows')

def loadworld():
    # Bundled public-domain Natural Earth boundaries: no cartopy/geopandas needed on Freja.
    data=json.loads((ASSETS/'naturalearth_lowres.geojson').read_text())
    polys=[]
    for f in data['features']:
        geom=f.get('geometry') or {}
        if geom.get('type')=='Polygon':
            polys.extend([np.asarray(geom['coordinates'][0],float)])
        elif geom.get('type')=='MultiPolygon':
            polys.extend([np.asarray(p[0],float) for p in geom['coordinates']])
    return polys

def world(ax,world,face='#f5f6f6',edge='#abb5b9'):
    from matplotlib.collections import PolyCollection
    ax.add_collection(PolyCollection(world,facecolor=face,edgecolor=edge,linewidth=.38,zorder=0))
    ax.set_xlim(-180,180);ax.set_ylim(-60,85);ax.set_xlabel('Longitude');ax.set_ylabel('Latitude')
    ax.set_aspect('auto');ax.grid(alpha=.10,linewidth=.4)

def paired(g,metric,sc_a=RAW,sc_b=ML,experiment='spatial'):
    idc=['continent','station_id','subid','initial_month','lead']
    x=get(g,sc_a,metric,experiment)[idc+['value']].rename(columns={'value':'a'}).copy()
    y=get(g,sc_b,metric,experiment)[idc+['value']].rename(columns={'value':'b'}).copy()
    for f in [x,y]:f['station_id']=f.station_id.astype(str);f['subid']=f.subid.astype(str)
    z=x.merge(y,on=idc,how='inner',validate='one_to_one')
    if not len(z):raise RuntimeError(f'Paired supports empty: {metric} {sc_a}/{sc_b}')
    return z

def station_change(g,metric,transform):
    x=paired(g,metric);x['gain']=transform(x.a.to_numpy(float),x.b.to_numpy(float))
    x=x[np.isfinite(x.gain)]
    return x.groupby(['continent','station_id','subid'],as_index=False).gain.median()

def fig01():
    # Never reconstruct/relabel the existing publication-grade hydrocluster figure.
    ps=list(SRC.rglob('Fig01*hydrocluster*.pdf'))+list(SRC.rglob('Fig01*hydrocluster*.png'))
    ps+=list(SRC.rglob('Fig01*regionalization*.pdf'))
    ps=sorted(set(ps),key=lambda x:(x.suffix!='.pdf',len(x.name)))
    if not ps:
        bundled=ASSETS/'Fig01_hydrocluster_regionalization_existing.png'
        if bundled.exists():ps=[bundled]
        else:raise FileNotFoundError('Existing Fig01 artwork absent from RUN/final_paper_figures and bundle')
    from shutil import copyfile
    selected=ps[0];ext=selected.suffix.lower()
    copyfile(selected,OUT/'main'/('Fig01_hydroclusters_split_FINAL_v1'+ext))
    (OUT/'metadata'/'Fig01_source.txt').write_text(str(selected)+'\n')
    if ext=='.pdf':
        png=next((p for p in ps if p.suffix.lower()=='.png'),None)
        if png:copyfile(png,OUT/'main'/'Fig01_hydroclusters_split_FINAL_v1.png')
    else:
        img=plt.imread(selected);h,w=img.shape[:2]
        f=plt.figure(figsize=(w/150,h/150));axi=f.add_axes([0,0,1,1]);axi.imshow(img);axi.axis('off');f.savefig(OUT/'main'/'Fig01_hydroclusters_split_FINAL_v1.pdf',dpi=150);plt.close(f)
    status('Fig01','OK',str(selected))

def fig02(g):
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for axis,m in zip(ax.flat,['KGE','correlation','RMSE','MAE']):
        line(axis,g,m,[RAW,ML]);axis.set_title({'correlation':'Pearson correlation','KGE':'Kling–Gupta efficiency','RMSE':'RMSE (mm day$^{-1}$)','MAE':'MAE (mm day$^{-1}$)'}[m])
    ax[0,0].legend(loc='best',frameon=False)
    fig.suptitle('Deterministic performance at unseen stations (shading: groupwise IQR)')
    save(fig,'Fig02_deterministic_IQR')

def fig03():
    g=pd.read_parquet(OUT/'tables'/'temporal_metrics.parquet')
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for i,(metric,ref) in enumerate([('KGE',None),('CRPSS_raw',0),('spread_skill_ratio',1),('coverage_90',.90)]):
        aa=ax.flat[i];sc=[RAW,ML] if metric=='KGE' else ([ML,MPEM] if metric in ['spread_skill_ratio','coverage_90'] else [ML,MPEM])
        line(aa,g,metric,sc,'temporal',ref);aa.set_title({'KGE':'KGE: raw and ML','CRPSS_raw':'CRPSS vs raw','spread_skill_ratio':'Spread–skill ratio','coverage_90':'90% central-interval coverage'}[metric])
    ax[0,0].legend(frameon=False,fontsize=8);ax[1,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Strict unseen-station and unseen-year validation: training <2006; verifying 2006–2016')
    save(fig,'Fig03_strict_temporal_validation')

def fig04():
    x=pd.read_parquet(OUT/'tables'/'anomaly_LOYO.parquet')
    fig,axs=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'width_ratios':[1.6,1]},layout='constrained')
    pos=np.arange(7); raw=[x[x.lead==l].delta_ub_raw.dropna().values for l in range(7)]
    ml=[x[x.lead==l].delta_ub_ml.dropna().values for l in range(7)]
    for dat,offset,color in [(raw,-.18,COL[RAW]),(ml,.18,COL[ML])]:
        bb=axs[0].boxplot(dat,positions=pos+offset,widths=.33,showfliers=False,patch_artist=True,whis=[10,90])
        for p in bb['boxes']:p.set_facecolor(color);p.set_alpha(.65)
        for line0 in bb['medians']:line0.set_color('black');line0.set_linewidth(1.1)
    axs[0].axhline(0,color='black',ls=':',lw=1);axs[0].set_xticks(range(7));axs[0].set_xticklabels(range(7))
    axs[0].set_ylabel('$ubRMSE_{clim,LOYO}-ubRMSE_{forecast}$ (mm day$^{-1}$)');axs[0].set_title('(a) Interannual anomaly skill by lead')
    axs[0].legend(handles=[Patch(facecolor=COL[RAW],label=RAW),Patch(facecolor=COL[ML],label=ML)],frameon=False)
    heatdata=x.groupby(['initial_month','lead']).improve_ml_vs_raw.median().unstack('lead').reindex(index=range(1,13),columns=range(7))
    im=heat(axs[1],heatdata,'(b) ML improvement over raw in ubRMSE');fig.colorbar(im,ax=axs[1],shrink=.75,label='ubRMSE raw − ML (mm day$^{-1}$)')
    fig.suptitle('Anomaly skill against observed leave-one-year-out monthly climatology')
    save(fig,'Fig04_anomaly_LOYO_boxplot_heatmap')

def fig05(g):
    fig,ax=plt.subplots(2,2,figsize=(11.5,7.4),layout='constrained')
    for j,(m,ref) in enumerate([('CRPSS_raw',0),('spread_skill_ratio',1),('coverage_80',.8),('coverage_90',.9)]):
        sc=[ML,MPEM] if m=='CRPSS_raw' else [RAW,ML,MPEM]
        line(ax.flat[j],g,m,sc,ref=ref)
        ax.flat[j].set_title({'CRPSS_raw':'CRPSS relative to raw','spread_skill_ratio':'Spread–skill ratio','coverage_80':'80% interval coverage','coverage_90':'90% interval coverage'}[m])
    ax[0,0].legend(frameon=False,fontsize=8);ax[0,1].legend(frameon=False,fontsize=8)
    fig.suptitle('Ensemble location correction and physically constrained MPEM modulation')
    save(fig,'Fig05_probabilistic_MPEM_reliability')

def fig06():
    # Strict CRPS′ definition: MQ from distinct observed valid-time observations for each station×calendar month.
    p=OUT/'tables'/'seasonal_crpsprime_groups.parquet'
    if not p.exists():raise FileNotFoundError(str(p))
    d=pd.read_parquet(p)
    fig,axs=plt.subplots(1,3,figsize=(15,4.7),layout='constrained',gridspec_kw={'width_ratios':[1.15,1.15,1]})
    for i,sc in enumerate([RAW,ML]):
        y=d[d.scenario==sc].groupby(['initial_month','lead']).crpsprime.median().reset_index()
        for m in range(1,13):
            z=y[y.initial_month==m].sort_values('lead')
            if len(z)!=7:continue
            # x is unwrapped valid calendar month 1...18, retaining initialization trajectories.
            xx=m+z.lead.to_numpy(int)
            axs[i].plot(xx,z.crpsprime.to_numpy(float),'-o',ms=2,lw=1.05,label=MONTH[m-1],alpha=.8)
        axs[i].set_title(f'({chr(97+i)}) {sc}');axs[i].set_xlabel('Forecast valid month (unwrapped)')
        axs[i].set_xticks(range(1,19,2));axs[i].set_xticklabels([MONTH[(x-1)%12] for x in range(1,19,2)])
        axs[i].set_ylabel(r'Median CRPS$\prime$');axs[i].grid(alpha=.13)
    vals=d.groupby(['scenario','initial_month','lead']).crpsprime.median().unstack('scenario').reset_index()
    vals['gain']=vals[ML]-vals[RAW]
    h=vals.pivot(index='initial_month',columns='lead',values='gain').reindex(index=range(1,13),columns=range(7))
    im=heat(axs[2],h,r'(c) CRPS$\prime$ improvement',vmin=-.25,vmax=.25,annotate=True)
    fig.colorbar(im,ax=axs[2],shrink=.7,label='ML − raw (positive = better)')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=12,fontsize=7,frameon=False,bbox_to_anchor=(.43,-.07))
    fig.suptitle(r'Initialization-dependent forecast skill: CRPS$\prime$ = 1 − CRPS/MQ, MQ > 0.01')
    save(fig,'Fig06_seasonal_CRPSp_FINAL')

def fig07(g):
    z1=station_change(g,'KGE',lambda x,y:y-x).rename(columns={'gain':'Delta KGE'})
    z2=station_change(g,'RMSE',lambda x,y:np.where(x>0,1-y/x,np.nan)).rename(columns={'gain':'RMSE skill'})
    z3=station_change(g,'CRPS',lambda x,y:np.where(x>0,1-y/x,np.nan)).rename(columns={'gain':'CRPS skill'})
    p=z1.merge(z2,on=['continent','station_id','subid']).merge(z3,on=['continent','station_id','subid'])
    m=pd.read_parquet(OUT/'tables'/'station_area_coordinates.parquet');p=p.merge(m,on=['continent','station_id','subid'],how='inner')
    p.to_parquet(OUT/'tables'/'spatial_station_skill.parquet',index=False)
    p=p[np.isfinite(p.model_longitude)&np.isfinite(p.model_latitude)&p.model_longitude.between(-180,180)&p.model_latitude.between(-90,90)]
    if p.duplicated(['continent','station_id','subid']).any():raise RuntimeError('Map would plot duplicate station identities')
    w=loadworld();fig,axs=plt.subplots(3,1,figsize=(13,11.7),layout='constrained')
    for ax,(m,title) in zip(axs,[('Delta KGE','(a) KGE improvement'),('RMSE skill','(b) Relative RMSE skill'),('CRPS skill','(c) Relative CRPS skill')]):
        world(ax,w);vv=p[m].to_numpy(float);d=max(.12,float(np.nanpercentile(abs(vv),90)))
        points=ax.scatter(p.model_longitude,p.model_latitude,c=vv,s=6,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-d,vcenter=0,vmax=d),linewidths=0,zorder=3,rasterized=True)
        ax.set_title(title+f' (n={len(vv):,})');fig.colorbar(points,ax=ax,fraction=.025,pad=.01,label=f'{m}  (positive = improved)')
    fig.suptitle('Spatial generalization at unseen stations: paired station-level skill scores')
    save(fig,'Fig07_world_skill_maps')

def fig08():
    f=OUT/'tables'/'extreme_case_groups.parquet'
    if not f.exists():raise FileNotFoundError(f)
    d=pd.read_parquet(f)
    fig,axs=plt.subplots(2,2,figsize=(11.5,7.5),layout='constrained')
    for row,(event,title) in enumerate([('low','Low flows'),('high','High flows')]):
        a0=axs[row,0];a1=axs[row,1]
        for scenario in [RAW,ML,MPEM]:
            z=d[d.scenario==scenario]
            y=z.groupby('lead')[f'Brier_{event}'].median().reindex(range(7))
            a0.plot(range(7),y,'o-',label=scenario,color=COL[scenario],lw=1.8,ms=3)
        a0.set_title(f'{title}: Brier score');a0.set_xlabel('Lead month');a0.set_xticks(range(7));a0.grid(alpha=.15)
        for scenario in [RAW,ML]:
            z=d[d.scenario==scenario];y=z.groupby('lead')[f'RMSE_{event}'].median().reindex(range(7))
            a1.plot(range(7),y,'o-',label=scenario,color=COL[scenario],lw=1.8,ms=3)
        a1.set_title(f'{title}: event-conditional RMSE');a1.set_xlabel('Lead month');a1.set_xticks(range(7));a1.grid(alpha=.15)
    axs[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Event probabilities and error magnitude for low and high streamflow')
    save(fig,'Fig08_flow_extremes_skill')

def fig09(g):
    cf=OUT/'tables'/'station_cluster.parquet'
    if not cf.exists():raise FileNotFoundError('Canonical hydrocluster assignment table missing')
    clu=pd.read_parquet(cf)
    join=['continent','station_id'] if 'continent' in clu.columns else ['station_id']
    k=get(g,ML,'KGE');k=k.merge(clu,on=join,how='left',validate='many_to_one')
    d=get(g,ML,'CRPSS_raw');d=d.merge(clu,on=join,how='left',validate='many_to_one')
    if d.cluster.isna().mean()>.15 or k.cluster.isna().mean()>.15:
        raise RuntimeError(f'Cluster join incomplete: KGE={k.cluster.isna().mean():.1%}, CRPSS={d.cluster.isna().mean():.1%}')
    kl0=k[k.lead==0].groupby(['continent','station_id','cluster'],as_index=False).value.median()
    cl=sorted(d.cluster.dropna().unique(),key=lambda v:float(v) if str(v).replace('.','',1).isdigit() else str(v))
    fig,ax=plt.subplots(2,2,figsize=(13,8.1),layout='constrained')
    contgroups=[kl0[kl0.continent==c].value.values for c in CONT]
    ax[0,0].boxplot(contgroups,showfliers=False,whis=[10,90]);ax[0,0].set_xticks(range(1,8));ax[0,0].set_xticklabels([LABEL[c] for c in CONT],rotation=25,ha='right');ax[0,0].axhline(0,color='black',ls=':');ax[0,0].set_title('(a) ML-corrected KGE by continent, lead 0')
    clgroups=[kl0[kl0.cluster==c].value.values for c in cl]
    ax[0,1].boxplot(clgroups,showfliers=False,whis=[10,90]);ax[0,1].set_xticks(range(1,len(cl)+1));ax[0,1].set_xticklabels([str(x) for x in cl]);ax[0,1].axhline(0,color='black',ls=':');ax[0,1].set_title('(b) ML-corrected KGE by hydrocluster, lead 0')
    zz=d.groupby(['continent','lead']).value.median().unstack('lead').reindex(index=CONT,columns=range(7))
    im=ax[1,0].imshow(zz.values,aspect='auto',cmap='RdBu_r',vmin=-.4,vmax=.4);ax[1,0].set_yticks(range(7));ax[1,0].set_yticklabels([LABEL[c] for c in CONT]);ax[1,0].set_xticks(range(7));ax[1,0].set_xlabel('Lead month');ax[1,0].set_title('(c) CRPSS by continent');fig.colorbar(im,ax=ax[1,0],shrink=.8)
    hh=d.groupby(['cluster','lead']).value.median().unstack('lead').reindex(index=cl,columns=range(7))
    im2=ax[1,1].imshow(hh.values,aspect='auto',cmap='RdBu_r',vmin=-.4,vmax=.4);ax[1,1].set_yticks(range(len(cl)));ax[1,1].set_yticklabels([str(x) for x in cl]);ax[1,1].set_xticks(range(7));ax[1,1].set_xlabel('Lead month');ax[1,1].set_title('(d) CRPSS by hydrocluster');fig.colorbar(im2,ax=ax[1,1],shrink=.8)
    fig.suptitle('Hydrological and geographical heterogeneity in spatial transfer')
    save(fig,'Fig09_hydrocluster_continent_skill')

def alluvial(ax,tab,title,labels):
    # A deterministic alluvial geometry where the ribbon widths exactly conserve station counts.
    left=tab.sum(axis=1).astype(float);right=tab.sum(axis=0).astype(float)
    total=left.sum();gap=.025
    n=len(labels);actual=.92-gap*(n-1)
    lt=left/total*actual;rt=right/total*actual
    leftbot=np.cumsum([0]+[v+gap for v in lt.iloc[:-1]])
    rightbot=np.cumsum([0]+[v+gap for v in rt.iloc[:-1]])
    lc=[leftbot[i] for i in range(n)];rc=[rightbot[i] for i in range(n)]
    palette=plt.get_cmap('Set2')(np.linspace(0,1,n))
    for i in range(n):
        ax.add_patch(Rectangle((0,leftbot[i]),.12,lt.iloc[i],facecolor=palette[i],edgecolor='white',lw=.3))
        ax.text(-.02,leftbot[i]+lt.iloc[i]/2,labels[i],ha='right',va='center',fontsize=8)
        ax.add_patch(Rectangle((.88,rightbot[i]),.12,rt.iloc[i],facecolor=palette[i],edgecolor='white',lw=.3))
        ax.text(1.02,rightbot[i]+rt.iloc[i]/2,labels[i],ha='left',va='center',fontsize=8)
    for i in range(n):
        for j in range(n):
            count=tab.iloc[i,j]
            if count<=0:continue
            thick=count/total*actual; y0=lc[i];y1=rc[j];lc[i]+=thick;rc[j]+=thick
            vs=[(0.12,y0),(.38,y0),(.62,y1),(.88,y1),(.88,y1+thick),(.62,y1+thick),(.38,y0+thick),(.12,y0+thick),(0.12,y0)]
            codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MplPath(vs,codes),facecolor=palette[i],edgecolor='none',alpha=.54))
    ax.text(.03,-.04,'Before',ha='left');ax.text(.96,-.04,'After',ha='right');ax.set_title(title);ax.set_xlim(-.15,1.15);ax.set_ylim(-.075,1.02);ax.axis('off')

def fig10(g):
    # Fixed, interpretable classes. One station = one flow; lead 0, median across all initializations.
    k=paired(g,'KGE');k=k[k.lead==0].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    bounds=[-np.inf,-.41,0,.3,.6,np.inf];labels=['Very poor','Poor','Fair','Good','Very good']
    k['left']=pd.cut(k.a,bounds,labels=labels);k['right']=pd.cut(k.b,bounds,labels=labels)
    t1=pd.crosstab(k.left,k.right).reindex(index=labels,columns=labels,fill_value=0)
    s=paired(g,'spread_skill_ratio',ML,MPEM);s=s[s.lead==0].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    b=[-np.inf,.5,.8,1.2,np.inf];classes=['SSR <0.5','0.5–0.8','0.8–1.2','SSR >1.2']
    s['left']=pd.cut(s.a,b,labels=classes);s['right']=pd.cut(s.b,b,labels=classes)
    t2=pd.crosstab(s.left,s.right).reindex(index=classes,columns=classes,fill_value=0)
    fig,axs=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    alluvial(axs[0],t1,f'(a) Raw → ML: KGE, n={len(k):,} stations',labels)
    alluvial(axs[1],t2,f'(b) ML → MPEM: SSR, n={len(s):,} stations',classes)
    t1.to_csv(OUT/'tables'/'transition_KGE_lead0.csv');t2.to_csv(OUT/'tables'/'transition_SSR_lead0.csv')
    fig.suptitle('Performance-class transitions at spatially unseen stations (lead 0)')
    save(fig,'Fig10_performance_transitions')

def fig11():
    path=OUT/'tables'/'shap_values_sample.parquet'
    if not path.exists():raise FileNotFoundError('SHAP must complete before Figure 11')
    d=pd.read_parquet(path)
    if len(d)==0:raise RuntimeError('Empty native SHAP table')
    # All values absolute native TreeSHAP contributions to the trained log-residual prediction.
    family=d.groupby(['initial_month','family']).abs_shap.mean().unstack('family').fillna(0).reindex(range(1,13))
    feat=d.groupby('feature').abs_shap.mean().sort_values(ascending=False).head(12)
    fig,ax=plt.subplots(1,2,figsize=(13,5.7),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
    im=ax[0].imshow(family.T.to_numpy(),aspect='auto',cmap='viridis');ax[0].set_yticks(range(len(family.columns)));ax[0].set_yticklabels(family.columns);ax[0].set_xticks(range(12));ax[0].set_xticklabels(MONTH,rotation=45);ax[0].set_title('(a) Grouped mean |TreeSHAP| by initialization')
    fig.colorbar(im,ax=ax[0],shrink=.75,label='Mean |contribution| (log-residual units)')
    ax[1].barh(range(len(feat)),feat.iloc[::-1].values,color='#367ba3');ax[1].set_yticks(range(len(feat)));ax[1].set_yticklabels(feat.index[::-1]);ax[1].set_title('(b) Leading individual predictors');ax[1].set_xlabel('Mean absolute TreeSHAP contribution')
    fig.suptitle('Predictor contributions to the ML location correction (associational, not causal)')
    save(fig,'Fig11_feature_importance_TreeSHAP')

def fig12():
    df=pd.read_parquet(OUT/'tables'/'annual_cycle_selected.parquet')
    tab=pd.read_csv(OUT/'tables'/'annual_cycle_selection.csv')
    if tab.empty:raise RuntimeError('No objectively eligible representative stations')
    n=min(6,len(tab));world0=loadworld()
    fig=plt.figure(figsize=(14,3.1*n+3));grid=fig.add_gridspec(n+1,2,height_ratios=[1.45]+[1]*n,hspace=.52,wspace=.17)
    mapax=fig.add_subplot(grid[0,:]);world(mapax,world0,edge='#b1b6ba')
    for j,(_,p) in enumerate(tab.head(n).iterrows()):
        # Symbol size reflects upstream drainage area logarithmically; station number is only a label.
        sym_size=np.clip(18+15*np.log10(max(float(p.Area),1)),25,125)
        mapax.scatter(p.model_longitude,p.model_latitude,color='#ed6b40',s=sym_size,edgecolors='k',linewidths=.3,zorder=4)
        mapax.text(p.model_longitude+4,p.model_latitude+3,str(j+1),fontsize=10,fontweight='bold')
    mapax.set_title('(a) Locations of selected unseen subbasins')
    for j,(_,site) in enumerate(tab.head(n).iterrows()):
        x=df[(df.continent==site.continent)&(df.station_id.astype(str)==str(site.station_id))&(df.subid.astype(str)==str(site.subid))]
        for k,lead in enumerate([0,6]):
            ax=fig.add_subplot(grid[j+1,k]);z=x[x.lead==lead]
            if len(z)!=12:raise RuntimeError(f'Incomplete cycle for {site.station_id} lead {lead}')
            z=z.sort_values('valid_month');months=np.arange(1,13)
            ax.plot(months,z.obs,'k-',lw=2,label='Observed')
            ax.plot(months,z.raw_mean,color=COL[RAW],lw=1.6,label=RAW)
            ax.plot(months,z.ml_mean,color=COL[ML],lw=1.9,label='ML / MPEM mean')
            ax.fill_between(months,z.raw_p10.to_numpy(float),z.raw_p90.to_numpy(float),color=COL[RAW],alpha=.14,label='Raw P10–P90')
            ax.fill_between(months,z.mpem_p10.to_numpy(float),z.mpem_p90.to_numpy(float),color=COL[MPEM],alpha=.19,label='MPEM P10–P90')
            ax.plot(months,z.ml_p10,color=COL[ML],ls=':',lw=.9);ax.plot(months,z.ml_p90,color=COL[ML],ls=':',lw=.9,label='ML P10/P90')
            ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=7)
            ax.grid(alpha=.13);ax.set_ylabel('Specific flow (mm day$^{-1}$)');ax.set_title(f'{j+1}. {LABEL[site.continent]} | cluster {site.cluster} | upstream area {site.Area:,.0f} km² | L{lead}',fontsize=9)
    handles,labels=fig.axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False,fontsize=8,bbox_to_anchor=(.50,-.012))
    fig.suptitle('Annual streamflow cycles: ML location correction and MPEM spread modulation',y=.994,fontsize=13)
    save(fig,'Fig12_representative_cycles_area_map')

def supplementary(g):
    # S01: keep original, rigorously labelled as 1990–2016 observation completeness.
    paths=list(SRC.rglob('*data_availability*FINAL.pdf'))+list(SRC.rglob('*observation*completeness*.pdf'))
    if not paths:
        bundled=ASSETS/'FigS01_original_observation_support.png'
        if not bundled.exists():raise FileNotFoundError('Original observation-support artwork unavailable')
        img=plt.imread(bundled);h,w=img.shape[:2];f=plt.figure(figsize=(w/150,h/150));axi=f.add_axes([0,0,1,1]);axi.imshow(img);axi.axis('off');f.savefig(OUT/'supp'/'FigS01_observation_support.pdf',dpi=150);plt.close(f)
    else:shutil.copy2(paths[0],OUT/'supp'/'FigS01_observation_support.pdf')

def supp02(g):
    f0=[]
    for metric,fun in [('correlation',lambda x,y:y-x),('variability_ratio',lambda x,y:abs(x-1)-abs(y-1)),('bias_ratio',lambda x,y:abs(x-1)-abs(y-1))]:
        x=paired(g,metric);x['v']=fun(x.a,x.b)
        x=x.groupby(['initial_month','lead']).v.median().unstack('lead').reindex(index=range(1,13),columns=range(7));f0.append(x)
    fig,ax=plt.subplots(1,3,figsize=(13.2,5.0),layout='constrained')
    for axs,df,title in zip(ax,f0,['Δ correlation','Improvement in |α − 1|','Improvement in |β − 1|']):
        im=heat(axs,df,title,annotate=False);fig.colorbar(im,ax=axs,shrink=.7)
    fig.suptitle('Initialization-dependent KGE-component responses (positive = closer to ideal)')
    save(fig,'FigS02_KGE_components_month_lead','supp')

def supp03(g):
    pairs=[('KGE',lambda a,b:b-a,'ΔKGE'),('CRPS',lambda a,b:np.where(a>0,1-b/a,np.nan),'CRPSS')]
    w=loadworld();fig,axs=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    m=pd.read_parquet(OUT/'tables'/'station_area_coordinates.parquet')
    for row,(metric,fun,label) in enumerate(pairs):
        x=paired(g,metric);x['v']=fun(x.a,x.b);x=x[np.isfinite(x.v)]
        for col,lead in enumerate([0,6]):
            z=x[x.lead==lead].groupby(['continent','station_id','subid'],as_index=False).v.median().merge(m,on=['continent','station_id','subid'])
            aa=axs[row,col];world(aa,w);d=max(.15,float(np.nanpercentile(abs(z.v),90)));sc=aa.scatter(z.model_longitude,z.model_latitude,c=z.v,s=5,cmap='RdBu_r',vmin=-d,vmax=d,rasterized=True)
            aa.set_title(f'{label}, lead {lead} (n={len(z)})');fig.colorbar(sc,ax=aa,shrink=.7)
    fig.suptitle('Lead-specific spatial skill gains')
    save(fig,'FigS03_spatial_skill_lead_comparison','supp')

def supp04():
    # NO guessing river names. Requires documented station↔river crosswalk in OUT/metadata.
    cross=OUT/'metadata'/'verified_large_river_station_crosswalk.csv'
    if not cross.exists():raise FileNotFoundError('Verified river-station crosswalk unavailable; intentional optional skip')
    sel=pd.read_csv(cross);base=pd.read_parquet(OUT/'tables'/'annual_cycle_candidates.parquet')
    # Large-river stations independently pass the SAME observed-completeness requirement.
    sc=base.groupby(['continent','station_id','subid','lead']).agg(months=('valid_month','nunique'),min_years=('n_years','min')).reset_index()
    valid=sc[(sc.months==12)&(sc.min_years>=12)].groupby(['continent','station_id','subid']).lead.nunique().reset_index(name='lead_count')
    valid=valid[valid.lead_count==2]
    base=base.merge(valid[['continent','station_id','subid']],on=['continent','station_id','subid'],how='inner')
    sel['station_id']=sel.station_id.astype(str);base['station_id']=base.station_id.astype(str)
    needed={'continent','station_id','river_name'}
    if not needed.issubset(sel):raise ValueError(f'Crosswalk requires {needed}')
    x=base.merge(sel,on=['continent','station_id'],how='inner')
    if x.empty:raise RuntimeError('No large river has verified cycles in current selected-station table')
    # Explicit: only dataset-backed, truly eligible named rivers.
    names=sorted(x.river_name.dropna().unique())[:8]
    fig,axs=plt.subplots(len(names),1,figsize=(11,2.15*len(names)),layout='constrained',squeeze=False)
    for ax,name in zip(axs[:,0],names):
        z=x[(x.river_name==name)&(x.lead==0)].sort_values('valid_month')
        if len(z)!=12:continue
        ax.plot(z.valid_month,z.obs,'k-',lw=2,label='Observed');ax.plot(z.valid_month,z.raw_mean,color=COL[RAW]);ax.plot(z.valid_month,z.ml_mean,color=COL[ML]);ax.fill_between(z.valid_month,z.mpem_p10,z.mpem_p90,color=COL[MPEM],alpha=.2)
        ax.set_title(name);ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH)
    save(fig,'FigS04_large_rivers_annual_cycles','supp')

def supp05():
    d=pd.read_parquet(OUT/'tables'/'shap_values_sample.parquet')
    if 'cluster' not in d or d.cluster.notna().sum()<100:raise RuntimeError('Insufficient cluster IDs in SHAP sample')
    p=d.dropna(subset=['cluster']).groupby(['cluster','family']).abs_shap.mean().unstack(fill_value=0)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');im=ax.imshow(p.to_numpy(),aspect='auto',cmap='viridis');ax.set_xticks(range(len(p.columns)));ax.set_xticklabels(p.columns,rotation=30,ha='right');ax.set_yticks(range(len(p)));ax.set_yticklabels(p.index);ax.set_xlabel('Feature family');ax.set_ylabel('Hydrological cluster');fig.colorbar(im,ax=ax,label='Mean |SHAP|');ax.set_title('ML predictor contributions across hydrological clusters');save(fig,'FigS05_SHAP_cluster_detail','supp')

def supp06(g):
    tg=pd.read_parquet(OUT/'tables'/'temporal_metrics.parquet');fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col,exp in enumerate(['spatial','temporal']):
        for row,metric in enumerate(['spread_skill_ratio','Brier_low']):
            aa=ax[row,col];line(aa,g if exp=='spatial' else tg,metric,[ML,MPEM],exp,ref=1 if row==0 else None);aa.set_title(f'{exp.capitalize()} — {metric}')
    ax[0,0].legend(frameon=False);fig.suptitle('MPEM reliability and low-flow trade-offs under spatial and temporal assessment');save(fig,'FigS06_MPEM_robustness','supp')

def supp07(g):
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,m in zip(axs,['KGE','CRPSS_raw']):
        x=get(g,ML,m).groupby(['initial_month','lead']).value.median().unstack('lead').reindex(index=range(1,13),columns=range(7))
        im=heat(ax,x,m+' by initialization and lead',vmin=-.6 if m=='KGE' else -.3,vmax=.6 if m=='KGE' else .5);fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('Supplementary seasonality for the frozen ML-corrected model');save(fig,'FigS07_seasonal_ablations','supp')

# -------------------- V2 editorial and scientific overrides --------------------
# This section is injected before the FIGS registry in master_figures_v2.py.
_orig_save_v1 = save

def save(fig,name,area='main'):
    """Publication artwork: no figure-level title inside artwork; caption lives in LaTeX."""
    label=getattr(fig,'_suptitle',None)
    if label is not None:
        label.remove()
        fig._suptitle=None
    _orig_save_v1(fig,name,area)


def _v2_verified_polygons():
    import geopandas as gpd
    path=OUT/'metadata'/'upstream_basins_verified.gpkg'
    if not path.exists():raise FileNotFoundError(f'Missing VERIFIED cumulative upstream polygons: {path}')
    g=gpd.read_file(path,layer='watersheds').to_crs('EPSG:4326')
    for k in ['continent','station_id','target_subid']:g[k]=g[k].astype(str)
    return g


def _v2_plot_polygon(ax,geom,color,alpha=.45):
    from matplotlib.patches import Polygon
    from shapely.geometry import Polygon as Sp
    polys=[geom] if isinstance(geom,Sp) else list(geom.geoms)
    for p in polys:
        if not hasattr(p,'exterior'):continue
        pts=np.asarray(p.exterior.coords,dtype=float)
        if len(pts)<3:continue
        ax.add_patch(Polygon(pts,closed=True,facecolor=color,edgecolor='#30353a',linewidth=.4,alpha=alpha,zorder=4))


def fig08():
    d=pd.read_parquet(OUT/'tables'/'extreme_case_groups.parquet')
    fig,axs=plt.subplots(2,2,figsize=(11.8,7.0),layout='constrained')
    for row,(evt,lab) in enumerate([('low','Low-flow events'),('high','High-flow events')]):
        for scenario in [RAW,ML,MPEM]:
            z=d[d.scenario==scenario].groupby('lead')[f'Brier_{evt}'].median().reindex(range(7))
            axs[row,0].plot(range(7),z,'o-',lw=1.7,ms=3.2,color=COL[scenario],label=scenario)
        for scenario in [RAW,ML]:
            z=d[d.scenario==scenario].groupby('lead')[f'RMSE_{evt}'].median().reindex(range(7))
            axs[row,1].plot(range(7),z,'o-',lw=1.7,ms=3.2,color=COL[scenario],label=scenario)
        axs[row,0].set_title(f'({chr(97+row*2)}) {lab}: Brier score (lower is better)')
        axs[row,1].set_title(f'({chr(98+row*2)}) {lab}: conditional RMSE')
        for j in [0,1]:
            ax=axs[row,j];ax.set_xlabel('Lead month');ax.set_xticks(range(7));ax.grid(alpha=.18)
    axs[0,0].legend(ncol=1,fontsize=8,frameon=False,loc='best')
    from matplotlib.lines import Line2D
    _rmse_handles = [
        Line2D([0],[0],color=COL[RAW],lw=1.7,marker='o',markersize=3,label='Raw WW-HYPE'),
        Line2D([0],[0],color=COL[ML],lw=1.7,marker='o',markersize=3,label='ML = ML + MPEM (RMSE)')
    ]
    axs[0,1].legend(handles=_rmse_handles,loc='lower right',fontsize=8,
                     frameon=True,framealpha=.92,facecolor='white',edgecolor='#dddddd')
    save(fig,'Fig08_flow_extremes_skill')


def fig10(g):
    k=paired(g,'KGE');k=k[k.lead==0].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    bounds=[-np.inf,-.41,0,.3,.6,np.inf];labels=['Very poor','Poor','Fair','Good','Very good']
    k['left']=pd.cut(k.a,bounds,labels=labels);k['right']=pd.cut(k.b,bounds,labels=labels)
    t1=pd.crosstab(k.left,k.right).reindex(index=labels,columns=labels,fill_value=0)
    s=paired(g,'spread_skill_ratio',ML,MPEM);s=s[s.lead==0].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    bounds2=[-np.inf,.5,.8,1.2,np.inf];cl=['SSR <0.5','0.5–0.8','0.8–1.2','SSR >1.2']
    s['left']=pd.cut(s.a,bounds2,labels=cl);s['right']=pd.cut(s.b,bounds2,labels=cl)
    t2=pd.crosstab(s.left,s.right).reindex(index=cl,columns=cl,fill_value=0)
    fig,axs=plt.subplots(1,2,figsize=(14.0,5.9),layout='constrained')
    alluvial(axs[0],t1,f'(a) KGE: raw → ML (n={len(k):,} stations)',labels)
    alluvial(axs[1],t2,f'(b) SSR: ML → MPEM (n={len(s):,} stations)',cl)
    base=t2.sum().sum()
    if base:
        before=float((t2.loc['SSR <0.5'].sum()+t2.loc['0.5–0.8'].sum())/base)
        after=float((t2['SSR <0.5'].sum()+t2['0.5–0.8'].sum())/base)
        overbefore=float(t2.loc['SSR >1.2'].sum()/base)
        overafter=float(t2['SSR >1.2'].sum()/base)
        axs[1].text(.50,1.0,f'SSR <0.8: {before:.0%} → {after:.0%}    |    SSR >1.2: {overbefore:.0%} → {overafter:.0%}',ha='center',va='top',transform=axs[1].transAxes,fontsize=8,weight='semibold')
    t1.to_csv(OUT/'tables'/'transition_KGE_lead0.csv');t2.to_csv(OUT/'tables'/'transition_SSR_lead0.csv')
    save(fig,'Fig10_performance_transitions')


def _v2_shap_stats():
    path=OUT/'tables'/'shap_values_sample_v2.parquet'
    if not path.exists():raise FileNotFoundError(f'Missing V2 SHAP feature manifest and relabeling: {path}')
    d=pd.read_parquet(path)
    return d


def fig11():
    d=_v2_shap_stats()
    raw=d[d.family.eq('Raw forecast streamflow')]
    other=d[d.family.ne('Raw forecast streamflow')]
    if raw.empty or other.empty:raise RuntimeError('Cannot separate Streamflow from other predictors')
    # SHAP values are additive contributions, so sum per sample/family BEFORE averaging.
    block=d.groupby(['initial_month','continent','station_id','family'],observed=True).abs_shap.sum().reset_index()
    avg=block.groupby(['initial_month','family'],observed=True).abs_shap.mean().unstack(fill_value=0).reindex(range(1,13)).fillna(0)
    flow=avg[[x for x in avg.columns if x=='Raw forecast streamflow']].sum(axis=1)
    others=avg.drop(columns=['Raw forecast streamflow'],errors='ignore')
    other_sum=others.sum(axis=1)
    # Percentage of influence conditioned on the non-streamflow family set.
    fractional=100*others.div(other_sum.replace(0,np.nan),axis=0).fillna(0)
    global_without_flow=other.groupby('feature',observed=True).abs_shap.mean().sort_values(ascending=False).head(11)
    fig,axes=plt.subplots(1,3,figsize=(15.2,5.3),gridspec_kw={'width_ratios':[.7,1.25,1]},layout='constrained')
    denom=flow+other_sum
    axes[0].plot(range(1,13),100*flow/denom,color='#7f565b',marker='o',lw=1.8)
    axes[0].set_xticks(range(1,13));axes[0].set_xticklabels(MONTH,rotation=60,fontsize=7)
    axes[0].set_ylim(0,100);axes[0].set_ylabel('Streamflow share of feature importance (%)');axes[0].set_title('(a) Streamflow importance');axes[0].grid(alpha=.12)
    f=sorted(fractional.columns)
    im=axes[1].imshow(fractional[f].T,aspect='auto',cmap='YlGnBu',vmin=0,vmax=max(25,float(np.nanpercentile(fractional.values,98))))
    axes[1].set_yticks(range(len(f)));axes[1].set_yticklabels(f,fontsize=8)
    axes[1].set_xticks(range(12));axes[1].set_xticklabels(MONTH,rotation=45)
    axes[1].set_title('(b) Relative importance of other feature families')
    fig.colorbar(im,ax=axes[1],fraction=.047,pad=.02,label='Relative importance excluding streamflow (%)')
    h=global_without_flow.iloc[::-1]
    axes[2].barh(range(len(h)),h.values,color='#398bb7');axes[2].set_yticks(range(len(h)));axes[2].set_yticklabels(h.index,fontsize=8)
    axes[2].set_xlabel('Mean absolute feature contribution (log-residual units)');axes[2].set_title('(c) Leading non-streamflow features')
    save(fig,'Fig11_feature_importance_TreeSHAP')


def supp05():
    d=_v2_shap_stats()
    d=d.dropna(subset=['cluster'])
    d=d[d.family.ne('Raw forecast streamflow')]
    if d.empty:raise RuntimeError('No cluster-labeled nonflow SHAP observations')
    # For each cluster and sample, sum contributions within each family before averaging.
    x=d.groupby(['cluster','initial_month','continent','station_id','family'],observed=True).abs_shap.sum().reset_index()
    grouped=x.groupby(['cluster','family'],observed=True).abs_shap.mean().unstack(fill_value=0)
    rel=100*grouped.div(grouped.sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    fig,ax=plt.subplots(figsize=(10.8,5.6),layout='constrained')
    im=ax.imshow(rel.values,aspect='auto',cmap='YlGnBu',vmin=0,vmax=max(25,float(np.nanpercentile(rel.values,98))))
    ax.set_xticks(range(len(rel.columns)));ax.set_xticklabels(rel.columns,rotation=34,ha='right',fontsize=8)
    ax.set_yticks(range(len(rel.index)));ax.set_yticklabels(rel.index);ax.set_ylabel('Hydrological cluster')
    ax.set_title('Relative predictor importance by cluster')
    fig.colorbar(im,ax=ax,shrink=.8,label='Relative importance excluding streamflow (%)')
    save(fig,'FigS05_SHAP_cluster_detail','supp')


def fig12():
    df=pd.read_parquet(OUT/'tables'/'annual_cycle_selected_v2.parquet')
    tab=pd.read_csv(OUT/'tables'/'annual_cycle_selection_v2.csv',dtype={'station_id':str,'subid':str})
    if tab.empty:raise RuntimeError('V2 selected basin audit missing')
    polys=_v2_verified_polygons()
    n=min(6,len(tab));w=loadworld();colors=list(plt.get_cmap('tab10').colors)[:n]
    fig=plt.figure(figsize=(13.4,2.25*n+2.0))
    gs=fig.add_gridspec(n+1,2,height_ratios=[1.05]+[1]*n,hspace=.39,wspace=.20,top=.975,bottom=.075,left=.08,right=.98)
    axm=fig.add_subplot(gs[0,:]);world(axm,w,face='#fafafa',edge='#b6bdbf')
    for j,site in tab.head(n).reset_index(drop=True).iterrows():
        found=polys[(polys.continent==site.continent)&(polys.station_id==str(site.station_id))&(polys.target_subid==str(site.subid))]
        if len(found)!=1:raise RuntimeError(f'No VERIFIED cumulative geometry for station {site.station_id}; refusing to draw point as watershed')
        _v2_plot_polygon(axm,found.geometry.iloc[0],colors[j],alpha=.62)
        axm.scatter(site.model_longitude,site.model_latitude,color=colors[j],edgecolors='black',s=24,zorder=6)
        axm.annotate(str(j+1),(site.model_longitude,site.model_latitude),xytext=(5,5),textcoords='offset points',fontsize=8,weight='bold')
    axm.set_title('(a) Verified accumulated upstream watersheds; numbered sites correspond to rows below')
    for j,site in tab.head(n).reset_index(drop=True).iterrows():
        sub=df[(df.continent==site.continent)&(df.station_id.astype(str)==str(site.station_id))&(df.subid.astype(str)==str(site.subid))]
        for k,lead in enumerate([0,6]):
            ax=fig.add_subplot(gs[j+1,k]);z=sub[sub.lead==lead].sort_values('valid_month')
            if len(z)!=12:raise RuntimeError(f'Invalid month support in station {site.station_id}, L{lead}')
            x=z.valid_month.to_numpy(int)
            ax.plot(x,z.obs.to_numpy(float),'k-',lw=2,label='Observed')
            ax.plot(x,z.raw_mean.to_numpy(float),color=COL[RAW],lw=1.4,label='Raw WW-HYPE')
            ax.plot(x,z.ml_mean.to_numpy(float),color=COL[ML],lw=1.9,label='ML/MPEM mean')
            ax.fill_between(x,z.raw_p10.to_numpy(float),z.raw_p90.to_numpy(float),color=COL[RAW],alpha=.13,label='Raw P10–P90',lw=0)
            ax.fill_between(x,z.ml_p10.to_numpy(float),z.ml_p90.to_numpy(float),color=COL[ML],alpha=.13,label='ML P10–P90',lw=0)
            ax.fill_between(x,z.mpem_p10.to_numpy(float),z.mpem_p90.to_numpy(float),color=COL[MPEM],alpha=.19,label='MPEM P10–P90',lw=0)
            ax.plot(x,z.mpem_p10.to_numpy(float),color=COL[MPEM],lw=.7,ls='--')
            ax.plot(x,z.mpem_p90.to_numpy(float),color=COL[MPEM],lw=.7,ls='--')
            ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=7);ax.grid(alpha=.13)
            ax.set_ylabel('Specific flow (mm day$^{-1}$)')
            ax.set_title(f'{j+1}. {LABEL[site.continent]} | C{site.cluster} | A={site.Area:,.0f} km² | n≥{int(site.min_obs_years)} yrs | L{lead}',fontsize=8)
    h,labels=fig.axes[1].get_legend_handles_labels()
    fig.legend(h,labels,loc='lower center',ncol=6,frameon=False,fontsize=8,bbox_to_anchor=(.53,.012))
    save(fig,'Fig12_representative_cycles_area_map')


def supp04():
    # World/European large-river *candidate* examples; official verified names only.
    g=_v2_verified_polygons()
    sel=pd.read_csv(OUT/'tables'/'large_river_candidates_v2.csv',dtype={'station_id':str,'subid':str})
    base=pd.read_parquet(OUT/'tables'/'annual_cycle_candidates.parquet')
    for col in ['station_id','subid']:base[col]=base[col].astype(str)
    available=g[['continent','station_id','target_subid']].rename(columns={'target_subid':'subid'})
    sel=sel.merge(available,on=['continent','station_id','subid'],how='inner')
    if sel.empty:raise RuntimeError('No verified cumulative large-basin polygons')
    # Mix major European watersheds and global giants, prevent one continent dominating.
    europa=sel[sel.continent.eq('europe')].sort_values('Area',ascending=False).head(3)
    global_sites=sel[~sel.continent.eq('europe')].sort_values('Area',ascending=False).head(6)
    chosen=pd.concat([europa,global_sites]).head(8)
    if chosen.empty:raise RuntimeError('No large river basins suitable for plotting')
    cols=3;rows=int(np.ceil(len(chosen)/cols))
    fig=plt.figure(figsize=(13.8,2.4*rows+2.3));gr=fig.add_gridspec(rows+1,cols,height_ratios=[1.4]+[1]*rows,hspace=.48,wspace=.28,top=.98,bottom=.06)
    mapax=fig.add_subplot(gr[0,:]);world(mapax,loadworld(),face='#fafafa')
    colors=list(plt.get_cmap('tab10').colors)
    for i,(_,s) in enumerate(chosen.iterrows()):
        geom=g[(g.continent==s.continent)&(g.station_id==str(s.station_id))&(g.target_subid==str(s.subid))]
        _v2_plot_polygon(mapax,geom.geometry.iloc[0],colors[i%len(colors)],alpha=.5)
        mapax.plot(s.model_longitude,s.model_latitude,'o',ms=3,color=colors[i%len(colors)])
        mapax.text(s.model_longitude+3,s.model_latitude+3,str(i+1),fontsize=8,weight='bold')
        ax=fig.add_subplot(gr[1+i//cols,i%cols]);cy=base[(base.continent==s.continent)&(base.station_id==str(s.station_id))&(base.subid==str(s.subid))&(base.lead==0)].sort_values('valid_month')
        if len(cy)!=12:raise RuntimeError(f'Insufficient monthly data for large basin {s.station_id}')
        x=cy.valid_month.to_numpy(int)
        ax.plot(x,cy.obs.to_numpy(float),'k',lw=1.8,label='Observed')
        ax.plot(x,cy.raw_mean.to_numpy(float),color=COL[RAW],lw=1.2,label='Raw')
        ax.plot(x,cy.ml_mean.to_numpy(float),color=COL[ML],lw=1.5,label='ML')
        ax.fill_between(x,cy.mpem_p10.to_numpy(float),cy.mpem_p90.to_numpy(float),color=COL[MPEM],alpha=.23,label='MPEM P10–P90')
        river=str(s.get('river_name','')).strip()
        verified=s.get('identification_status','')=='VERIFIED'
        label=river if river and verified else f'Model basin {s.station_id} (name unverified)'
        ax.set_title(f'{i+1}. {label}\n{LABEL[s.continent]} | A={s.Area/1e3:,.0f}×10³ km²',fontsize=8)
        ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=7);ax.grid(alpha=.12)
        ax.set_ylabel('mm day$^{-1}$',fontsize=8)
    mapax.set_title('(a) Verified upstream basin polygons (names only when verified with station metadata)')
    h,lab=fig.axes[1].get_legend_handles_labels();fig.legend(h,lab,loc='lower center',ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(.5,.004))
    save(fig,'FigS04_large_rivers_annual_cycles','supp')


# --- V2.3 frozen-editorial scientific modifications ---
exec((Path(__file__).parent/'overrides_v24.py').read_text(),globals())

FIGS=[('Fig01',fig01,False),('Fig02',lambda g=None:fig02(ready()),False),('Fig03',fig03,False),('Fig04',fig04,False),('Fig05',lambda:fig05(ready()),False),('Fig06',fig06,False),('Fig07',lambda:fig07(ready()),False),('Fig08',fig08,False),('Fig09',lambda:fig09(ready()),False),('Fig10',lambda:fig10(ready()),False),('Fig11',fig11,False),('Fig12',fig12,False),('FigS01',lambda:supplementary(ready()),True),('FigS02',lambda:supp02(ready()),False),('FigS03',lambda:supp03(ready()),False),('FigS04',supp04,True),('FigS05',supp05,True),('FigS06',lambda:supp06(ready()),False),('FigS07',lambda:supp07(ready()),True)]

def render():
    failures=[]
    requested={x.strip() for x in os.environ.get("FIGURE_ONLY", "").split(",") if x.strip()}
    available={id for id,_,_ in FIGS}
    if requested and not requested.issubset(available):
        raise RuntimeError(f"Unknown figure(s): {sorted(requested-available)}")
    for id,func,optional in FIGS:
        if requested and id not in requested: continue
        try:
            print('RENDER',id,flush=True);func();status(id,'OK')
        except Exception as e:
            (OUT/'logs'/f'{id}.traceback.txt').write_text(traceback.format_exc())
            status(id,'SKIP_OPTIONAL' if optional else 'FAILED',str(e))
            if not optional:failures.append(id)
    if failures and a.strict:raise RuntimeError('Mandatory figures failed: '+', '.join(failures))
    print('RENDER complete; failures:',failures,flush=True)

def qc():
    statuses=[]
    f=OUT/'logs'/'status.tsv'
    if f.exists():
        for line0 in f.read_text().splitlines():
            pieces=line0.split('\t');
            if len(pieces)>=2 and pieces[0].startswith('Fig'):statuses.append(pieces)
    expected=[x[0] for x in FIGS];failed=[]
    for id,fn,opt in FIGS:
        root=OUT/('supp' if id.startswith('FigS') else 'main')
        if not list(root.glob(f'{id}_*.pdf')):
            if not opt:failed.append(id)
    files=[p for p in (OUT/'main').glob('*.pdf')]+[p for p in (OUT/'supp').glob('*.pdf')]
    info={'version':'MASTER_V1','main_pdf':len(list((OUT/'main').glob('*.pdf'))),'supp_pdf':len(list((OUT/'supp').glob('*.pdf'))),'mandatory_missing':failed,'statuses':statuses,'files':[str(p) for p in files]}
    (OUT/'logs'/'FINAL_QC.json').write_text(json.dumps(info,indent=2))
    if failed:raise RuntimeError('Missing mandatory PDFs: '+', '.join(failed))
    print(f'QC PASS: {info["main_pdf"]} main figures and {info["supp_pdf"]} supplements. Optional unavailable sources are explicitly SKIPPED.')
    print(json.dumps(info,indent=2),flush=True)

if __name__=='__main__':
    {'audit':audit,'prepare':prepare,'explain':lambda:None,'render':render,'qc':qc}[a.mode]()
