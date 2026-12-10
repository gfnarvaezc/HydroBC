#!/usr/bin/env python3
"""WW-HYPE paper figures: official evaluation products only. No model fitting."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

CONTINENTS = ['africa','asia','europe','ice-greenland','n-america','oceania','s-america']
LAB = {'africa':'Africa','asia':'Asia','europe':'Europe','ice-greenland':'Iceland / Greenland',
       'n-america':'N. America','oceania':'Oceania','s-america':'S. America'}
STYLE={'Raw WW-HYPE':dict(color='#787e88',marker='o',ls='--'),
       'ML-corrected':dict(color='#1475a0',marker='s',ls='-'),
       'ML-corrected + MPEM':dict(color='#d36b31',marker='^',ls='-')}
SHORT={'Raw WW-HYPE':'Raw','ML-corrected':'ML','ML-corrected + MPEM':'MPEM'}
NAME='by_initial_month_mean_log_residual_ensemble_mean_shift'
METRICS=['KGE','NSE','RMSE','MAE','correlation','variability_ratio','bias_ratio','CRPS',
         'CRPSS_raw','Brier_low','Brier_high','BSS_raw_low','BSS_raw_high',
         'spread_skill_ratio','coverage_80','coverage_90','CRPSS_climatology']

p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
p.add_argument('--run',required=True)
p.add_argument('--out',required=True)
p.add_argument('--mode',choices=['audit','aggregate','plot'],required=True)
a=p.parse_args()
ROOT=Path(a.root); RUN=Path(a.run); OUT=Path(a.out)
for d in ['main','supp','tables','logs']: (OUT/d).mkdir(parents=True,exist_ok=True)
SPATIAL_ML=ROOT/'final_outer_test'/'evaluation'
SPATIAL_MPEM=ROOT/'C1b_final_monthly_spread_calibration'/'mean_preserving_v2'/'evaluation'
TEMP_ML=ROOT/'B1_final_monthly_strict_1990_2005_to_2006_2016'/'evaluation'
TEMP_MPEM=ROOT/'MPEM_temporal_validation_1990_2005_to_2006_2016'/'evaluation'
TEMP_SUMMARY=ROOT/'MPEM_temporal_validation_1990_2005_to_2006_2016'/'summary'
DIRS={'spatial_ml':SPATIAL_ML,'spatial_mpem':SPATIAL_MPEM,'temporal_ml':TEMP_ML,'temporal_mpem':TEMP_MPEM}

def filename(kind,cont): return f'forecast_{kind}_{cont}_{NAME}.parquet'
def paths(kind,d):return [d/filename(kind,c) for c in CONTINENTS]
def save(fig,name,area='main'):
    fig.savefig(OUT/area/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/area/(name+'.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
def axes_grid(nrows,ncols,figsize):
    fig,ax=plt.subplots(nrows,ncols,figsize=figsize,layout='constrained',squeeze=False)
    for sub in ax.ravel(): sub.grid(alpha=.18,lw=.65);sub.spines[['top','right']].set_visible(False)
    return fig,ax

def audit():
    missing=[];schemas={}
    for section,d in DIRS.items():
        for typ in ['metrics','verification_cases']:
            for f in paths(typ,d):
                if not f.exists(): missing.append(str(f));continue
                import pyarrow.parquet as pq
                fields=pq.read_schema(f).names
                schemas[f'{section}/{typ}/{f.name}']=fields
                need=['continent','station_id','subid','initial_month','lead']
                need += ['metric','product','value'] if typ=='metrics' else ['valid_time','qobs_specific_mmday','corrected_mean','raw_mean']
                absent=set(need)-set(fields)
                if absent: raise ValueError(f'{f}: missing required columns {sorted(absent)}')
    # Temporal official metrics must be recomputed after the >=2006 valid-time filter.
    for name in ['MPEM_temporal_current_metrics_2006plus.parquet','MPEM_temporal_calibrated_metrics_2006plus.parquet']:
        f=TEMP_SUMMARY/name
        if not f.exists():missing.append(str(f))
        else:
            import pyarrow.parquet as pq
            schema=pq.read_schema(f).names
            schemas['strict_temporal_summary/'+name]=schema
            if not {'continent','station_id','subid','initial_month','lead','metric','product','value'}.issubset(schema):
                raise ValueError(f'Unexpected temporal summary schema: {f}')
    (OUT/'logs'/'input_schema.json').write_text(json.dumps(schemas,indent=2))
    (OUT/'logs'/'missing_inputs.txt').write_text('\n'.join(missing)+'\n')
    if missing:
        raise FileNotFoundError(f'{len(missing)} required evaluation products absent. See {OUT}/logs/missing_inputs.txt')
    print('AUDIT PASS: all 56 metrics/cases products available, schema saved.',flush=True)
    geo=RUN/'dataset'/'global_mean_parts'
    for c in CONTINENTS:
        f=geo/f'ml_ensemble_mean_{c}.parquet'
        print('GEO FEATURE:',f,'PRESENT' if f.exists() else 'MISSING (optional)',flush=True)


def read_metrics(dirpath,corrected_name,raw=False):
    # The B1 evaluation directory can include pre-2006 verification dates.
    # Only the MPEM summary files explicitly recomputed on common valid_time>=2006
    # support are admissible for the strict temporal figure panels.
    if dirpath in (TEMP_ML,TEMP_MPEM):
        nm=('MPEM_temporal_current_metrics_2006plus.parquet' if dirpath==TEMP_ML
            else 'MPEM_temporal_calibrated_metrics_2006plus.parquet')
        df=pd.read_parquet(TEMP_SUMMARY/nm,columns=['continent','station_id','subid','initial_month','lead','metric','product','value','n'])
        keep=df['metric'].isin(METRICS)&df['product'].eq('corrected')
        if raw:keep=keep|(df['metric'].isin(METRICS)&df['product'].eq('raw'))
        x=df.loc[keep].copy()
        x['scenario']=np.where(x['product'].eq('raw'),'Raw WW-HYPE',corrected_name)
        x['experiment']='temporal'
        x['station_id']=x.station_id.astype(str);x['lead']=x.lead.astype(int)
        print(f'  strict 2006+ {corrected_name}: {len(x):,} metric rows',flush=True)
        return x
    frames=[]
    for c,f in zip(CONTINENTS,paths('metrics',dirpath)):
        df=pd.read_parquet(f,columns=['continent','station_id','subid','initial_month','lead','metric','product','value','n'])
        keep=df['metric'].isin(METRICS)&df['product'].eq('corrected')
        if raw: keep=keep|(df['metric'].isin(METRICS)&df['product'].eq('raw'))
        x=df.loc[keep].copy()
        x['scenario']=np.where(x['product'].eq('raw'),'Raw WW-HYPE',corrected_name)
        x['experiment']='spatial' if dirpath in (SPATIAL_ML,SPATIAL_MPEM) else 'temporal'
        x['station_id']=x['station_id'].astype(str)
        x['lead']=x['lead'].astype(int)
        frames.append(x)
        print(f'  {corrected_name}/{c}: {len(x):,} metric rows',flush=True)
    return pd.concat(frames,ignore_index=True)

def aggregate():
    print('Reading official grouped metrics...',flush=True)
    allm=pd.concat([read_metrics(SPATIAL_ML,'ML-corrected',True),
                    read_metrics(SPATIAL_MPEM,'ML-corrected + MPEM'),
                    read_metrics(TEMP_ML,'ML-corrected',True),
                    read_metrics(TEMP_MPEM,'ML-corrected + MPEM')],ignore_index=True)
    allm=allm[np.isfinite(pd.to_numeric(allm['value'],errors='coerce'))].copy()
    # Confirm (scenario,metric,site,init,lead) uniqueness within each experiment.
    key=['experiment','scenario','continent','station_id','subid','initial_month','lead','metric']
    if allm.duplicated(key).any():
        bad=allm.loc[allm.duplicated(key,keep=False),key].head(4)
        raise ValueError('Unexpected duplicated verification units:\n'+bad.to_string(index=False))
    allm.to_parquet(OUT/'tables'/'official_group_metrics.parquet',index=False,compression='zstd')
    lead=(allm.groupby(['experiment','scenario','metric','lead'],observed=True)['value']
         .agg(median='median',n_groups='size').reset_index())
    lead.to_csv(OUT/'tables'/'lead_metric_medians.csv',index=False)
    seasonal=(allm.groupby(['experiment','scenario','metric','initial_month','lead'],observed=True)['value']
          .agg(median='median',n_groups='size').reset_index())
    seasonal.to_csv(OUT/'tables'/'init_month_lead_medians.csv',index=False)
    station=(allm.groupby(['experiment','scenario','continent','station_id','subid','metric','lead'],observed=True)['value']
            .agg(median='median',n_groups='size').reset_index())
    station.to_parquet(OUT/'tables'/'station_lead_medians.parquet',index=False)
    geo=RUN/'dataset'/'global_mean_parts'
    loc=[]
    for c in CONTINENTS:
        f=geo/f'ml_ensemble_mean_{c}.parquet'
        if not f.exists():continue
        import pyarrow.parquet as pq
        cols=set(pq.read_schema(f).names)
        if not {'model_latitude','model_longitude','station_id','subid'}.issubset(cols):
            print('WARN: no model coordinates in',f,flush=True);continue
        df=pd.read_parquet(f,columns=['station_id','subid','model_latitude','model_longitude'])
        df['station_id']=df['station_id'].astype(str);df['continent']=c
        loc.append(df.drop_duplicates(['station_id','subid']))
    if loc:
        geodf=pd.concat(loc,ignore_index=True)
        geodf.to_parquet(OUT/'tables'/'station_coordinates.parquet',index=False)
        print('Georeferenced station count:',len(geodf),flush=True)
    print('AGGREGATE DONE',len(allm),'rows. Output:',OUT,flush=True)


def load_tables():
    lead=pd.read_csv(OUT/'tables'/'lead_metric_medians.csv')
    seasonal=pd.read_csv(OUT/'tables'/'init_month_lead_medians.csv')
    station=pd.read_parquet(OUT/'tables'/'station_lead_medians.parquet')
    return lead,seasonal,station

def val(lead,ex,sc,metric):
    x=lead[(lead.experiment==ex)&(lead.scenario==sc)&(lead.metric==metric)].sort_values('lead')
    arr=x['median'].to_numpy(dtype=float)
    if len(arr)!=7 or not np.array_equal(x.lead.to_numpy(),np.arange(7)):
        raise RuntimeError(f'Missing lead/metric group: {ex}/{sc}/{metric}')
    return arr

def line(ax,lead,ex,metric,scenarios,ylabel=None,reference=None):
    for sc in scenarios:
        y=val(lead,ex,sc,metric)
        ax.plot(np.arange(7),y,label=sc,lw=2,ms=4,**STYLE[sc])
    if reference is not None:ax.axhline(reference,color='#6d7580',lw=1,ls=':')
    ax.set_title(metric.replace('_',' '));ax.set_xlabel('Lead month');ax.set_xticks(range(7))
    if ylabel:ax.set_ylabel(ylabel)

def fig02(lead):
    fig,axs=axes_grid(2,2,(10.5,7.2))
    for ax,m in zip(axs.flat,['KGE','correlation','RMSE','MAE']):line(ax,lead,'spatial',m,['Raw WW-HYPE','ML-corrected'])
    axs[0,0].legend(frameon=False,fontsize=9);fig.suptitle('Spatial transfer: deterministic forecast accuracy',fontsize=14)
    save(fig,'Fig02_ML_deterministic_FINAL')

def fig03(lead):
    fig,axs=axes_grid(2,2,(10.5,7.2))
    for ax,m in zip(axs.flat,['CRPS','CRPSS_raw','spread_skill_ratio','coverage_90']):
        sc=['Raw WW-HYPE','ML-corrected'] if m!='CRPSS_raw' else ['ML-corrected']
        line(ax,lead,'spatial',m,sc,reference=(1 if m=='spread_skill_ratio' else .9 if m=='coverage_90' else 0 if m=='CRPSS_raw' else None))
    axs[0,0].legend(frameon=False,fontsize=9);fig.suptitle('Spatial transfer: probabilistic skill and underdispersion',fontsize=14)
    save(fig,'Fig03_ML_probabilistic_FINAL')

def fig04(lead):
    fig,axs=axes_grid(2,2,(10.5,7.2));sc=['ML-corrected','ML-corrected + MPEM']
    for ax,m,ref in zip(axs.flat,['spread_skill_ratio','coverage_80','coverage_90','CRPS'],[1,.8,.9,None]):
        line(ax,lead,'spatial',m,sc,reference=ref)
    axs[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Mean-Preserving Ensemble Modulation: spatial holdout',fontsize=14)
    save(fig,'Fig04_MPEM_dispersion_FINAL')

def fig05(lead):
    fig,axs=axes_grid(2,2,(10.8,7.3))
    sc=['Raw WW-HYPE','ML-corrected','ML-corrected + MPEM']
    for ax,m,ref in zip(axs.flat,['KGE','CRPS','spread_skill_ratio','coverage_90'],[None,None,1,.9]):
        listsc=sc if m not in ['KGE'] else sc[:2]
        line(ax,lead,'temporal',m,listsc,reference=ref)
    axs[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Strict spatio-temporal transfer: tune/train <2006, assess ≥2006',fontsize=13)
    save(fig,'Fig05_temporal_validation_FINAL')

def fig06(lead):
    fig,axs=axes_grid(2,2,(10.8,7.3));sc=['Raw WW-HYPE','ML-corrected','ML-corrected + MPEM']
    for j,ex in enumerate(['spatial','temporal']):
        for k,m in enumerate(['Brier_low','Brier_high']):
            ax=axs[j,k];line(ax,lead,ex,m,sc);ax.set_title(f'{ex.capitalize()} | {m.replace("_"," ")} (lower is better)')
    axs[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle('Low- and high-flow event probability scores',fontsize=14)
    save(fig,'Fig06_event_scores_ML_MPEM_FINAL')

def fig07(station):
    tab=station[(station.experiment=='spatial') & (station.metric=='CRPSS_raw') & (station.scenario.isin(['ML-corrected','ML-corrected + MPEM']))].copy()
    cont=tab.groupby(['scenario','continent','lead'],observed=True)['median'].median().reset_index()
    cont.to_csv(OUT/'tables'/'continental_CRPSS_by_lead.csv',index=False)
    clust=RUN/'hydrocluster_station_assignments.csv'
    fig,axs=axes_grid(1,2,(13,5))
    for ax,scenario in zip(axs.flat,['ML-corrected','ML-corrected + MPEM']):
        df=cont[cont.scenario==scenario].pivot(index='continent',columns='lead',values='median').reindex(CONTINENTS)
        im=ax.imshow(df.to_numpy(),vmin=-.3,vmax=.5,cmap='RdBu',aspect='auto')
        ax.set_yticks(range(len(df)));ax.set_yticklabels([LAB[x] for x in df.index]);ax.set_xticks(range(7));ax.set_xticklabels(range(7));ax.set_xlabel('Lead month');ax.set_title(scenario)
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='Median station CRPSS vs raw')
    fig.suptitle('Continental heterogeneity of ML and MPEM forecast skill',fontsize=14)
    save(fig,'Fig07_ML_MPEM_geography_FINAL')
    if clust.exists():
        c=pd.read_csv(clust);c['station_id']=c.station_id.astype(str)
        # Numeric identifiers may be named cluster/display_cluster; preserve original identifiers.
        ident=next((n for n in ['display_cluster','cluster_id','hydrocluster','cluster'] if n in c.columns),None)
        if ident:
            result=tab.merge(c[['continent','station_id',ident]].drop_duplicates(['continent','station_id']),on=['continent','station_id'],how='left')
            result.groupby(['scenario',ident,'lead'],observed=True)['median'].median().reset_index().to_csv(OUT/'tables'/'hydrocluster_CRPSS_by_lead.csv',index=False)

def fig_s1(lead):
    fig,axs=axes_grid(1,3,(13,4.1))
    for ax,m,ref in zip(axs.flat,['correlation','variability_ratio','bias_ratio'],[1,1,1]):
        line(ax,lead,'spatial',m,['Raw WW-HYPE','ML-corrected'],reference=ref)
    axs[0,0].legend(frameon=False,fontsize=8);fig.suptitle('KGE decomposition: correlation, variability and mean-flow ratios')
    save(fig,'FigS01_KGE_components','supp')

def fig_s2(station):
    f=OUT/'tables'/'station_coordinates.parquet'
    if not f.exists():
        print('SKIP FigS02: station coordinates not found; see audit.',flush=True);return
    geo=pd.read_parquet(f)
    tab=station[(station.experiment=='spatial')&(station.metric=='CRPSS_raw')].copy()
    site=tab.groupby(['scenario','continent','station_id','subid'],observed=True)['median'].median().reset_index()
    wide=site.pivot(index=['continent','station_id','subid'],columns='scenario',values='median').reset_index()
    if not {'ML-corrected','ML-corrected + MPEM'}.issubset(wide.columns):
        raise RuntimeError('Both ML and MPEM site skill needed for geographic maps')
    wide['delta_mpem_crpss']=wide['ML-corrected + MPEM']-wide['ML-corrected']
    geo['station_id']=geo.station_id.astype(str)
    mapped=wide.merge(geo,on=['continent','station_id','subid'],how='inner')
    mapped=mapped[np.isfinite(mapped['model_latitude'])&np.isfinite(mapped['model_longitude'])]
    if len(mapped)<30:raise RuntimeError('Too few spatial station joins; check station/subid ID types before publishing map.')
    fig,axs=axes_grid(1,2,(13.5,5))
    for ax,metric,lim,title in [(axs[0,0],'ML-corrected',(-.5,.5),'ML skill: CRPSS vs Raw'),
                                (axs[0,1],'delta_mpem_crpss',(-.08,.08),'MPEM incremental CRPSS vs ML')]:
        vmin,vmax=lim
        s=ax.scatter(mapped.model_longitude,mapped.model_latitude,c=mapped[metric],s=8,alpha=.85,cmap='RdBu',vmin=vmin,vmax=vmax,rasterized=True)
        ax.set_xlim(-180,180);ax.set_ylim(-65,85);ax.set_xticks([-180,-90,0,90,180]);ax.set_yticks([-60,-30,0,30,60]);ax.set_xlabel('Longitude (°)');ax.set_ylabel('Latitude (°)');ax.set_title(title)
        fig.colorbar(s,ax=ax,shrink=.8)
    fig.suptitle('Spatial distribution of forecast skill at unseen stations',fontsize=14)
    save(fig,'FigS02_spatial_skill_maps','supp')
    mapped.to_csv(OUT/'tables'/'geolocated_station_skill.csv',index=False)

def fig_s3(seasonal):
    fig,axs=axes_grid(1,3,(14,4.5))
    levels=[]
    for ax,sc in zip(axs.flat,['ML-corrected','ML-corrected + MPEM','ML-corrected + MPEM']):
        a1=seasonal[(seasonal.experiment=='spatial')&(seasonal.scenario==sc)&(seasonal.metric=='CRPSS_raw')].pivot(index='initial_month',columns='lead',values='median').reindex(range(1,13))
        if len(levels)==2:
            a0=seasonal[(seasonal.experiment=='spatial')&(seasonal.scenario=='ML-corrected')&(seasonal.metric=='CRPSS_raw')].pivot(index='initial_month',columns='lead',values='median').reindex(range(1,13))
            a1=a1-a0
            bound=.03;ttl='MPEM − ML, CRPSS'
        else:bound=.35;ttl=sc+' vs Raw'
        im=ax.imshow(a1.to_numpy(),aspect='auto',cmap='RdBu',vmin=-bound,vmax=bound)
        ax.set_yticks(range(12));ax.set_yticklabels(['J','F','M','A','M','J','J','A','S','O','N','D']);ax.set_xticks(range(7));ax.set_xticklabels(range(7));ax.set_xlabel('Lead month');ax.set_ylabel('Initialization month');ax.set_title(ttl,fontsize=10)
        fig.colorbar(im,ax=ax,shrink=.8)
        levels.append(a1)
    fig.suptitle('Initialization-month × lead probabilistic skill (spatial holdout)',fontsize=14)
    save(fig,'FigS03_seasonal_CRPSS','supp')

def read_cases_filtered(directory,continent,station_id):
    f=directory/filename('verification_cases',continent)
    # Parquet station_id is usually a string. Predicate pushdown avoids full continent loads.
    import pyarrow.parquet as pq
    cols=set(pq.read_schema(f).names)
    desired=['station_id','subid','init_time','valid_time','valid_month','initial_month','lead',
             'qobs_specific_mmday','raw_mean','raw_p10','raw_p90','corrected_mean','corrected_p10','corrected_p90']
    desired=[c for c in desired if c in cols]
    try: df=pd.read_parquet(f,columns=desired,filters=[('station_id','==',str(station_id))])
    except Exception:
        df=pd.read_parquet(f,columns=desired)
        df=df[df.station_id.astype(str)==str(station_id)]
    return df[df.station_id.astype(str)==str(station_id)].copy()

def get_selected_stations(station):
    s=station[(station.experiment=='spatial')&(station.scenario=='ML-corrected')&(station.metric=='CRPSS_raw')]
    s=s.groupby(['continent','station_id','subid'],observed=True)['median'].median().reset_index()
    ranks=[('s-america',.80,'S. America: high skill'),('asia',.80,'Asia: high skill'),('n-america',.50,'N. America: median skill'),('africa',.50,'Africa: regional median')]
    selected=[]
    for c,q,label in ranks:
        sub=s[s.continent==c].sort_values('median').reset_index(drop=True)
        if sub.empty:continue
        item=sub.iloc[int(round((len(sub)-1)*q))]
        selected.append((c,str(item.station_id),str(item.subid),label,float(item['median'])))
    return selected

def fig08(station):
    selection=get_selected_stations(station)
    if len(selection)<4:raise RuntimeError('Insufficient selected representative stations')
    pd.DataFrame(selection,columns=['continent','station_id','subid','selection_rule','station_median_CRPSS']).to_csv(OUT/'tables'/'representative_station_selection_ML.csv',index=False)
    fig,axs=axes_grid(4,2,(13,14))
    for j,(cont,stid,subid,label,skill) in enumerate(selection):
        df=read_cases_filtered(SPATIAL_ML,cont,stid)
        dm=read_cases_filtered(SPATIAL_MPEM,cont,stid)
        if df.empty or dm.empty:raise RuntimeError(f'No case data for chosen station {cont}/{stid}')
        for k,lead in enumerate([0,6]):
            ax=axs[j,k]
            w=df[df.lead==lead].copy();v=dm[dm.lead==lead].copy()
            if w.empty or v.empty:continue
            for d, prefix, name in [(w,'raw','Raw WW-HYPE'),(w,'corrected','ML-corrected'),(v,'corrected','ML-corrected + MPEM')]:
                summary=d.groupby('valid_month')[[f'{prefix}_mean',f'{prefix}_p10',f'{prefix}_p90']].mean().reindex(range(1,13))
                st=STYLE[name];x=np.arange(1,13)
                ax.plot(x,summary[f'{prefix}_mean'],color=st['color'],lw=2,ls=st['ls'],label=name)
                if name!='ML-corrected':
                    ax.fill_between(x,summary[f'{prefix}_p10'].to_numpy(dtype=float),summary[f'{prefix}_p90'].to_numpy(dtype=float),color=st['color'],alpha=.12)
            obs=w.groupby('valid_month')['qobs_specific_mmday'].mean().reindex(range(1,13))
            ax.plot(np.arange(1,13),obs.values,color='black',lw=2,label='Observed',zorder=20)
            ax.set_xticks(range(1,13));ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D']);ax.set_ylabel('Specific streamflow (mm/day)')
            ax.set_title(f'{label} | station {stid} | L{lead} (ML CRPSS {skill:+.2f})',fontsize=9)
    axs[0,0].legend(ncol=2,fontsize=8,loc='upper left',frameon=False)
    fig.suptitle('Annual cycles: location correction and mean-preserving spread modulation\nBands: monthly averages of individual-forecast P10–P90',fontsize=13)
    save(fig,'Fig08_annual_cycles_ML_MPEM_FINAL')

def fig_s4_anomaly():
    # LOYO observed monthly climatology, using each actual observation only once.
    cols=['continent','station_id','subid','valid_time','valid_month','initial_month','lead',
          'qobs_specific_mmday','raw_mean','corrected_mean']
    frames=[]
    for cont,f in zip(CONTINENTS,paths('verification_cases',SPATIAL_ML)):
        frames.append(pd.read_parquet(f,columns=cols))
    x=pd.concat(frames,ignore_index=True)
    x['station_id']=x.station_id.astype(str);x['valid_time']=pd.to_datetime(x.valid_time)
    obsk=['continent','station_id','subid','valid_time']
    u=x[obsk+['valid_month','qobs_specific_mmday']].drop_duplicates(obsk)
    climatology=u.groupby(['continent','station_id','subid','valid_month'],observed=True)['qobs_specific_mmday'].agg(['sum','count']).reset_index()
    u=u.merge(climatology,on=['continent','station_id','subid','valid_month'],how='left',validate='many_to_one')
    u['clim_LOYO']=np.where(u['count']>1,(u['sum']-u['qobs_specific_mmday'])/(u['count']-1),np.nan)
    x=x.merge(u[obsk+['clim_LOYO']],on=obsk,how='left',validate='many_to_one')
    x=x.dropna(subset=['clim_LOYO','qobs_specific_mmday','raw_mean','corrected_mean'])
    for name,col in [('raw','raw_mean'),('ml','corrected_mean'),('clim','clim_LOYO')]:
        e=x[col]-x['qobs_specific_mmday'];x[f'e_{name}']=e;x[f'e2_{name}']=e**2
    keys=['continent','station_id','initial_month','lead']
    grouped=x.groupby(keys,observed=True).agg(n=('e_ml','size'),**{f'm_{name}':(f'e_{name}','mean') for name in ['raw','ml','clim']},**{f'm2_{name}':(f'e2_{name}','mean') for name in ['raw','ml','clim']}).reset_index()
    grouped=grouped[grouped.n>=5]
    for name in ['raw','ml','clim']:
        grouped[f'ub_{name}']=np.sqrt(np.maximum(0,grouped[f'm2_{name}']-grouped[f'm_{name}']**2))
    grouped['delta_ub_raw']=grouped['ub_clim']-grouped['ub_raw']
    grouped['delta_ub_ml']=grouped['ub_clim']-grouped['ub_ml']
    grouped['improve_ml_vs_raw']=grouped['ub_raw']-grouped['ub_ml']
    grouped.to_parquet(OUT/'tables'/'anomaly_LOYO_ubRMSE_by_group.parquet',index=False)
    sl=grouped.groupby('lead')[['delta_ub_raw','delta_ub_ml','improve_ml_vs_raw']].median()
    heat=grouped.groupby(['initial_month','lead'])['improve_ml_vs_raw'].median().unstack('lead').reindex(range(1,13))
    fig,axs=axes_grid(1,2,(11,4.5))
    axs[0,0].plot(sl.index,sl.delta_ub_raw,label='Raw − climatology',color=STYLE['Raw WW-HYPE']['color'],lw=2)
    axs[0,0].plot(sl.index,sl.delta_ub_ml,label='ML − climatology',color=STYLE['ML-corrected']['color'],lw=2)
    axs[0,0].axhline(0,color='black',lw=.7);axs[0,0].set_title('Median climatology − forecast ubRMSE');axs[0,0].set_xlabel('Lead month');axs[0,0].set_ylabel('mm/day');axs[0,0].legend(frameon=False,fontsize=8)
    bd=np.nanmax(np.abs(heat.to_numpy()));bd=max(float(bd),.01)
    im=axs[0,1].imshow(heat.to_numpy(),vmin=-bd,vmax=bd,cmap='RdBu',aspect='auto');axs[0,1].set_xticks(range(7));axs[0,1].set_yticks(range(12));axs[0,1].set_yticklabels(['J','F','M','A','M','J','J','A','S','O','N','D']);axs[0,1].set_title('ML improvement over Raw: ubRMSE');axs[0,1].set_xlabel('Lead month');axs[0,1].set_ylabel('Initialization month');fig.colorbar(im,ax=axs[0,1],shrink=.8)
    fig.suptitle('Interannual anomaly benchmark: observed monthly leave-one-year-out climatology')
    save(fig,'FigS04_anomaly_LOYO_ubRMSE','supp')
    print('ANOMALY LOYO GROUPS:',len(grouped),'positive median init×lead cells:',int((heat>0).sum().sum()),'of 84',flush=True)

def fig_s5(lead):
    fig,axs=axes_grid(2,2,(11,7.6));sc=['ML-corrected','ML-corrected + MPEM']
    for j,ex in enumerate(['spatial','temporal']):
        for k,m in enumerate(['spread_skill_ratio','Brier_high']):
            ax=axs[j,k];line(ax,lead,ex,m,sc,reference=1 if m=='spread_skill_ratio' else None)
            ax.set_title(f'{ex.capitalize()} | {m.replace("_"," ")}')
    axs[0,0].legend(frameon=False,fontsize=8);fig.suptitle('MPEM reliability and high-flow probability trade-offs')
    save(fig,'FigS05_MPEM_temporal_spatial_diagnostics','supp')


def plot():
    lead,seasonal,station=load_tables()
    figs=[('Fig02',lambda:fig02(lead)),('Fig03',lambda:fig03(lead)),('Fig04',lambda:fig04(lead)),('Fig05',lambda:fig05(lead)),
          ('Fig06',lambda:fig06(lead)),('Fig07',lambda:fig07(station)),('Fig08',lambda:fig08(station)),
          ('FigS01',lambda:fig_s1(lead)),('FigS02',lambda:fig_s2(station)),('FigS03',lambda:fig_s3(seasonal)),
          ('FigS04',fig_s4_anomaly),('FigS05',lambda:fig_s5(lead))]
    log=[]
    for name,fn in figs:
        print('GENERATING',name,flush=True)
        try:
            fn()
            if name=='FigS02' and not (OUT/'supp'/'FigS02_spatial_skill_maps.png').exists():
                log.append((name,'SKIPPED: geographic coordinates unavailable'))
            else:
                log.append((name,'OK'))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            log.append((name,'FAILED: '+str(exc)))
    (OUT/'logs'/'figure_status.csv').write_text('figure,status\n'+'\n'.join(f'{k},{v}' for k,v in log)+'\n')
    pd.DataFrame(log,columns=['figure','status']).to_csv(OUT/'logs'/'figure_status_details.csv',index=False)
    failures=[s for n,s in log if s.startswith('FAILED')]
    print(pd.DataFrame(log,columns=['figure','status']).to_string(index=False),flush=True)
    if failures:raise RuntimeError(f'{len(failures)} figure(s) failed. Inspect logs; partial outputs preserved.')
    print('ALL FIGURES FINISHED:',OUT,flush=True)

if __name__=='__main__':
    if a.mode=='audit':audit()
    elif a.mode=='aggregate':aggregate()
    else:plot()
