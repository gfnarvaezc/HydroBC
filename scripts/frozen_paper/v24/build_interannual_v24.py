#!/usr/bin/env python3
"""Recompute interannual climatology from forecast CASES, NOT member quantiles.
For each (station, lead, valid month), calculate median/P10/P90 across
verification YEARS of one deterministic ensemble MEAN per forecast case.
Also retain casewise member quantiles for a separate continuous series S08.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

P=argparse.ArgumentParser()
P.add_argument('--root',required=True);P.add_argument('--out',required=True)
a=P.parse_args();root=Path(a.root);out=Path(a.out);tab=out/'tables'; meta=out/'metadata'
SUFF='by_initial_month_mean_log_residual_ensemble_mean_shift'
ML=root/'final_outer_test'/'evaluation'
MPEM=root/'C1b_final_monthly_spread_calibration'/'mean_preserving_v2'/'evaluation'
REP=pd.read_csv(tab/'annual_cycle_selection_v2.csv',dtype={'station_id':str,'subid':str})
BIG=pd.read_csv(tab/'large_river_candidates_v2.csv',dtype={'station_id':str,'subid':str})
STATIONS=pd.concat([REP[['continent','station_id','subid']],BIG[['continent','station_id','subid']]],ignore_index=True).drop_duplicates()
cols=['continent','station_id','subid','init_time','valid_time','valid_month','lead','initial_month','qobs_specific_mmday','raw_mean','corrected_mean','raw_p10','raw_p90','corrected_p10','corrected_p90']
key=['continent','station_id','subid','init_time','valid_time','lead']
allpieces=[];report=[]

def scan_one(path,ids):
    sch=pq.read_schema(path)
    absent=set(cols)-set(sch.names)
    if absent:raise RuntimeError(f'{path}: missing mandatory columns {sorted(absent)}')
    t=sch.field('station_id').type
    if pa.types.is_integer(t): needle=[int(x) for x in ids]
    elif pa.types.is_string(t) or pa.types.is_large_string(t):needle=[str(x) for x in ids]
    else: raise RuntimeError(f'{path}: unsupported station_id type {t}')
    # Filter on the file scan, not in-memory 20+ million case verification rows.
    tbl=pq.read_table(path,columns=cols,filters=[('station_id','in',needle),('lead','in',[0,6])],use_threads=True)
    d=tbl.to_pandas();d['station_id']=d.station_id.astype(str);d['subid']=d.subid.astype(str)
    d['valid_time']=pd.to_datetime(d.valid_time);d['init_time']=pd.to_datetime(d.init_time)
    d['lead']=pd.to_numeric(d.lead,errors='raise').astype(int)
    d=d[d.valid_time.notna()&d.valid_time.dt.year.between(1990,2016)].copy()
    if d.duplicated(key).any():raise RuntimeError(f'{path}: duplicate verification identities')
    return d

for continent,group in STATIONS.groupby('continent'):
    ids=sorted(set(group.station_id.astype(str)))
    f1=ML/f'forecast_verification_cases_{continent}_{SUFF}.parquet'
    f2=MPEM/f'forecast_verification_cases_{continent}_{SUFF}.parquet'
    for f in [f1,f2]:
        if not f.is_file():raise FileNotFoundError(f)
    m=scan_one(f1,ids);p=scan_one(f2,ids)
    # Distinguish product names; compare only matched case identities.
    x=m.merge(p[key+['corrected_mean','corrected_p10','corrected_p90']],on=key,how='inner',validate='one_to_one',suffixes=('_ml','_mpem'))
    if x.empty:raise RuntimeError(f'{continent}: no matched cases')
    matches=group[['continent','station_id','subid']].drop_duplicates()
    x=x.merge(matches,on=['continent','station_id','subid'],how='inner',validate='many_to_one')
    x['valid_month']=x.valid_time.dt.month.astype(int)
    x['valid_year']=x.valid_time.dt.year.astype(int)
    numeric=['qobs_specific_mmday','raw_mean','corrected_mean_ml','corrected_mean_mpem','raw_p10','raw_p90','corrected_p10_ml','corrected_p90_ml','corrected_p10_mpem','corrected_p90_mpem']
    for c in numeric:x[c]=pd.to_numeric(x[c],errors='coerce')
    x=x[np.isfinite(x[numeric]).all(axis=1)].copy()
    for q0,q1 in [('raw_p10','raw_p90'),('corrected_p10_ml','corrected_p90_ml'),('corrected_p10_mpem','corrected_p90_mpem')]:
        if (x[q0]>x[q1]+1e-6).any():raise RuntimeError(f'{continent}: ensemble quantiles reversed {q0}/{q1}')
    delta=(x.corrected_mean_ml-x.corrected_mean_mpem).abs()
    absmax=float(delta.max())
    if absmax>1e-4:raise RuntimeError(f'{continent}: MPEM moved deterministic mean: maximum delta={absmax}')
    if x.duplicated(['continent','station_id','subid','lead','valid_month','valid_year']).any():
        raise RuntimeError(f'{continent}: multiple forecasts per station × lead × valid month × year; cannot define independent yearly cycle')
    report.append({'continent':continent,'ml_rows':len(m),'mpem_rows':len(p),'matched_finite_cases':len(x),'max_abs_ml_mpem_mean_diff':absmax})
    # Keep only cross-checked, eligible station-specific cases.
    allpieces.append(x)
    print(f'{continent}: {len(x):,} matching cases, max ML–MPEM mean Δ={absmax:.2e}',flush=True)

case=pd.concat(allpieces,ignore_index=True)
case.sort_values(['continent','station_id','lead','valid_time'],inplace=True)
case.to_parquet(tab/'FigS08_continuous_casewise_ensemble_v24.parquet',index=False,compression='zstd')

rows=[]
for k,d in case.groupby(['continent','station_id','subid','lead','valid_month'],observed=True,sort=True):
    ny=d.valid_year.nunique()
    if len(d)!=ny:raise RuntimeError(f'{k}: duplicate year within fixed lead/month')
    values={}
    for prefix,col in [('obs','qobs_specific_mmday'),('raw','raw_mean'),('ml','corrected_mean_ml'),('mpem','corrected_mean_mpem')]:
        vals=d[col].to_numpy(float)
        values[f'{prefix}_median']=float(np.median(vals))
        values[f'{prefix}_p10']=float(np.quantile(vals,.1))
        values[f'{prefix}_p90']=float(np.quantile(vals,.9))
    rows.append(dict(zip(['continent','station_id','subid','lead','valid_month'],k),n_years=int(ny),**values))
clim=pd.DataFrame(rows)
clim.to_parquet(tab/'Fig12_S04_interannual_climatology_v24.parquet',index=False,compression='zstd')
# MPEM changes member spread, not across-year distribution of its center.
if not np.allclose(clim[['ml_median','ml_p10','ml_p90']].values,clim[['mpem_median','mpem_p10','mpem_p90']].values,atol=1e-4,rtol=0):
    raise RuntimeError('MPEM center-climatology differs from ML; abort publication figures')
for kind,sel in [('representative',REP),('large',BIG)]:
    base=sel[['continent','station_id','subid']].drop_duplicates().merge(clim,on=['continent','station_id','subid'],how='left')
    for lead in ([0,6] if kind=='representative' else [0]):
        y=base[base.lead.eq(lead)]
        counts=y.groupby(['continent','station_id','subid'],observed=True).agg(n_months=('valid_month','nunique'),min_years=('n_years','min')).reset_index()
        bad=counts[(counts.n_months!=12)|(counts.min_years<12)]
        if not bad.empty:raise RuntimeError(f'{kind}/lead{lead}: 12-month min-12-year data criterion failed: {bad.to_dict(orient="records")}')
meta.mkdir(parents=True,exist_ok=True)
report={'definition':'Interannual P10–P90 is the 10th and 90th percentile ACROSS VERIFICATION YEARS of the ENSEMBLE MEAN for each valid calendar month and fixed lead. Ensemble MEMBER P10/P90 is NEVER used in Fig12 or S04.',
        'mean_preservation_required':True,'casewise_spread_reserved_for':'FigS08','continents':report,'rows_cases':len(case),'rows_climatology':len(clim),'stations':len(STATIONS)}
(meta/'Fig12_S04_interannual_definition_v24.json').write_text(json.dumps(report,indent=2))
print('V24 INTERANNUAL TABLES SUCCESS',json.dumps({'cases':len(case),'clim_rows':len(clim),'stations':len(STATIONS)},indent=2),flush=True)
