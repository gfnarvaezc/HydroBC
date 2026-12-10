#!/usr/bin/env python3
"""Recover full geolocation support from FROZEN outer-test metric records.
Read-only sources. Only writes new V28 station_area_coordinates.parquet.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

CONT=['africa','asia','europe','ice-greenland','n-america','oceania','s-america']
SUFF='by_initial_month_mean_log_residual_ensemble_mean_shift'
KEY=['continent','station_id','subid']
COORD=['model_latitude','model_longitude']

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def keys_norm(d):
    for c in ['station_id','subid']:
        d[c]=d[c].astype('string').fillna('nan').astype(str)
    d['continent']=d['continent'].astype(str)
    return d

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--root',required=True)
    a.add_argument('--v27',required=True)
    a.add_argument('--out',required=True)
    args=a.parse_args()
    root,v27,out=map(Path,[args.root,args.v27,args.out])
    logs=out/'logs';logs.mkdir(parents=True,exist_ok=True)
    sources=[]; parts=[]; detail=[]
    for cont in CONT:
        f=root/'final_outer_test'/'evaluation'/f'forecast_metrics_{cont}_{SUFF}.parquet'
        if not f.is_file():raise FileNotFoundError(f)
        sources.append(str(f))
        d=pd.read_parquet(f,columns=KEY+COORD+['Area'])
        keys_norm(d)
        for c in COORD+['Area']:d[c]=pd.to_numeric(d[c],errors='coerce')
        d=d[np.isfinite(d.model_latitude)&np.isfinite(d.model_longitude)&d.model_latitude.between(-90,90)&d.model_longitude.between(-180,180)]
        if d.empty:raise RuntimeError(f'No usable coordinates: {cont}')
        unique_positions=d[KEY+COORD].drop_duplicates()
        contradictory=unique_positions.groupby(KEY,dropna=False).size()
        contradictory=contradictory[contradictory!=1]
        if len(contradictory):
            path=logs/f'AMBIGUOUS_COORDINATES_{cont}.csv'
            unique_positions.merge(contradictory.reset_index()[KEY],on=KEY).to_csv(path,index=False)
            raise RuntimeError(f'{len(contradictory)} sites have multiple coordinate pairs; see {path}. Refusing arbitrary choice.')
        # Keep one geocoded row per site. Area is NOT used in the map itself.
        d=d.sort_values('Area',na_position='last')
        p=d[KEY+['Area']+COORD].drop_duplicates(KEY,keep='first')
        parts.append(p)
        detail.append({'continent':cont,'n_valid_geocoded_stations':len(p),'n_coordinate_pairs':len(unique_positions)})
        del d
    allgeo=pd.concat(parts,ignore_index=True)
    if allgeo.duplicated(KEY).any():raise RuntimeError('Duplicate station keys across continent files')
    if len(allgeo)!=1334:raise RuntimeError(f'Expected 1,334 geocoded outer stations, found {len(allgeo)}; investigate input drift')
    old=pd.read_parquet(v27/'tables'/'station_area_coordinates.parquet')
    keys_norm(old)
    for c in COORD:old[c]=pd.to_numeric(old[c],errors='coerce')
    old=old[np.isfinite(old.model_latitude)&np.isfinite(old.model_longitude)&old.model_latitude.between(-90,90)&old.model_longitude.between(-180,180)].drop_duplicates(KEY)
    common=old[KEY+COORD].merge(allgeo[KEY+COORD],on=KEY,validate='one_to_one',suffixes=('_old','_new'))
    mismatch=np.zeros(len(common),bool)
    for c in COORD:
        mismatch|=~np.isclose(common[c+'_old'],common[c+'_new'],rtol=0,atol=1e-8)
    if mismatch.any():
        path=logs/'COORDINATE_CONFLICTS.csv'
        common.loc[mismatch].to_csv(path,index=False)
        raise RuntimeError(f'{mismatch.sum()} original station positions conflict with recovered positions: {path}')
    dest=out/'tables'/'station_area_coordinates.parquet'
    if dest.is_symlink() or dest.exists():raise RuntimeError(f'Expected non-existent V28-owned metadata table, found {dest}')
    allgeo.sort_values(KEY).to_parquet(dest,index=False)
    report={'version':'V28_SPATIAL_COORDINATE_RECOVERY','source_metric_files':sources,
            'continent_support':detail, 'n_geocoded_all_outer':len(allgeo),
            'n_old_valid_sites':len(old),'n_old_coordinates_compared':len(common),
            'coordinate_conflicts':int(mismatch.sum()),
            'new_coordinate_table':str(dest),
            'frozen_group_metrics_sha256':sha256(out/'tables'/'group_metrics.parquet'),
            'note':'Coordinates only. No model fitting, scoring, station eligibility changes, or recalculation of forecast verification.'}
    (out/'metadata'/'FIG07_COORDINATE_RECOVERY_V28.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'n_old_valid':len(old),'n_recovered':len(allgeo),'coordinate_conflicts':0},indent=2),flush=True)

if __name__=='__main__':main()
