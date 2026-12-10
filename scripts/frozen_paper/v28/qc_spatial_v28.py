#!/usr/bin/env python3
"""Strict V28 QC: exact PDF preservation, score equality, recovered geocodes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()

def keys(d):
    for col in ['station_id','subid']:d[col]=d[col].astype(str)
    return d

if __name__=='__main__':
    base,new,expected=map(Path,sys.argv[1:4])
    report={'version':'V28_FIG07_SPATIAL_RECOVERY','errors':[]}
    errors=report['errors']
    old_files={f.relative_to(base).as_posix():f for folder in ('main','supp') for f in (base/folder).glob('*.pdf')}
    new_files={f.relative_to(new).as_posix():f for folder in ('main','supp') for f in (new/folder).glob('*.pdf')}
    target='main/Fig07_world_skill_maps.pdf'
    if len(old_files)!=20 or len(new_files)!=20 or set(old_files)!=set(new_files):errors.append(f'Expected 20 PDF files same names, got old={len(old_files)} new={len(new_files)}')
    modified=[]
    for name in sorted(set(old_files)&set(new_files)):
        if digest(old_files[name])!=digest(new_files[name]):modified.append(name)
    if modified != [target]:errors.append(f'Unauthorized or missing PDF changes: {modified} (required only {target})')
    for folder in ('main','supp'):
        a={p.name:p for p in (base/folder).glob('*.png') if 'Fig07_world_skill_maps' not in p.name}
        b={p.name:p for p in (new/folder).glob('*.png') if 'Fig07_world_skill_maps' not in p.name}
        if set(a)!=set(b):errors.append(f'Non-Fig07 PNG inventory changed in {folder}')
        for name in set(a)&set(b):
            if digest(a[name])!=digest(b[name]):errors.append(f'Other PNG changed: {folder}/{name}')
    col=['continent','station_id','subid'];scores=['Delta KGE','RMSE skill','CRPS skill']
    old=keys(pd.read_parquet(base/'tables'/'spatial_station_skill_v23.parquet'))
    rec=keys(pd.read_parquet(new/'tables'/'spatial_station_skill_v23.parquet'))
    report['n_mapped_previous']=len(old);report['n_mapped_v28']=len(rec)
    report['n_extra_mapped']=len(rec)-len(old)
    if len(old)!=1262:errors.append(f'Unexpected original map count {len(old)} (expected 1262)')
    if len(rec)!=1332:errors.append(f'Expected 1332 mappable, got {len(rec)}')
    if rec.duplicated(col).any() or old.duplicated(col).any():errors.append('Duplicate station keys in skill tables')
    overlap=old[col+scores].merge(rec[col+scores],on=col,how='outer',indicator=True,suffixes=('_v27','_v28'))
    changes=overlap[overlap._merge.eq('right_only')]
    lost=overlap[overlap._merge.eq('left_only')]
    report['n_recovered_stations']=len(changes)
    report['n_lost_original_stations']=len(lost)
    if len(changes)!=70 or len(lost)!=0:errors.append(f'Expected exactly 70 new and 0 lost; got {len(changes)} new and {len(lost)} lost')
    common=overlap[overlap._merge.eq('both')]
    for s in scores:
        if not np.allclose(common[s+'_v27'],common[s+'_v28'],atol=1e-12,rtol=1e-12,equal_nan=True):
            errors.append(f'Existing station numeric skill changed: {s}')
    # Full spatial eligibility is 1,334; the 2 remaining sites lack the paired KGE required by the map.
    recovered_coords=pd.read_parquet(new/'tables'/'station_area_coordinates.parquet')
    report['n_geocoded_metric_stations']=len(recovered_coords)
    if len(recovered_coords)!=1334:errors.append('Expected 1334 unique geocoded stations')
    if recovered_coords.duplicated(col).any():errors.append('Non-unique recovered coordinate table')
    prev_hash=digest(base/'tables'/'group_metrics.parquet')
    new_hash=digest(new/'tables'/'group_metrics.parquet')
    report['frozen_group_metrics_identical']=prev_hash==new_hash
    if prev_hash!=new_hash:errors.append('Frozen numerical group metrics altered')
    # Compare newly mapped set with V1 independent recovery audit when available.
    f=expected/'spatial_geocoding_recoverable_stations.csv'
    if f.exists():
        audit_keys=keys(pd.read_csv(f,dtype={'station_id':str,'subid':str}))
        a=set(map(tuple,audit_keys[col].itertuples(index=False,name=None)))
        b=set(map(tuple,changes[col].itertuples(index=False,name=None)))
        report['independent_recovery_match']=a==b
        if a!=b:errors.append(f'Recovered station IDs differ from independent prior audit, {len(a)} vs {len(b)}')
    else:
        report['independent_recovery_match']='NOT_AVAILABLE'
    # Check rendered count using figure metadata.
    fmeta=new/'metadata'/'Fig07_aggregation_v23.json'
    if not fmeta.exists():errors.append('Fig07 aggregation metadata not generated')
    else:
        m=json.loads(fmeta.read_text());report['rendered_count']=m.get('mapped_station_count')
        if m.get('mapped_station_count')!=1332:errors.append('Figure 7 metadata count is not 1332')
    report.update({'main_pdfs':len(list((new/'main').glob('*.pdf'))),'supp_pdfs':len(list((new/'supp').glob('*.pdf'))),'changed_pdf_files':modified,'unmodified_pdfs_byte_identical':len(old_files)-len(modified),'pass':not errors})
    dest=new/'logs'/'FINAL_QC_V28.json';dest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if errors:sys.exit(2)
