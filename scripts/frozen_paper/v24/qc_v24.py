#!/usr/bin/env python3
"""Automated computational checks. Artistic approval remains a human review."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();o=Path(a.out);t=o/'tables';m=o/'metadata';l=o/'logs';l.mkdir(exist_ok=True,parents=True)
errors=[];warnings=[];files={}
for area,expected,prefix in [('main',12,'Fig'),('supp',8,'FigS')]:
  for i in range(1,expected+1):
    id=f'{prefix}{i:02d}';matches=list((o/area).glob(f'{id}_*.pdf'))
    if len(matches)!=1:errors.append(f'{id}: expected precisely one PDF, found {len(matches)}')
    else:
      f=matches[0];files[id]={'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
      if f.stat().st_size<1500:errors.append(f'{id}: PDF suspiciously small')
case=t/'FigS08_continuous_casewise_ensemble_v24.parquet';clim=t/'Fig12_S04_interannual_climatology_v24.parquet'
if not case.exists() or not clim.exists():errors.append('Interannual and continuous case tables absent')
else:
  q=pd.read_parquet(clim)
  c=pd.read_parquet(case,columns=['continent','station_id','subid','lead','valid_month','valid_year','raw_mean','corrected_mean_ml','corrected_mean_mpem','qobs_specific_mmday'])
  for prefix in ['obs','raw','ml','mpem']:
    if (q[f'{prefix}_p10']>q[f'{prefix}_p90']).any():errors.append(f'{prefix}: interannual percentile reversal')
  if not np.allclose(q[['ml_p10','ml_p90','ml_median']].values,q[['mpem_p10','mpem_p90','mpem_median']].values,atol=1e-4,rtol=0):errors.append('MPEM changed interannual distribution of corrected ensemble center')
  vals={'obs':'qobs_specific_mmday','raw':'raw_mean','ml':'corrected_mean_ml','mpem':'corrected_mean_mpem'}
  # Independently recompute a random reproducible sample of case-to-year quantiles.
  sample=q.sample(n=min(30,len(q)),random_state=24)
  for _,r in sample.iterrows():
    z=c[(c.continent==r.continent)&(c.station_id==r.station_id)&(c.subid==r.subid)&(c.lead==r.lead)&(c.valid_month==r.valid_month)]
    if len(z)!=int(r.n_years):errors.append('Interannual group support mismatch');break
    for prefix,col in vals.items():
      for suffix,fun in [('p10',lambda x:np.quantile(x,.1)),('p90',lambda x:np.quantile(x,.9)),('median',np.median)]:
        if not np.isclose(fun(z[col].to_numpy()),r[f'{prefix}_{suffix}'],atol=1e-8):errors.append('Interannual statistics mismatch for '+prefix);break
  audit=json.loads((m/'Fig12_S04_interannual_definition_v24.json').read_text())
  if 'across verification years' not in audit['definition'].casefold():errors.append('Incorrect probabilistic definition')
  if (q.n_years<12).any():
    warnings.append('Some candidate months have <12 years; only selected figures require >=12 per month')
  if c.duplicated(['continent','station_id','subid','lead','valid_month','valid_year']).any():errors.append('Duplicate year/valid month/lead')
if (t/'FigS08_continuous_ensemble_spread_QC.csv').exists():
  z=pd.read_csv(t/'FigS08_continuous_ensemble_spread_QC.csv')
  if len(z)!=6 or (z.n_cases<48).any():errors.append('S08 lacks 3 basins × 2 leads with adequate cases')
else:errors.append('S08 audit missing')
if (t/'FigS04_INTERANNUAL_band_qc_v24.csv').exists():
  b=pd.read_csv(t/'FigS04_INTERANNUAL_band_qc_v24.csv')
  if len(b)<18:errors.append('S04 interannual band support incomplete')
  if (b.mean_interannual_band_width_mmday<0).any():errors.append('Negative S04 band width')
else:errors.append('S04 interannual band audit missing')
if (m/'Fig06_common_scale_v23.json').exists():
  z=json.loads((m/'Fig06_common_scale_v23.json').read_text())
  if z['raw_ylim']!=z['ml_ylim']:errors.append('Fig06 differing vertical axes')
else:errors.append('Fig06 common-scale audit missing')
if (m/'cluster_mapping_audit_v23.json').exists():
  z=json.loads((m/'cluster_mapping_audit_v23.json').read_text());mapping=z['original_to_display']
  if len(mapping)!=15 or set(map(int,mapping.values()))!=set(range(1,16)):errors.append('Cluster display remap inconsistent')
else:errors.append('Missing canonical Fig01 cluster audit')
if (m/'upstream_basin_audit.csv').exists():
  geo=pd.read_csv(m/'upstream_basin_audit.csv')
  if not geo.status.eq('VERIFIED').all():errors.append('One or more accumulated basins unverified')
else:errors.append('Basin geometry audit missing')
warnings.extend(['Source Fig01/FigS01 retained without vector reconstruction; inspect at target print size.',
  'SHAP feature semantics and station naming require manuscript-source confirmation.',
  'Original spatial/temporal Optuna first-35-trial audits are separate from artwork.'])
result={'version':'MASTER_V24','n_main':len([x for x in files if x.startswith('Fig') and not x.startswith('FigS')]),
 'n_supp':len([x for x in files if x.startswith('FigS')]),'scientific_definitions':{'Fig12/FigS04':'Across-year percentiles of one ensemble MEAN per verifying year, calendar month and lead; ensemble member variability EXCLUDED',
 'FigS08':'Casewise ensemble MEMBER P10–P90; observational monthly chronological series'},
 'errors':errors,'warnings':warnings,'artwork':files,'computational_qc_pass':not errors}
(l/'FINAL_QC_V24.json').write_text(json.dumps(result,indent=2,default=str));print(json.dumps(result,indent=2,default=str))
if errors:raise SystemExit('V24 QC FAILED: '+'; '.join(errors))
print('V24 COMPUTATIONAL QC PASS. Visual/editorial review still required.')
