# V2.3 editorial and scientific corrections. Injected before V2.2 FIGS registry.
from matplotlib import font_manager as fm
FONTS={x.name for x in fm.fontManager.ttflist}
FONT=next((f for f in ['CMU Serif','Latin Modern Roman','STIXGeneral','DejaVu Serif'] if f in FONTS),'DejaVu Serif')
plt.rcParams.update({'font.family':'serif','font.serif':[FONT,'DejaVu Serif'],
 'mathtext.fontset':'cm','font.size':11,'axes.titlesize':11,'axes.labelsize':10,
 'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42})
OLD_SAVE_V23=save
def save(fig,name,area='main'):
    # Paper captions carry complete figure titles; keep panel labels.
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.remove()
        fig._suptitle=None
    w,h=fig.get_size_inches()
    if w>9.0:fig.set_size_inches(9.0,max(3.2,h*9.0/w),forward=True)
    OLD_SAVE_V23(fig,name,area)

def fig06():
    d=pd.read_parquet(OUT/'tables'/'seasonal_crpsprime_groups.parquet')
    data={sc:d[d.scenario.eq(sc)].groupby(['initial_month','lead'],observed=True).crpsprime.median().reset_index() for sc in [RAW,ML]}
    v=np.concatenate([z.crpsprime.to_numpy(float) for z in data.values()]);v=v[np.isfinite(v)]
    low,high=float(v.min()),float(v.max());pad=max(.02,(high-low)*.05);yl=(low-pad,high+pad)
    fig,ax=plt.subplots(1,3,figsize=(13.2,4.6),layout='constrained',gridspec_kw={'width_ratios':[1.15,1.15,1]})
    for i,sc in enumerate([RAW,ML]):
        for month in range(1,13):
            z=data[sc].loc[data[sc].initial_month.eq(month)].sort_values('lead')
            if len(z)==7:ax[i].plot(month+z.lead,z.crpsprime,'-o',ms=2,lw=1.05,label=MONTH[month-1],alpha=.84)
        ax[i].set_ylim(*yl);ax[i].set_title(f'({chr(97+i)}) {sc}')
        ax[i].set_xticks(range(1,19,2));ax[i].set_xticklabels([MONTH[(k-1)%12] for k in range(1,19,2)])
        ax[i].set_xlabel('Valid month (unwrapped)');ax[i].set_ylabel("Median CRPS'" if i==0 else '');ax[i].grid(alpha=.12)
    z=d.groupby(['scenario','initial_month','lead'],observed=True).crpsprime.median().unstack('scenario').reset_index()
    z['gain']=z[ML]-z[RAW];mat=z.pivot(index='initial_month',columns='lead',values='gain').reindex(index=range(1,13),columns=range(7))
    im=heat(ax[2],mat,'(c) ML minus raw',vmin=-.25,vmax=.25,annotate=True)
    fig.colorbar(im,ax=ax[2],shrink=.75,label="CRPS' gain (positive better)")
    h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=12,fontsize=8,frameon=False,bbox_to_anchor=(.5,-.045))
    (OUT/'metadata'/'Fig06_common_scale_v23.json').write_text(json.dumps({'raw_ylim':yl,'ml_ylim':yl,'computed_from':[low,high]},indent=2))
    save(fig,'Fig06_seasonal_CRPSp_FINAL')

def fig07(g):
    k=['continent','station_id','subid']
    d1=station_change(g,'KGE',lambda a,b:b-a).rename(columns={'gain':'Delta KGE'})
    d2=station_change(g,'RMSE',lambda a,b:np.where(a>0,1-b/a,np.nan)).rename(columns={'gain':'RMSE skill'})
    d3=station_change(g,'CRPS',lambda a,b:np.where(a>0,1-b/a,np.nan)).rename(columns={'gain':'CRPS skill'})
    p=d1.merge(d2,on=k).merge(d3,on=k).merge(pd.read_parquet(OUT/'tables'/'station_area_coordinates.parquet'),on=k,how='inner')
    p=p[np.isfinite(p.model_latitude)&np.isfinite(p.model_longitude)&p.model_latitude.between(-90,90)&p.model_longitude.between(-180,180)]
    p.to_parquet(OUT/'tables'/'spatial_station_skill_v23.parquet',index=False)
    fig,axs=plt.subplots(3,1,figsize=(12.8,10.5),layout='constrained');w=loadworld()
    for a,(m,title) in zip(axs,[('Delta KGE','(a) ΔKGE'),('RMSE skill','(b) Relative RMSE skill'),('CRPS skill','(c) CRPSS relative to raw')]):
        world(a,w);y=p[m].to_numpy(float);mx=max(.12,float(np.nanpercentile(abs(y),90)))
        obj=a.scatter(p.model_longitude,p.model_latitude,c=y,s=6,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-mx,vcenter=0,vmax=mx),rasterized=True,zorder=3,linewidths=0)
        a.set_title(f'{title} | n={len(p):,} stations');fig.colorbar(obj,ax=a,shrink=.8,extend='both',label='Positive = improvement')
    fig.text(.5,.005,'Station median of paired skill over all available initialization months and leads 0–6',ha='center',fontsize=9)
    (OUT/'metadata'/'Fig07_aggregation_v23.json').write_text(json.dumps({'lead_selection':'all 0–6','initialization_selection':'all 12 months','pairing':'within station × init month × lead before computing skill','station_aggregation':'median','mapped_station_count':len(p)},indent=2))
    save(fig,'Fig07_world_skill_maps')

def fig09(g):
    assert (OUT/'metadata'/'cluster_mapping_audit_v23.json').exists(), 'Canonical Fig01 mapping missing'
    cc=pd.read_parquet(OUT/'tables'/'station_cluster.parquet')
    keys=['continent','station_id'] if 'continent' in cc else ['station_id']
    k=get(g,ML,'KGE').merge(cc[keys+['cluster']],on=keys,how='left',validate='many_to_one')
    d=get(g,ML,'CRPSS_raw').merge(cc[keys+['cluster']],on=keys,how='left',validate='many_to_one')
    if k.cluster.isna().mean()>.15 or d.cluster.isna().mean()>.15:raise RuntimeError('Missing clusters')
    k=k[k.lead.eq(0)].groupby(['continent','station_id','cluster'],as_index=False).value.median()
    cs=list(range(1,16));fig,ax=plt.subplots(2,2,figsize=(12.6,7.4),layout='constrained');clip=[]
    for a,groups,labels,kind in [(ax[0,0],[k[k.continent.eq(c)].value.dropna().values for c in CONT],[LABEL[c] for c in CONT],'continent'),(ax[0,1],[k[k.cluster.eq(c)].value.dropna().values for c in cs],[str(c) for c in cs],'cluster')]:
        a.boxplot(groups,showfliers=False,whis=[10,90],medianprops={'color':COL[ML],'linewidth':1.7})
        a.set_xticks(range(1,len(labels)+1));a.set_xticklabels(labels,rotation=25 if kind=='continent' else 0,ha='right' if kind=='continent' else 'center')
        a.axhline(0,color='black',ls=':',lw=.8);a.set_title(f'KGE at lead 0 by {kind}')
        data=np.concatenate([z for z in groups if len(z)]);lo=max(-1.3,float(np.quantile(data,.08))-.1);hi=min(1.05,float(np.quantile(data,.97))+.1)
        if lo>=hi:lo,hi=-1,1
        a.set_ylim(lo,hi);a.set_ylabel('KGE (axis zoom; full data retained)')
        below=int((data<lo).sum());above=int((data>hi).sum());a.text(.02,.02,f'{below} values below axis; {above} above',transform=a.transAxes,fontsize=8.5)
        clip.append({'facet':kind,'ymin':lo,'ymax':hi,'values_below':below,'values_above':above,'n_total':len(data)})
    for a,field,index,labels,title in [(ax[1,0],'continent',CONT,[LABEL[c] for c in CONT],'CRPSS by continent'),(ax[1,1],'cluster',cs,[str(c) for c in cs],'CRPSS by cluster')]:
        z=d.groupby([field,'lead'],observed=True).value.median().unstack('lead').reindex(index=index,columns=range(7))
        im=a.imshow(z.values,cmap='RdBu_r',vmin=-.4,vmax=.4,aspect='auto');a.set_yticks(range(len(labels)));a.set_yticklabels(labels);a.set_xticks(range(7));a.set_xlabel('Lead month');a.set_title(title)
        fig.colorbar(im,ax=a,shrink=.8,extend='both',label='CRPSS vs raw')
    (OUT/'metadata'/'Fig09_axis_clipping_v23.json').write_text(json.dumps(clip,indent=2))
    save(fig,'Fig09_hydrocluster_continent_skill')

def fig10(g):
    k=paired(g,'KGE');k=k[k.lead.eq(0)].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    bounds=[-np.inf,-.41,0,.3,.6,np.inf];labs=['Very poor','Poor','Fair','Good','Very good']
    k['left']=pd.cut(k.a,bounds,labels=labs,right=False);k['right']=pd.cut(k.b,bounds,labels=labs,right=False)
    t1=pd.crosstab(k.left,k.right).reindex(index=labs,columns=labs,fill_value=0)
    s=paired(g,'spread_skill_ratio',ML,MPEM);s=s[s.lead.eq(0)].groupby(['continent','station_id','subid'])[['a','b']].median().reset_index()
    sb=[-np.inf,.5,.8,1.2,np.inf];classes=['SSR <0.5','0.5–0.8','0.8–1.2','SSR >1.2']
    s['left']=pd.cut(s.a,sb,labels=classes,right=False);s['right']=pd.cut(s.b,sb,labels=classes,right=False)
    t2=pd.crosstab(s.left,s.right).reindex(index=classes,columns=classes,fill_value=0)
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    alluvial(ax[0],t1,f'(a) Raw → ML: KGE, n={len(k):,}',labs)
    alluvial(ax[1],t2,f'(b) ML → MPEM: SSR, n={len(s):,}',classes)
    ax[0].text(.5,-.07,'KGE bins: VP < −0.41 | P [−0.41,0) | Fair [0,.3) | Good [.3,.6) | VG ≥.6',transform=ax[0].transAxes,ha='center',fontsize=8.5)
    ax[1].text(.5,-.07,'SSR bins: <.5 | [.5,.8) | [.8,1.2) | ≥1.2',transform=ax[1].transAxes,ha='center',fontsize=8.7)
    before=int(t2.loc['SSR >1.2'].sum());after=int(t2['SSR >1.2'].sum())
    ax[1].text(.5,1.0,f'SSR ≥1.2: {before} → {after} stations',transform=ax[1].transAxes,ha='center',va='top',fontsize=9)
    t1.to_csv(OUT/'tables'/'transition_KGE_lead0.csv');t2.to_csv(OUT/'tables'/'transition_SSR_lead0.csv')
    note={'KGE':{'Very poor':'< -0.41','Poor':'[-0.41,0)','Fair':'[0,0.3)','Good':'[0.3,0.6)','Very good':'≥0.6'},'thresholds':'Study-defined visual bins, not established hydrological standards','SSR':['<0.5','[0.5,0.8)','[0.8,1.2)','≥1.2'],'aggregation':'station median over all initialization months at lead 0','SSR_overdispersed_before_after':[before,after]}
    (OUT/'metadata'/'Fig10_class_thresholds_v23.json').write_text(json.dumps(note,indent=2))
    save(fig,'Fig10_performance_transitions')

def _detail_basin(ax,geometry,lon,lat,color):
    _v2_plot_polygon(ax,geometry,color,alpha=.7)
    lo,la,hi,ha=geometry.bounds;dx=max(.1,(hi-lo)*.12);dy=max(.1,(ha-la)*.12)
    ax.set_xlim(lo-dx,hi+dx);ax.set_ylim(la-dy,ha+dy);ax.set_aspect('equal',adjustable='box')
    ax.scatter([lon],[lat],c='black',s=9,zorder=8);ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_linewidth(.5);sp.set_color('#888')

def fig12():
    df=pd.read_parquet(OUT/'tables'/'annual_cycle_selected_v2.parquet')
    tab=pd.read_csv(OUT/'tables'/'annual_cycle_selection_v2.csv',dtype={'station_id':str,'subid':str})
    polygons=_v2_verified_polygons();n=min(6,len(tab));colors=list(plt.get_cmap('tab10').colors)[:n]
    if n<4:raise RuntimeError('Need at least four representative basins')
    fig=plt.figure(figsize=(13.8,2.2*n+1.9))
    gs=fig.add_gridspec(n+1,3,width_ratios=[1,1,.37],height_ratios=[1.1]+[1]*n,hspace=.46,wspace=.23,top=.98,bottom=.075,left=.07,right=.98)
    ma=fig.add_subplot(gs[0,:]);world(ma,loadworld(),face='#fafafa',edge='#c6c9cc');ma.set_title('(a) Selected basins and station locations')
    for j,site in tab.head(n).reset_index(drop=True).iterrows():
        poly=polygons[(polygons.continent.eq(site.continent))&(polygons.station_id.eq(str(site.station_id)))&(polygons.target_subid.eq(str(site.subid)))]
        if len(poly)!=1:raise RuntimeError(f'Unverified accumulated watershed: {site.station_id}')
        geo=poly.geometry.iloc[0];_v2_plot_polygon(ma,geo,colors[j],alpha=.75)
        ma.scatter([site.model_longitude],[site.model_latitude],c=[colors[j]],edgecolors='k',s=18,zorder=7)
        ma.annotate(str(j+1),(site.model_longitude,site.model_latitude),xytext=(5,4),textcoords='offset points',fontsize=9,fontweight='bold')
        sub=df[(df.continent.eq(site.continent))&(df.station_id.astype(str).eq(str(site.station_id)))&(df.subid.astype(str).eq(str(site.subid)))]
        for col,lead in enumerate([0,6]):
            ax=fig.add_subplot(gs[j+1,col]);z=sub[sub.lead.eq(lead)].sort_values('valid_month')
            if len(z)!=12:raise RuntimeError(f'Incomplete annual cycle: {site.station_id}/L{lead}')
            x=z.valid_month.to_numpy(int)
            for prefix,sc,alpha in [('raw',RAW,.12),('ml',ML,.12),('mpem',MPEM,.22)]:
                ax.fill_between(x,z[f'{prefix}_p10'].to_numpy(float),z[f'{prefix}_p90'].to_numpy(float),color=COL[sc],alpha=alpha,lw=0,label=f'{prefix.upper()} P10–P90')
            ax.plot(x,z.obs.to_numpy(float),color='black',lw=1.8,label='Observed')
            ax.plot(x,z.raw_mean.to_numpy(float),color=COL[RAW],lw=1.35,label='Raw mean')
            ax.plot(x,z.ml_mean.to_numpy(float),color=COL[ML],lw=1.7,label='ML/MPEM mean')
            ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=8.2);ax.grid(alpha=.13)
            ax.set_ylabel('Specific flow (mm d$^{-1}$)')
            ax.set_title(f'{j+1} · {LABEL[site.continent]} · C{int(site.cluster)} · A={site.Area:,.0f} km² · n≥{int(site.min_obs_years)} · L{lead}',fontsize=9)
        detail=fig.add_subplot(gs[j+1,2]);_detail_basin(detail,geo,site.model_longitude,site.model_latitude,colors[j]);detail.set_title(f'{j+1}. Full basin',fontsize=9)
    axes=[a for a in fig.axes if a.get_ylabel().startswith('Specific')]
    h,labels=axes[0].get_legend_handles_labels();fig.legend(h,labels,ncol=6,frameon=False,loc='lower center',bbox_to_anchor=(.5,.012),fontsize=8.8)
    save(fig,'Fig12_representative_cycles_area_map')

def supp04():
    geo=_v2_verified_polygons()
    sites=pd.read_csv(OUT/'tables'/'large_river_candidates_v2.csv',dtype={'station_id':str,'subid':str})
    cases=pd.read_parquet(OUT/'tables'/'annual_cycle_candidates.parquet')
    for k in ['station_id','subid']:cases[k]=cases[k].astype(str)
    keys=['continent','station_id','subid']
    available=geo[['continent','station_id','target_subid']].rename(columns={'target_subid':'subid'})
    sites=sites.merge(available,on=keys,how='inner')
    eu=sites[sites.continent.eq('europe')].sort_values('Area',ascending=False).head(3)
    worldcases=sites[~sites.continent.eq('europe')].sort_values('Area',ascending=False).head(6)
    chosen=pd.concat([eu,worldcases],ignore_index=True).head(8)
    if chosen.empty:raise RuntimeError('No large basin polygons verified')
    n=len(chosen);cols=3;rows=int(np.ceil(n/cols))
    fig=plt.figure(figsize=(13.6,2.6*rows+2.4))
    gs=fig.add_gridspec(rows+1,cols,height_ratios=[1.35]+[1]*rows,hspace=.50,wspace=.25,top=.97,bottom=.075)
    ma=fig.add_subplot(gs[0,:]);world(ma,loadworld(),face='#fafafa',edge='#bfc6ca');colors=list(plt.get_cmap('tab10').colors)
    qc=[]
    for i,site in chosen.iterrows():
        outline=geo[(geo.continent.eq(site.continent))&(geo.station_id.eq(str(site.station_id)))&(geo.target_subid.eq(str(site.subid)))].geometry.iloc[0]
        _v2_plot_polygon(ma,outline,colors[i%len(colors)],alpha=.66)
        ma.scatter(site.model_longitude,site.model_latitude,c=[colors[i%len(colors)]],s=14,zorder=6)
        ma.annotate(str(i+1),(site.model_longitude,site.model_latitude),xytext=(4,4),textcoords='offset points',fontsize=9)
        z=cases[(cases.continent.eq(site.continent))&(cases.station_id.eq(str(site.station_id)))&(cases.subid.eq(str(site.subid)))&(cases.lead.eq(0))].sort_values('valid_month')
        if len(z)!=12:raise RuntimeError(f'Incomplete high-area basin: {site.station_id}')
        ax=fig.add_subplot(gs[i//cols+1,i%cols]);x=z.valid_month.to_numpy(int)
        for prefix,color,opacity in [('raw',COL[RAW],.12),('ml',COL[ML],.15),('mpem',COL[MPEM],.25)]:
            lower=z[f'{prefix}_p10'].to_numpy(float);upper=z[f'{prefix}_p90'].to_numpy(float)
            widths=upper-lower
            if (~np.isfinite(widths)).any() or (widths<-1e-7).any():raise RuntimeError(f'Invalid ensemble interval: {site.station_id}/{prefix}')
            ax.fill_between(x,lower,upper,color=color,alpha=opacity,lw=0,label=f'{prefix.upper()} casewise P10–P90')
            qc.append({'station_id':str(site.station_id),'continent':site.continent,'lead':0,'scenario':prefix,
               'min_years':int(z.n_years.min()),'mean_bandwidth_mmday':float(np.mean(widths)),
               'nearzero_months_width_lt_0.005':int((widths<.005).sum()),
               'definition':'P10/P90 computed within each forecast case; then each quantile averaged across years. Does NOT represent full interannual uncertainty.'})
        ax.plot(x,z.obs.to_numpy(float),'k-',lw=1.8,label='Observed')
        ax.plot(x,z.raw_mean.to_numpy(float),color=COL[RAW],lw=1.2,label='Raw mean')
        ax.plot(x,z.ml_mean.to_numpy(float),color=COL[ML],lw=1.5,label='ML/MPEM mean')
        river=str(site.get('river_name','')).strip();verified=site.get('identification_status','')=='VERIFIED' and river
        name=river if verified else f'Model basin {site.station_id} (unverified name)'
        ax.set_title(f'{i+1}. {name} | {LABEL[site.continent]}\nA={site.Area/1000:,.0f}×10³ km²',fontsize=8.9)
        ax.set_xticks(range(1,13));ax.set_xticklabels(MONTH,fontsize=8.3);ax.grid(alpha=.13);ax.set_ylabel('mm d$^{-1}$')
    ma.set_title('(a) Verified accumulated upstream basins')
    pd.DataFrame(qc).to_csv(OUT/'tables'/'FigS04_band_width_qc_v23.csv',index=False)
    hh,ll=fig.axes[1].get_legend_handles_labels();fig.legend(hh,ll,loc='lower center',ncol=4,frameon=False,fontsize=8.8,bbox_to_anchor=(.5,.01))
    save(fig,'FigS04_large_rivers_annual_cycles','supp')

def fig05(g):
    fig,axes=plt.subplots(2,3,figsize=(14,7.7),layout='constrained')
    for ax,metric,ref,title in [
        (axes[0,0],'CRPSS_raw',0,'(a) CRPSS vs raw'),
        (axes[0,2],'spread_skill_ratio',1,'(c) Spread–skill ratio'),
        (axes[1,0],'coverage_80',.8,'(d) Coverage of central 80% interval'),
        (axes[1,1],'coverage_90',.9,'(e) Coverage of central 90% interval')]:
        line(ax,g,metric,[ML,MPEM] if metric=='CRPSS_raw' else [RAW,ML,MPEM],ref=ref)
        ax.set_title(title)
    paired_crps=paired(g,'CRPS',ML,MPEM)
    paired_crps['delta']=paired_crps.b-paired_crps.a
    z=paired_crps.groupby('lead').delta.agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75)]).reindex(range(7))
    ax=axes[0,1];ax.axhline(0,color='k',ls=':',lw=.8)
    ax.plot(range(7),z.iloc[:,0].values,'o-',color=COL[MPEM],lw=1.7,ms=3)
    ax.fill_between(range(7),z.iloc[:,1].values,z.iloc[:,2].values,color=COL[MPEM],alpha=.16)
    ax.set_title('(b) Paired CRPS: MPEM minus ML');ax.set_ylabel('CRPS difference (positive = worse)');ax.set_xlabel('Lead month');ax.set_xticks(range(7));ax.grid(alpha=.14)
    p=paired(g,'spread_skill_ratio',ML,MPEM)
    p=p.groupby(['continent','station_id','lead'],observed=True)[['a','b']].median().reset_index()
    zz=p.groupby('lead').agg(before=('a',lambda a:float(np.mean(a>1.2))),after=('b',lambda b:float(np.mean(b>1.2)))).reindex(range(7))
    ax=axes[1,2];ax.plot(range(7),100*zz.before,'o-',color=COL[ML],label='ML',lw=1.8)
    ax.plot(range(7),100*zz.after,'o-',color=COL[MPEM],label='ML + MPEM',lw=1.8)
    ax.set_title('(f) Fraction of stations with SSR > 1.2');ax.set_ylabel('Station fraction (%)');ax.set_xlabel('Lead month');ax.set_xticks(range(7));ax.grid(alpha=.14)
    axes[0,0].legend(frameon=False,fontsize=8.5);axes[0,2].legend(frameon=False,fontsize=8)
    ax.legend(frameon=False,fontsize=8)
    (OUT/'metadata'/'Fig05_CRPS_SSR_interpretation_v23.json').write_text(json.dumps({'crps_delta':'paired station × initialization × lead CRPS(MPEM)−CRPS(ML); positive denotes degradation','SSR_overdispersed':'fraction of stations with median SSR over initialization months >1.2, by lead','caution':'Median spread–skill ratio close to 1 does not imply station-wise calibration'},indent=2))
    save(fig,'Fig05_probabilistic_MPEM_reliability')

_PREV_SUPP07=supp07
def supp07(g):
    _PREV_SUPP07(g)
    folder=OUT/'supp'
    for ext in ('pdf','png'):
        old=folder/f'FigS07_seasonal_ablations.{ext}'
        if old.exists():old.rename(folder/f'FigS07_seasonality_diagnostics.{ext}')
