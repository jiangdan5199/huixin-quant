#!/usr/bin/env python3
"""Fast sparse previous-period context using per-period row slices."""
from __future__ import annotations
import numpy as np
import pandas as pd

class PeriodContext:
    def __init__(self,dates,root,tf_dir,tf_cols,n_stocks):
        self.dates=np.asarray(dates,dtype='datetime64[D]');self.cols=tf_cols+['n_days']
        self.tables={};self.indices={};self.source_ends={}
        cal=pd.Series(pd.to_datetime(self.dates))
        periods={'weekly':cal.dt.to_period('W-SUN').astype(str).to_numpy(),'monthly':cal.dt.to_period('M').astype(str).to_numpy()}
        for f in ['weekly','monthly']:
            t=pd.read_parquet(tf_dir/f'{f}.parquet',columns=['sid','period_end']+self.cols)
            t=t.sort_values(['period_end','sid'],kind='stable').reset_index(drop=True)
            ends=np.sort(t.period_end.unique()).astype('datetime64[D]')
            self.tables[f]=(t,ends)
            pids=np.unique(periods[f]);cur=np.searchsorted(pids,periods[f])-1
            self.indices[f]=cur;self.source_ends[f]=ends[np.maximum(cur,0)]
            valid=cur>=0;assert np.all(self.source_ends[f][valid]<self.dates[valid])
    def get(self,ids):
        di,si=ids[:,0],ids[:,1];parts=[]
        for f in ['weekly','monthly']:
            t,ends=self.tables[f];out=np.full((len(ids),len(self.cols)),np.nan,np.float32)
            ix=self.indices[f][di]
            for p in np.unique(ix):
                if p<0:continue
                sel=np.flatnonzero(ix==p);wanted=si[sel]
                block=t[t.period_end==ends[p]]
                vals=block.set_index('sid')[self.cols]
                common=vals.index.intersection(wanted)
                if len(common):
                    positions={int(s):k for k,s in enumerate(wanted)}
                    out[sel[[positions[int(s)] for s in common]]]=vals.loc[common].to_numpy(np.float32)
            out[:,-1]/=5.0;parts.append(out)
        return np.concatenate(parts,axis=1)
    def audit(self):
        return {f:{'period_end_strictly_before_origin':bool(np.all(self.source_ends[f][self.indices[f]>=0]<self.dates[self.indices[f]>=0])),'rows':len(self.tables[f][0]),'n_origin_days_with_prior_period':int((self.indices[f]>=0).sum())} for f in ['weekly','monthly']}
