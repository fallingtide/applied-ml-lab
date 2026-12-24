"""Training data audit and market/stock context comparisons for AAPL."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from final_model import _frame, returns_series
from strategy_model import block_ci
from train_pipeline import _folds, load_training, sha, stamp, write_json

BASE = Path(__file__).resolve().parent
MARKET = ('SPY', 'XLK')
PEERS = ('MSFT', 'GOOG')
FIELDS = ('Adj Close', 'Close', 'Open', 'High', 'Low', 'Volume', 'Factor', 'Div')


def audit_training(train):
    """Summarize raw masks, calendars and corporate actions before transforms."""
    calendar = pd.DatetimeIndex(train['AAPL'].Dt)
    datasets,missing,events=[],[],[]
    for symbol,raw in sorted(train.items()):
        dates=pd.DatetimeIndex(raw.Dt)
        close=raw.Close.notna().to_numpy()
        first=np.flatnonzero(close)
        factor_event=raw.Factor.gt(1.0001)
        datasets.append(dict(ticker=symbol, rows=len(dates),
            first_valid_close=str(dates[first[0]].date()) if len(first) else None,
            leading_close_gaps=int(first[0]) if len(first) else len(dates),
            missing_after_first_close=int((~close[first[0]:]).sum()) if len(first) else 0,
            factor_events=int(factor_event.sum()),duplicates=int(dates.duplicated().sum()),
            out_of_order=int((dates[1:]<dates[:-1]).sum()),aapl_calendar=bool(dates.equals(calendar))))
        for field in FIELDS:
            na=raw[field].isna().to_numpy()
            known=np.flatnonzero(~na)
            lo,hi=(known[0],known[-1]+1) if len(known) else (len(na),len(na))
            missing.append(dict(ticker=symbol,field=field,total=int(na.sum()),leading=int(lo),
                interior=int(na[lo:hi].sum()),trailing=int(len(na)-hi)))
        aligned=returns_series(raw).reindex(dates).to_numpy(float)
        raw_r=raw.Close/raw.Close.shift(1)-1
        vol_ratio=raw.Volume/raw.Volume.shift(1).replace(0,np.nan)
        for i in np.flatnonzero(factor_event):
            events.append(dict(ticker=symbol,date=str(dates[i].date()),factor=float(raw.Factor.iloc[i]),
                raw_close_return=float(raw_r.iloc[i]),split_aware_return=float(aligned[i]),
                raw_volume_ratio=float(vol_ratio.iloc[i])))
    return dict(data_quality=pd.DataFrame(datasets),missing_by_field=pd.DataFrame(missing),
                factor_events=pd.DataFrame(events))


def _asset_features(raw, calendar, prefix):
    frame=_frame(raw).reindex(calendar)
    r=returns_series(frame).replace([np.inf,-np.inf],np.nan)
    valid=r.rolling(20,min_periods=20).count().eq(20)
    columns=pd.DataFrame({
        prefix+'_last':(50.*r).clip(-25.,25.),
        prefix+'_mean5':(50.*r.rolling(5,min_periods=5).mean()).clip(-25.,25.),
        prefix+'_magnitude20':(50.*r.abs().rolling(20,min_periods=20).mean()).clip(0.,25.),
        prefix+'_available20':valid.astype(float)})
    return r,columns.shift(1).fillna(0.)


def designs(train, calendar):
    """Identical AAPL examples, with blocks appended for market and peer assets."""
    y,local=_asset_features(train['AAPL'],calendar,'aapl')
    prior_vol=y.rolling(20,min_periods=20).std(ddof=0).shift(1)
    local=local.assign(aapl_vol20=(50.*prior_vol).clip(0.,25.))
    extras={s:_asset_features(train[s],calendar,s.lower())[1] for s in (*MARKET,*PEERS)}
    reference=pd.concat([local,*[extras[s] for s in MARKET]],axis=1)
    peer=pd.concat([reference,*[extras[s] for s in PEERS]],axis=1)
    return y,prior_vol,{'AAPL':local,'Market':reference,'Market + peers':peer}


def shrink_sensitivity(outer_predictions, outer_scores):
    """Undo shrinkage for the same fitted networks, with no additional fitting."""
    rows=[]
    for chosen in outer_scores.itertuples():
        group=outer_predictions[outer_predictions.fold.eq(chosen.fold)]
        mean=group.training_mean.to_numpy(float)
        forecast=group.forecast.to_numpy(float)
        actual=group.target.to_numpy(float)
        unshrunk=mean+(forecast-mean)/chosen.shrink
        a=(actual-forecast)**2
        b=(actual-unshrunk)**2
        lo,hi=block_ci(a-b)
        rows.append(dict(fold=chosen.fold,architecture=chosen.architecture,weight=chosen.shrink,
                         shrunk_mse=float(a.mean()),unshrunk_mse=float(b.mean()),
                         difference=float((a-b).mean()),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


def stratified_gain_interval(parts, baseline, draws=3000, block=20):
    """Resample paired loss differences separately within each development fold."""
    rng = np.random.default_rng(231)
    total = np.zeros(draws)
    n = 0
    for piece in parts:
        length = len(piece)
        n += length
        if length <= block:
            total += np.sum(piece)
            continue
        count = (length+block-1)//block
        starts = rng.integers(0,length-block+1,size=(draws,count))
        indices = (starts[:,:,None]+np.arange(block)).reshape(draws,-1)[:,:length]
        total += piece[indices].sum(axis=1)
    return np.quantile(100.*total/(n*baseline),[.00625,.99375]).tolist()


def run_asset_audit(train_dir, output):
    """Evaluate only AAPL and the added market/individual-stock blocks."""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    files,train,calendar = load_training(train_dir)
    output.mkdir(parents=True,exist_ok=True)
    folds = _folds(calendar)
    write_json(output/'protocol.json',dict(created_at=stamp(),
        scope='Training-only replay of the market and individual-stock forecast comparison',
        source_sha256={name:sha(BASE/name) for name in ('development_audit.py','train_pipeline.py','final_model.py','strategy_model.py')},
        train_sha256={p.name:sha(p) for p in files}, folds=folds,
        asset_blocks={'market':list(MARKET),'stocks':list(PEERS)},targets=['signed','magnitude'],alpha=100,
        comparison='Common labels, nested chronology, 60 trading-row gaps and matched feature additions. All added prices are lagged.',
        intervals='Moving-block paired loss gain with 98.75% intervals for the four comparisons.',
        checkpoint_selection='The grading checkpoint and original execution rule were already locked.'))
    target,vol,features = designs(train,calendar)
    valid = target.notna() & vol.notna()
    contrasts = {}
    rows,events = [],[]

    def event(kind,**details):
        record = dict(sequence=len(events)+1,event=kind,at=stamp(),**details)
        events.append(record)
        with (output/'events.jsonl').open('a') as fp:
            fp.write(json.dumps(record,allow_nan=False)+'\n')

    for fold in folds:
        fit_dates = calendar[valid & (calendar<=pd.Timestamp(fold['outer_train_end']))]
        val_dates = calendar[valid & (calendar>=pd.Timestamp(fold['outer_start'])) & (calendar<=pd.Timestamp(fold['outer_end']))]
        assert calendar.get_loc(val_dates[0])-calendar.get_loc(fit_dates[-1])-1>=60
        assert val_dates[-1]<pd.Timestamp('2024-01-01')
        for label,y in [('signed',target),('magnitude',target.abs())]:
            actual=y.loc[val_dates].to_numpy(float)
            losses={}
            for name,frame in features.items():
                context=dict(fold=fold['fold'],target=label,design=name,columns=frame.shape[1],
                             fit_end=str(fit_dates[-1].date()),validation_start=str(val_dates[0].date()),
                             validation_end=str(val_dates[-1].date()),n=len(actual))
                event('fit_start',**context)
                estimator=Ridge(alpha=100).fit(frame.loc[fit_dates],100.*y.loc[fit_dates])
                forecast=estimator.predict(frame.loc[val_dates])/100.
                if label=='magnitude':forecast=np.maximum(forecast,0.)
                losses[name]=(actual-forecast)**2
                row=dict(**context,mse=float(losses[name].mean()))
                event('fit_end',**row)
                rows.append(row)
            for key,a,b in [('Add SPY and XLK','AAPL','Market'),('Add MSFT and GOOG','Market','Market + peers')]:
                contrasts.setdefault((label,key),[]).append((losses[a],losses[a]-losses[b]))

    pooled=[]
    for (label,name),data in contrasts.items():
        reference=float(np.concatenate([m for m,_ in data]).mean())
        parts=[d for _,d in data]
        combined=np.concatenate(parts)
        lo,hi=stratified_gain_interval(parts,reference)
        positive=sum(piece.mean()>0 for piece in parts)
        pooled.append(dict(target=label,comparison=name,n=len(combined),gain_pct=100.*float(combined.mean())/reference,
                          ci_low_pct=lo,ci_high_pct=hi,positive_folds=positive,supported=bool(lo>0 and positive>=2)))
    tables=dict(cross_asset_folds=pd.DataFrame(rows),cross_asset_pooled=pd.DataFrame(pooled))
    for name,frame in tables.items():frame.to_csv(output/(name+'.csv'),index=False)
    write_json(output/'audit.json',dict(completed_at=stamp(),fits=sum(e['event']=='fit_end' for e in events),
        training_only=True,protocol_sha256=sha(output/'protocol.json'),journal_sha256=sha(output/'events.jsonl'),
        table_sha256={n+'.csv':sha(output/(n+'.csv')) for n in tables}))
    return tables


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(run_asset_audit(args.train,args.output)['cross_asset_pooled'].to_string(index=False))
