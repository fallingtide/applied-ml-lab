"""Train, select and freeze the submission using course training CSVs only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
import torch

from final_model import SequenceNet, WINDOW, FEATURE_DIVISORS, feature_frame, returns_series
from strategy_model import OPEN_COST, POLICIES, block_ci, opening_book, simulate_open, target_weights


BASE = Path(__file__).resolve().parent
SEEDS = (11, 29, 47, 71, 101)
SHRINK = (.0625, .125, .25, .5, .75)
SHRINK_CONTROLS = (*SHRINK, 1.)
STEPS, BATCH, GAP, CUTOFF = 300, 128, 60, '2023-09-29'
ARCH = {'rnn32':('rnn',32), 'gru16':('gru',16), 'cnn8':('cnn',8)}
FOLDS = [('2017-2019','2016-12-30','2019-12-31'),
         ('2020-2021','2019-12-31','2021-12-31'), ('2022-2023','2021-12-31',CUTOFF)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def design(x):
    return np.concatenate([x[:,-1],x.mean(1),x.std(1)],axis=1).astype(float)


def mse(y, prediction):
    return float(np.mean((y-prediction)**2))


def load_training(train_dir):
    paths = sorted(Path(train_dir).glob('*.csv'))
    if len(paths) != 14:
        raise ValueError('Expected the 14 original training CSVs')
    train = {p.stem:pd.read_csv(p,parse_dates=['Dt']) for p in paths}
    if 'AAPL' not in train or any(d.empty or d.Dt.isna().any() or d.Dt.max().year > 2023 for d in train.values()):
        raise ValueError('Training inputs must end by 2023')
    calendar = pd.DatetimeIndex(train['AAPL'].Dt)
    if not calendar.is_unique or not calendar.is_monotonic_increasing or any(
            not calendar.equals(pd.DatetimeIndex(d.Dt)) for d in train.values()):
        raise ValueError('Training calendars must be identical, unique and chronological')
    return paths, train, calendar


def _folds(calendar):
    result = []
    for fold, end, val_end in FOLDS:
        j = calendar.get_loc(pd.Timestamp(end))
        inner = j-251
        result.append(dict(fold=fold,inner_end=str(calendar[inner-GAP-1].date()),
            inner_start=str(calendar[inner].date()),outer_train_end=end,
            outer_start=str(calendar[j+GAP+1].date()),outer_end=val_end,
            inner_gap=GAP,outer_gap=GAP))
    return result


def _predict(net, x):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(batch)[:,0].numpy() for batch in x.split(512)]).astype(float)/100.


def run_selection(train_dir, output):
    """Write the full protocol, fit journal, predictions, weights and final lock."""
    started = time.perf_counter()
    torch.set_num_threads(1)
    train_dir, output = Path(train_dir).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output directory')
    paths, train, calendar = load_training(train_dir)
    folds = _folds(calendar)
    train_hash = {f'Data/train/{p.name}':sha(p) for p in paths}
    source_hash = {name:sha(BASE/name) for name in ('train_pipeline.py','final_model.py','strategy_model.py')}
    output.mkdir(parents=True,exist_ok=True)
    protocol = dict(created_at=stamp(), input_scope='Original 2005-2023 training CSVs only',
        sources=source_hash, training_inputs=train_hash, folds=folds, final_cutoff=CUTOFF,
        minimum_gap=GAP, example_shape=[40,14], seeds=list(SEEDS), steps=STEPS, batch=BATCH,
        architectures={name:list(config) for name,config in ARCH.items()},
        shrink_weights=list(SHRINK), diagnostic_unshrunk_weight=1.,
        amendment='A training-only pilot included weight 1 in the coarse grid. This protocol requires positive shrinkage toward the mean and fixes weight 1 as a diagnostic control. The new grid adds 0.75 before fitting.',
        model_target='100 times (simple return minus eligible fitting-label mean)',
        estimator="Mean plus shrink times ensemble residual in simple-return units",
        feature_divisors=FEATURE_DIVISORS,
        optimizer=dict(name='Adam',learning_rate=.001,weight_decay=.001,gradient_clip_norm=1.),
        hypotheses=['RNN can capture short effects with modest capacity',
                    'GRU gating may retain useful observations across the window',
                    'A dilated CNN can use the complete history with a different inductive bias',
                    'Shrinkage may improve daily MSE by reducing noisy deviations from the training mean',
                    'Open execution with a no-trade band or smooth exposure may reduce costs'],
        baselines='Zero, eligible fitting-label mean and alpha100 Ridge on identical scaled last/mean/std summaries',
        selection='Minimum inner pooled MSE across three equal 252-day windows. Ties favor stronger shrinkage, then declaration order.',
        outer_rule='Each fold independently locks the lowest inner MSE candidate, then refits it for its outer period. Outer scores are diagnostic.',
        strategy_selection='Highest mean net daily next-open return on pooled inner windows for the selected forecast. Each window starts in cash. Exact ties favor the declared order.',
        policies=list(POLICIES), cost_per_turnover=OPEN_COST,
        risk='Long/cash only, weights in [0,1], fee on actual traded opening value; old shares earn the overnight move and dividends.',
        versions={'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__})
    write_json(output/'protocol.json',protocol)
    events = []

    def event(kind, **record):
        row = dict(sequence=len(events)+1, at=stamp(), event=kind, **record)
        with (output/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        events.append(row)

    aapl = train['AAPL']
    features = feature_frame(train,market=False,scaled=True,availability=True)
    targets = returns_series(aapl).to_numpy(float)
    locations = np.arange(GAP,len(calendar))
    locations = locations[np.isfinite(targets[locations]) & np.isfinite(targets[locations-1])]
    values = features.to_numpy(np.float32)
    x = np.stack([values[i-WINDOW:i] for i in locations])
    tensor = torch.from_numpy(x)
    y, dates = targets[locations],calendar[locations]
    book = opening_book(aapl,dates)
    assert x.shape[1:] == (40,14) and dates.max().year <= 2023
    curves = []

    def fit_ensemble(fold, phase, config, ids, validation=None):
        common = dict(fold=fold,phase=phase,architecture=config,train_n=len(ids),
                      train_start=str(dates[ids[0]].date()),train_end=str(dates[ids[-1]].date()),
                      validation_start=None if validation is None else str(dates[validation[0]].date()),
                      validation_end=None if validation is None else str(dates[validation[-1]].date()))
        mean = float(y[ids].mean())
        kind, hidden = ARCH[config]
        training_target = torch.from_numpy(((y-mean)*100.).astype(np.float32))
        models = []
        for seed in SEEDS:
            begin = time.perf_counter()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = SequenceNet(x.shape[-1],kind=kind,hidden=hidden)
            optimizer = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
            fixed = ids[np.random.default_rng(seed+9127).choice(len(ids),min(256,len(ids)),replace=False)]
            context = dict(common,seed=seed,steps=STEPS,batch=BATCH,training_mean=mean,
                           parameters=sum(p.numel() for p in model.parameters()))
            event('fit_start',**context)
            for step in range(STEPS+1):
                if step:
                    model.train()
                    index = ids[rng.integers(0,len(ids),size=BATCH)]
                    loss = (model(tensor[index])[:,0]-training_target[index]).square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                if step in (0,100,200,STEPS):
                    score = dict(context,step=step,train_mse=mse(y[fixed],mean+_predict(model,tensor[fixed])),
                        validation_mse=None if validation is None else mse(y[validation],mean+_predict(model,tensor[validation])))
                    curves.append(score)
            event('fit_end',**context, seconds=time.perf_counter()-begin,train_mse=curves[-1]['train_mse'],
                  validation_mse=curves[-1]['validation_mse'])
            models.append(model.eval())
        return mean, models

    def ridge(fold, phase, train_ids, forecast_ids=None):
        context = dict(fold=fold,phase=phase,train_n=len(train_ids),
                       train_start=str(dates[train_ids[0]].date()),train_end=str(dates[train_ids[-1]].date()))
        event('baseline_fit_start',**context)
        model = Ridge(alpha=100).fit(design(x[train_ids]),y[train_ids])
        prediction = None if forecast_ids is None else model.predict(design(x[forecast_ids]))
        event('baseline_fit_end',**context, ridge_mse=None if prediction is None else mse(y[forecast_ids],prediction))
        return model,prediction

    def best_policy(periods):
        values = {name:float(np.concatenate([simulate_open(b,w).net.to_numpy() for b,w in
            [(b,target_weights(signal,name)) for b, signal in periods]]).mean()) for name in POLICIES}
        return max(values,key=values.get),values

    def ranked(rows):
        eligible = [row for row in rows if row['shrink'] in SHRINK]
        return min(eligible,key=lambda row:(row['mse'],row['shrink'],list(ARCH).index(row['architecture'])))

    score_rows, inner_predictions, outer_rows, outer_predictions = [], {}, [], []
    for split in folds:
        fold = split['fold']
        inner_fit = np.flatnonzero(dates <= pd.Timestamp(split['inner_end']))
        inner = np.flatnonzero((dates >= pd.Timestamp(split['inner_start'])) & (dates <= pd.Timestamp(split['outer_train_end'])))
        outer_fit = np.flatnonzero(dates <= pd.Timestamp(split['outer_train_end']))
        outer = np.flatnonzero((dates >= pd.Timestamp(split['outer_start'])) & (dates <= pd.Timestamp(split['outer_end'])))
        assert len(inner) == 252 and dates[inner_fit[-1]] < dates[inner[0]] < dates[outer[0]]
        assert locations[inner[0]]-locations[inner_fit[-1]]-1 >= GAP
        assert locations[outer[0]]-locations[outer_fit[-1]]-1 >= GAP
        _, simple = ridge(fold,'inner',inner_fit,inner)
        anchor = float(y[inner_fit].mean())
        event('inner_baselines',fold=fold,zero=mse(y[inner],0.),training_mean=mse(y[inner],anchor),ridge=mse(y[inner],simple))
        print(f'{fold}: fitting three architectures on the inner training prefix.',flush=True)
        fold_rows = []
        for config in ARCH:
            mean, models = fit_ensemble(fold,'inner',config,inner_fit,inner)
            residual = np.mean([_predict(model,tensor[inner]) for model in models],axis=0)
            for weight in SHRINK_CONTROLS:
                innovation = weight*residual
                row = dict(fold=fold,architecture=config,shrink=weight,n=len(inner),mse=mse(y[inner],mean+innovation),
                           mean_mse=mse(y[inner],mean),ridge_mse=mse(y[inner],simple),zero_mse=mse(y[inner],0.))
                inner_predictions.setdefault((config,weight),[]).append((book[inner],innovation))
                event('candidate_score',**row)
                fold_rows.append(row)
        score_rows.extend(fold_rows)
        winner = ranked(fold_rows)
        config, weight = winner['architecture'],winner['shrink']
        policy, policy_scores = best_policy([inner_predictions[(config,weight)][-1]])
        event('outer_selection_locked',fold=fold,architecture=config,shrink=weight,policy=policy,
              strategy_scores=policy_scores)
        print(f'{fold}: refitting {config} with shrink {weight:g}; selected policy {policy}.',flush=True)
        mean, models = fit_ensemble(fold,'outer_refit',config,outer_fit)
        forecast = mean + weight*np.mean([_predict(model,tensor[outer]) for model in models],axis=0)
        _, simple = ridge(fold,'outer',outer_fit,outer)
        net = simulate_open(book[outer],target_weights(forecast-mean,policy)).net.to_numpy()
        hold = simulate_open(book[outer],np.ones(len(outer))).net.to_numpy()
        diff = (y[outer]-forecast)**2-(y[outer]-mean)**2
        ci = block_ci(diff)
        row = dict(fold=fold,architecture=config,shrink=weight,policy=policy,n=len(outer),
              model_mse=mse(y[outer],forecast),mean_mse=mse(y[outer],mean),ridge_mse=mse(y[outer],simple),
              zero_mse=mse(y[outer],0.),diff_mean=float(diff.mean()),ci_low=ci[0],ci_high=ci[1],
              strategy_return=float(np.prod(1+net)-1),hold_return=float(np.prod(1+hold)-1))
        event('outer_evaluation',**row)
        outer_rows.append(row)
        outer_predictions.append(pd.DataFrame(dict(fold=fold,date=dates[outer],target=y[outer],forecast=forecast,
            training_mean=mean,ridge=simple,net=net,hold_net=hold,past_volatility=x[outer,-1,6]*.02)))

    candidates = pd.DataFrame(score_rows)
    pooled = candidates.groupby(['architecture','shrink'],sort=False,as_index=False).mse.mean()
    final = ranked(pooled.to_dict('records'))
    config, weight = final['architecture'],final['shrink']
    policy, policy_scores = best_policy(inner_predictions[(config,weight)])
    event('final_selection_locked',architecture=config,shrink=weight,policy=policy,
          validation_mse=final['mse'],strategy_scores=policy_scores)
    print(f'Final refit: {config}, shrink {weight:g}, policy {policy}.',flush=True)
    train_ids = np.flatnonzero(dates <= pd.Timestamp(CUTOFF))
    mean, models = fit_ensemble('final','refit',config,train_ids)
    baseline, _ = ridge('final','refit',train_ids)
    kind, hidden = ARCH[config]
    torch.save(dict(config=dict(n_features=14,kind=kind,hidden=hidden),training_mean=mean,
                   shrink=weight,states=[model.state_dict() for model in models]),output/'final_model.pt')

    tables = dict(inner_scores=candidates,pooled_scores=pooled,outer_scores=pd.DataFrame(outer_rows),
                  learning_curves=pd.DataFrame(curves),outer_predictions=pd.concat(outer_predictions,ignore_index=True))
    for name, table in tables.items():
        table.to_csv(output/(name+'.csv'),index=False)
    assert sum(row['event']=='fit_end' for row in events) == 65
    event('checkpoint_exported',checkpoint_sha256=sha(output/'final_model.pt'))
    lock = dict(locked_at=stamp(),architecture=config,shrink=weight,strategy=policy,
                training_mean=mean,fit_n=len(train_ids),final_cutoff=CUTOFF,validation_mse=final['mse'],
                strategy_scores=policy_scores,ridge_coef=baseline.coef_.tolist(),ridge_intercept=float(baseline.intercept_),
                sources=source_hash,training_inputs=train_hash,checkpoint_sha256=sha(output/'final_model.pt'),
                journal_sha256=sha(output/'events.jsonl'),protocol_sha256=sha(output/'protocol.json'),
                evidence_sha256={name+'.csv':sha(output/(name+'.csv')) for name in tables},
                neural_fits=65,selection_scope=protocol['input_scope'],seconds=time.perf_counter()-started)
    assert {f'Data/train/{p.name}':sha(p) for p in paths}==train_hash
    write_json(output/'lock.json',lock)
    return dict(protocol=protocol,lock=lock,**tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run_selection(args.train,args.output)
