"""Recompute every reported score from saved runs and optionally refit models."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, auc,
                            balanced_accuracy_score, confusion_matrix, f1_score,
                            precision_recall_curve, precision_score, recall_score)
import analysis_pipeline_FINAL as src

def metrics(y, probability, threshold):
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, probability)
    return dict(accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                precision_margin=precision_score(y, pred, zero_division=0),
                recall_margin=recall_score(y, pred, zero_division=0),
                f1_margin=f1_score(y, pred, zero_division=0),
                specificity_credit=tn/(tn+fp),
                average_precision_margin=average_precision_score(y, probability),
                pr_auc_margin=auc(recall, precision), tn=tn, fp=fp, fn=fn, tp=tp)

def main(data, results, refit=False):
    manifest = json.loads((results/'run_manifest.json').read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest() != manifest['data_sha256']:
        raise ValueError('CSV does not match the completed analysis')
    if src.file_sha256(Path(src.__file__)) != manifest['script_sha256']:
        raise ValueError('Analysis script differs from the executed script')
    df = src.load_data(data)
    src.add_recency(df, [])
    y = (df.Status == src.POSITIVE).to_numpy().astype(int)
    tr, te = src.train_test_split(np.arange(len(y)), test_size=src.TEST_SIZE,
                                 stratify=y, random_state=src.SEED)
    train = df.iloc[tr].copy().reset_index(drop=True)
    test = df.iloc[te].copy().reset_index(drop=True)
    performance = pd.read_csv(results/'tables/model_performance.csv')
    confusion = pd.read_csv(results/'tables/confusion_matrix_counts.csv')
    checks = 0
    for spec, rows in performance.groupby('spec', sort=False):
        z = np.load(results/f'predictions_{spec}.npz', allow_pickle=False)
        np.testing.assert_array_equal(z['y_test'], y[te])
        np.testing.assert_array_equal(z['y_train'], y[tr])
        ctx = None
        for row in rows.itertuples():
            probabilities = z[row.model_key+'__runs']
            thresholds = z[row.model_key+'__threshold']
            if len(probabilities) != row.n_final_runs or len(thresholds) != row.n_final_runs:
                raise AssertionError('Run count mismatch')
            values = pd.DataFrame([metrics(y[te], p, t) for p, t in zip(probabilities, thresholds)])
            for name in src.METRIC_COLUMNS:
                np.testing.assert_allclose(values[name].mean(), getattr(row, name), rtol=0, atol=1e-12)
                checks += 1
            counts = confusion[(confusion.spec==spec)&(confusion.model_key==row.model_key)].iloc[0]
            for name in ['tn','fp','fn','tp']:
                np.testing.assert_allclose(values[name].mean(), counts[name+'_mean'], rtol=0, atol=1e-12)
                checks += 1
            if row.family not in src.ANN_FAMILIES:
                selected = src.f1_optimal_threshold(y[tr], z[row.model_key+'__oof'])
                np.testing.assert_allclose(selected, thresholds.item(), rtol=0, atol=1e-12)
                checks += 1
            if refit and row.model_key in ('logistic_baseline','rf_ga','hgb_ga','ann_logistic_ga','ann_relu_ga'):
                if ctx is None:
                    ctx = src.build_context(spec, train, test, y[tr], y[te], src.make_cv(y[tr]))
                params = json.loads(row.params)
                oof, _, _, seeds = src.oof_probability_runs(ctx, row.family, params, 1)
                probability, _, _ = src.final_test_runs(ctx, row.family, params, seeds)
                np.testing.assert_allclose(probability[0], probabilities[0], rtol=0, atol=1e-12)
                if row.family in src.ANN_FAMILIES:
                    np.testing.assert_allclose(src.f1_optimal_threshold(y[tr], oof[0]), thresholds[0], rtol=0, atol=1e-12)
                else:
                    np.testing.assert_allclose(oof[0], z[row.model_key+'__oof'], rtol=0, atol=1e-12)
                checks += 2
                print('Refit matched', spec, row.model_key, flush=True)
    report = dict(analysis_version=src.ANALYSIS_VERSION, checks=checks,
                  models=len(performance), fresh_refits=refit, all_passed=True)
    (results/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--refit', action='store_true')
    main(**vars(parser.parse_args()))
