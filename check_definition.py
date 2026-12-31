"""Check snapshot recency, input integrity, partitioning and rank ties offline."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import analysis_pipeline_FINAL as src
from accounting_checks import capacity, amount_share, amt_audit

def main(data):
    original = hashlib.sha256(data.read_bytes()).hexdigest()
    df = src.load_data(data)
    dates = df.TransactionDate.copy()
    src.add_recency(df, [])
    expected = (pd.Timestamp('2023-12-06') - dates).dt.days.to_numpy()
    np.testing.assert_array_equal(df.DaysSinceLastRecordedTransaction, expected)
    if not (df.DaysSinceLastRecordedTransaction >= 0).all():
        raise AssertionError('Transaction after snapshot')
    historical = (pd.Timestamp('2024-03-19') - dates).dt.days.to_numpy()
    np.testing.assert_array_equal(historical - expected, np.full(len(df), 104))
    future = df.iloc[:1].copy()
    future['TransactionDate'] = pd.Timestamp('2023-12-07')
    try:
        src.add_recency(future, [])
    except ValueError:
        pass
    else:
        raise AssertionError('Future transaction was accepted')
    y = (df.Status == 'Margin').to_numpy().astype(int)
    tr, te = src.train_test_split(np.arange(len(y)), test_size=src.TEST_SIZE,
                                 stratify=y, random_state=src.SEED)
    if set(tr) & set(te) or len(tr)+len(te) != len(df):
        raise AssertionError('Invalid split')
    seen = np.zeros(len(tr), int)
    for training, validation in src.make_cv(y[tr]):
        if set(training) & set(validation):
            raise AssertionError('Fold overlap')
        seen[validation] += 1
    np.testing.assert_array_equal(seen, np.ones(len(tr), int))
    # Ties share the boundary capacity. Physical row order must not decide it.
    w, n = capacity(np.array([.9, .8, .8, .1]), 2)
    np.testing.assert_allclose(w, [1., .5, .5, 0.])
    if n != 2 or not np.isclose(amount_share(w, np.array([4., 2., 2., 0.])), .75):
        raise AssertionError('Tie or amount aggregation error')
    audit, groups, amount, *_ = amt_audit(data, df, y, tr, te)
    if audit[0]['status_mismatch'] or amount.min() < 0:
        raise AssertionError('Unexpected label/amount mismatch')
    if hashlib.sha256(data.read_bytes()).hexdigest() != original:
        raise AssertionError('Input CSV changed')
    # Independent software fixtures. These rows are NOT brokerage observations.
    # Include each direction of disagreement, zero collateral and the boundary.
    example = pd.DataFrame(dict(GuaranteeValue=[110, 0, 100, 120, 80],
                                DebtBalance=[-100]*5, ValueAtRisk=[0,-100,0,0,-20],
                                Status=['Credit','Margin','Credit','Margin','Credit']))
    rule_row = src.label_definition_audit(example)[0].iloc[0]
    assert rule_row.credit_condition_true == rule_row.margin_condition_false == 1
    assert rule_row.margin_condition_true == 1 and rule_row.credit_condition_false == 2
    assert np.isclose(rule_row.agreement_with_status, 3/5)
    assert example.GuaranteeValue.add(example.DebtBalance).le(0).sum() == 3
    assert example.GuaranteeValue.add(example.DebtBalance).lt(0).sum() == 2
    print('Passed two-direction discrepancy checks and artificial equality case.')
    print('Passed snapshot, future-date, data-integrity, partition and tied-rank checks.')
    print('Records', len(df), 'Margin', int(y.sum()), 'CV folds', len(src.make_cv(y[tr])))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    main(**vars(parser.parse_args()))
