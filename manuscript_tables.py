"""Export manuscript tables from the completed, verified revision run."""
import argparse
import json
from pathlib import Path
import pandas as pd

B = 'B_without_collateral_debt'
NAMES = {'logistic_baseline':'لجستیک مبنا', 'tree_gini_baseline':'جینی پایه',
         'tree_gini_ga':'جینی تنظیم‌شده','tree_entropy_baseline':'آنتروپی پایه',
         'tree_entropy_ga':'آنتروپی تنظیم‌شده','rf_baseline':'جنگل تصادفی پایه',
         'rf_ga':'جنگل تصادفی تنظیم‌شده','hgb_baseline':'HGB پایه',
         'hgb_ga':'HGB تنظیم‌شده','ann_logistic_baseline':'سیگموید پایه',
         'ann_logistic_ga':'سیگموید تنظیم‌شده','ann_relu_baseline':'رلو پایه',
         'ann_relu_ga':'رلو تنظیم‌شده'}

def main(results):
    verified = json.loads((results/'verification.json').read_text())
    if not verified['all_passed']:
        raise ValueError('Verification is required')
    table_dir = results/'tables'
    perf = pd.read_csv(table_dir/'model_performance.csv').query('spec==@B').set_index('model_key')
    cv = pd.read_csv(table_dir/'cv_stage_vs_test.csv').query('spec==@B').set_index('model_key')
    selected = pd.read_csv(table_dir/'ga_selected_models.csv').query('spec==@B')
    f = lambda n: f'{float(n):.4f}'
    matrices = {}
    matrices['table2_selected_parameters'] = [['مدل','پیکربندی منتخب']]+[
        [NAMES[r.family+'_ga'],r.best_parameters] for r in selected.itertuples()]
    ablation = pd.read_csv(table_dir/'feature_set_ablation.csv')
    pivot = ablation.pivot(index='feature_set',columns='family',values='cv_average_precision_mean')
    order = [('A: with collateral and debt','A'),('A minus GuaranteeValue','A بدون وثیقه'),
             ('A minus DebtBalance','A بدون بدهی'),('B: without collateral and debt','B'),
             ('C: customer profile only','C'),('Recency only','فقط فاصله تراکنش'),
             ('Coverage ratio only (GuaranteeValue / |DebtBalance|)','فقط نسبت پوشش')]
    matrices['table3_ablation'] = [['ویژگی‌ها','لجستیک','آنتروپی','جنگل تصادفی','HGB']]+[
        [label]+[f(pivot.loc[key,m]) for m in ['logistic','tree_entropy','rf','hgb']] for key,label in order]
    matrices['table4_performance'] = [['مدل','AP اعتبارسنجی','AP آزمون','PR-AUC','F1','بازخوانی','دقت مثبت']]
    for key in NAMES:
        r = perf.loc[key]
        values = []
        for col in ['average_precision_margin','pr_auc_margin','f1_margin','recall_margin','precision_margin']:
            value = f(r[col])
            if r.n_final_runs > 1 and col in ('average_precision_margin','f1_margin'):
                value += ' ± '+f(r[col+'_sd'])
            values.append(value)
        matrices['table4_performance'].append([NAMES[key],f(cv.loc[key,'cv_average_precision_mean_over_folds'])]+values)
    rule = pd.read_csv(table_dir/'coverage_rule_benchmark.csv')
    direct = rule.loc[rule.partition == 'test set']
    if len(direct) != 1:
        raise ValueError('Expected one test-set rule audit')
    matrices['table4_performance'].append(['قاعده وثیقه و بدهی','—','—','—']+
        [f(direct.iloc[0][m]) for m in ['f1_margin','recall_margin','precision_margin']])
    counts = pd.read_csv(table_dir/'confusion_matrix_counts.csv').query('spec==@B').set_index('model_key')
    keys = ['logistic_baseline','tree_gini_ga','tree_entropy_ga','rf_ga','hgb_ga']
    matrices['table5_errors'] = [['مدل','TP','FP','FN','TN']]+[
        [NAMES[key]]+[str(int(counts.loc[key,n+'_mean'])) for n in ('tp','fp','fn','tn')] for key in keys]
    capacity = pd.read_csv(results/'accounting/capacity.csv')
    def count_label(pct):
        n = int(capacity.loc[capacity.percent == pct,'k'].iloc[0])
        fa = str(n).translate(str.maketrans('0123456789','۰۱۲۳۴۵۶۷۸۹'))
        return f'تعداد در {fa} حساب'
    matrices['table6_amount'] = [['روش رتبه‌بندی',count_label(1),'درصد مبلغ',count_label(5),'درصد مبلغ']]
    for key in ['logistic_baseline','rf_ga','hgb_ga','days_descending','deficit_visible_benchmark']:
        row = [NAMES.get(key,'فاصله آخرین تراکنش، نزولی' if key=='days_descending' else 'مبلغ کسری، نزولی، با دسترسی به وثیقه و بدهی')]
        for pct in [1,5]:
            r = capacity[(capacity.model==key)&(capacity.percent==pct)].iloc[0]
            n = r.covered_margin
            row += [str(int(n)) if abs(n-round(n)) < 1e-10 else f'{n:.2f}', ('100' if r.amount_share==1 else f'{100*r.amount_share:.2f}')]
        matrices['table6_amount'].append(row)
    output = results/'manuscript_tables.json'
    output.write_text(json.dumps(matrices,ensure_ascii=False,indent=2))
    lines = []
    for name,rows in matrices.items():
        lines += [name,'','| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(rows[0]))+' |']
        for row in rows[1:]:
            lines += ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |']
        lines += ['']
    (results/'manuscript_tables.md').write_text('\n'.join(lines))
    print('Five manuscript tables exported from verified results.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    main(**vars(parser.parse_args()))
