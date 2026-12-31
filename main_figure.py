"""Draw the manuscript PR comparison from the completed run's probabilities."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

def main(results):
    manifest = json.loads((results/'run_manifest.json').read_text())
    if manifest['analysis_version'] != 'JERA_R3_SNAPSHOT_14020915_V1':
        raise ValueError('Expected the completed R3 run')
    choices = [('logistic_baseline','Logistic regression','#2864AD','-'),
               ('rf_ga','Random forest (tuned)','#087E6A','--'),
               ('hgb_ga','HGB (tuned)','#C35B13','-.')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.35),sharey=True)
    for ax, spec, title in zip(axes,('A_with_collateral_debt','B_without_collateral_debt'),
                               ('A. Including collateral and debt','B. Excluding collateral and debt')):
        z = np.load(results/f'predictions_{spec}.npz', allow_pickle=False)
        y = z['y_test']
        for key,label,color,style in choices:
            probabilities = z[key+'__runs']
            if probabilities.shape[0] != 1:
                raise ValueError('Figure expects one run for the three chosen models')
            p = probabilities[0]
            precision,recall,_ = precision_recall_curve(y,p)
            ax.step(recall,precision,where='post',color=color,linestyle=style,
                    linewidth=1.6,label=f'{label}   AP {average_precision_score(y,p):.3f}')
        ax.axhline(y.mean(),color='#666666',linestyle=':',linewidth=.9,
                   label=f'Margin prevalence {y.mean():.3f}')
        ax.set(xlim=(0,1.005),ylim=(0,1.02),xlabel='Recall for Margin',title=title)
        ax.grid(color='#DCE2E8',linewidth=.5)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='lower left',fontsize=8,framealpha=.95)
    axes[0].set_ylabel('Precision for Margin')
    fig.tight_layout()
    path = results/'figures'
    path.mkdir(exist_ok=True)
    for extension in ['png','pdf']:
        fig.savefig(path/f'figure2_manuscript.{extension}',dpi=400,bbox_inches='tight')
    plt.close(fig)
    print('Updated manuscript Figure 2 from the completed R3 scores')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    main(**vars(parser.parse_args()))
