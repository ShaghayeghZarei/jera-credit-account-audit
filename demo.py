"""Run only on newly generated, fictitious accounts. No private input or ZIP creation."""
import argparse, os, sys, tempfile, subprocess
from pathlib import Path
base = Path(__file__).resolve().parent
def run(script, *args):
    subprocess.run([sys.executable, str(base/script), *map(str,args)], cwd=base,check=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline',action='store_true',help='Also run a reduced training and reporting demonstration')
    args=parser.parse_args()
    os.environ.update(JERA_DEMONSTRATION='1', JERA_N_JOBS='2', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1')
    work=Path(tempfile.mkdtemp(prefix='JERA_synthetic_'))
    data=work/'simulated.csv'
    out=work/'outputs'
    print('Synthetic demonstration only. Temporary folder:', work,flush=True)
    run('synthetic.py',data,'--rows',1200)
    run('check_definition.py','--data',data)
    if args.pipeline:
        run('analysis_pipeline_FINAL.py','--data',data,'--output',out,'--profile','quick')
        run('accounting_checks.py','--data',data,'--results',out,'--output',out/'accounting')
        run('verify_results.py','--data',data,'--results',out,'--refit')
        run('main_figure.py','--results',out)
        run('manuscript_tables.py','--results',out)
        run('concentration.py','--data',data,'--results',out)
    print('Synthetic demonstration passed. These are not empirical study results.')
