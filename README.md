# Recorded account status and shortfall coverage

## دامنه بسته
این بسته برای بررسی روش محاسبه و آزمون نرم‌افزار با داده‌های ساختگی تهیه شده است.
به‌دلیل محرمانگی و نبود مجوز کارگزاری، داده‌های واقعی و خروجی‌های سطح حساب ارائه نمی‌شوند.
اجرای نمونه، نتایج عددی مقاله را بازتولید نمی‌کند. داده‌های نمونه با مولد تصادفی و قواعد از پیش تعیین‌شده ساخته می‌شوند.
هیچ فایل مشتری را به پوشهٔ کد، تاریخچهٔ مخزن یا خروجی قابل انتشار اضافه نکنید.

## Local setup
Use a clean Python 3.12 environment. Install the pinned packages from the project directory.

    python -m venv .venv

Activate the environment with `.venv\Scripts\activate` in Windows Command Prompt or `source .venv/bin/activate` on macOS/Linux. Then run:

    python -m pip install -r requirements.txt
    python demo.py

This creates 1,200 fictitious records, checks the snapshot date, verifies partition separation, tests boundary ties, and checks agreement of status with the rule. No input file is required. This is a software check. The generator assigns status using the inequality itself, so agreement in this example is true by construction and is not validation evidence.

For an optional training demonstration, run:

    python demo.py --pipeline

This uses a reduced search and resampling budget. Temporary outputs go to a new local directory printed at startup. The generated scores, plots, and tables refer only to the artificial sample. Keep the environment and local outputs outside version control. The wrapper does not upload data or build archives.

## Method and source map
- analysis_pipeline_FINAL.py is the study's analysis source. See label_definition_audit, the feature sets, PROFILES['full'], and the model constructors. In the study, the stratified test fraction was 0.30 with seed 2026. Scenario A includes collateral and debt. B removes both. C retains customer characteristics and branch only. Status is the target. No future outcome is predicted.
- model_settings.csv lists the baseline and selected settings for the six tuned model families in each of A and B. These are configuration records, not model weights or observations. See the analysis source for the fixed logistic model and scenario C baselines. The demo tunes its own models.
- accounting_checks.py checks the recorded status against a sign comparison, reports equality separately, and computes five rankings at five capacities. The empirical comparison does not verify a written internal rule. The oral explanation informs interpretation only.
- verify_results.py checks completed outputs against stored local scores and supports selected refits. main_figure.py and manuscript_tables.py generate reporting outputs. The latter uses actual capacity labels for the current sample.
- concentration.py rechecks the existing shortfall diagnostics from local scores. Capacity is rounded to the nearest account with equal allocation across tied scores at the cutoff. The ten largest shortfalls are selected from the entire test set. For the sensitivity check, keep selection weights unchanged and set the excluded amounts to zero in both numerator and denominator. No reranking occurs. The original bootstrap intervals refer to the unmodified shortfalls.
- synthetic.py and demo.py are for artificial data only. The original private archiver, inputs, individual scores, row indices, internal reports and original data checksum are excluded.

## Reproduction boundary
An authorized custodian with the original input could use the full profile in an isolated environment, then the accounting, verification, reporting, and concentration scripts in the order shown in demo.py. The main script accepts --data, --output and --profile full. Only use the artificial demo in a shared working tree. The actual input order, software versions and split seed matter. Some intermediate outputs contain row-level information. Never publish working directories or runtime outputs. No independent reproduction of the empirical estimates is claimed.

## Scope of the code adaptation
The calculation of the study estimates is unchanged. The source notes distinguish oral interpretation from written authorization. The reporting script reads the test rule scores and the capacity labels from the current run. The synthetic demonstration has a separate data generator and does not package its working files. Its small fixed test fixture contains deliberate disagreements in both directions and a case of equality. These are software checks only and imply nothing about the actual treatment of equality. A new run records its own file hashes. Do not mix scripts or verification files from different runs.
The optional cost plot uses the same policy names as the exported threshold table. It illustrates assumed relative cost ratios, not realized financial losses.
