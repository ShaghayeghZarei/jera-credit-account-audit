# Distribution policy / سیاست انتشار

**Only the contents of this ZIP are candidates for a public repository, subject to owner review.**
No actual brokerage dataset, source identifier, per-account predictions, row-level diagnostics, score arrays, execution history, or private credentials are provided.
The brokerage has not granted permission to release its data. Verbal clarification of accounting concepts is not permission to publish customer-level data.

This package retains analysis methods, model settings and a synthetic self-test; it does not independently reproduce the numerical results of the article. Its example uses an artificial label created by the same rule and therefore is not independent validation.

Never run the full empirical pipeline in a public GitHub workspace or add any authentic data, result folders or archives to version control.
Before uploading, inspect the repository contents, including Git history and previous releases. Simply deleting a dataset from a later commit does not erase the earlier committed copy.

Only the project owner can authorize publication of this package after checking all files and their content.

## Publication checklist
- [ ] No authentic raw data or extracts (even with CustomerID removed)
- [ ] No account-level scores, rows, forecasts, intermediate tables, or samples
- [ ] No environment secrets, internal network paths, or credentials
- [ ] No old ZIPs, published releases, or commits containing confidential files
- [ ] Code can be demonstrated with `python demo.py`
- [ ] Explicit statement: paper's numbers require the private original input

## Research statement (FA)
داده‌های سطح حساب به دلیل محرمانگی و نبود مجوز انتشار از سوی کارگزاری به‌صورت عمومی عرضه نمی‌شوند. کدهای محاسباتی، تنظیمات مدل‌ها، راهنمای اجرا و داده‌های ساختگی صرفاً برای بررسی فرایند محاسبات فراهم شده‌اند. بازتولید مستقل نتایج عددی مقاله بدون داده‌های اصلی امکان‌پذیر نیست.
