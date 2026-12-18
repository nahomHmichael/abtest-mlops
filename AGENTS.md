# Working on abtest-mlops

Keep assignments unique per randomized unit. Prespecify endpoints and sample size. Check missing data, allocation and Holm adjustments. Preserve team methods.

## Local checks

After the README setup, run from the repository root.

```sh
python -m unittest discover -s tests -p test_experiment.py
```

The [verification workflow](.github/workflows/experiment.yml) retains `report.json` for seven days after a successful run. Report skipped integration checks separately.
