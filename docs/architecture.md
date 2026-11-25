# FinTailFlow architecture

The repository follows a layered layout inspired by production quantitative research projects:

```text
data/                 downloaded, derived datasets (not package code)
src/fintailflow/
  config/              typed experiment settings
  data/                FF10 ingestion and temporal windows
  models/              conditional flow models and samplers
  evaluation/          risk and probabilistic forecast metrics
  cli.py               stable command entry points
examples/              reproducible notebooks/scripts
tests/                 fast unit tests for each layer
artifacts/             local checkpoints and reports (gitignored)
```

The top-level scripts remain compatibility wrappers for the first-week workflow. The package modules are the preferred extension points for thesis experiments.
