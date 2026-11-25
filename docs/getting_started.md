# Getting started

```powershell
uv sync
uv run fintailflow-prepare
uv run python train_cfm.py --epochs 20
uv run python evaluate.py --checkpoint artifacts/cfm.pt --scenarios 500
```

For development, install test tooling with `uv pip install pytest` and run `uv run pytest`.
