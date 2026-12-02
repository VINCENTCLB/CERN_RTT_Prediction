# CERN_RTT_Prediction

Run commands from the repository root:

```powershell
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/new_full_mlp
python -m MLP.train --data-dir data/new_full_mlp --output-dir data/new_MLP-decay --loss mae --weight-decay 0.0001
python -m MLP.sample_run --dataset-dir student_dataset --output data/new_MLP-sample/results.json
python -m tiny_jepa.prepare --help
python -m tiny_jepa.run --help
```

See `docs/mlp_sample.md`, `docs/full_mlp.md`, and `docs/kora_preprocessing_jepa.md` for setup and data rules.
