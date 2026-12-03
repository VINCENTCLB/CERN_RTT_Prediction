# CERN_RTT_Prediction

Run commands from the repository root:

```powershell
python -m MLP.prepare --dataset-dir student_dataset --output-dir data/full_mlp_16_24
python -m MLP.train --data-dir data/full_mlp_16_24 --output-dir data/MLP-16-24-mae-early-stop --loss mae --epochs 12 --seed 42
python -m MLP.prepare_sample --dataset-dir student_dataset --output-dir data/MLP-sample
python -m MLP.experiments.prefix_ablation --sample-dir data/MLP-sample --preprocessor-dir data/full_mlp_16_24 --output-dir data/MLP-sample/new_prefix_ablation
python -m MLP.experiments.regularization --sample-dir data/MLP-sample --preprocessor-dir data/full_mlp_16_24 --output-dir data/MLP-sample/new_regularization
python -m tiny_jepa.prepare --help
python -m tiny_jepa.run --help
```

See `docs/full_mlp.md` and `docs/kora_preprocessing_jepa.md` for setup and data rules.
