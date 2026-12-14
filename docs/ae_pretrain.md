# Masked autoencoder pretraining

Run from the repository root with Python 3.12 and uv. Install the local Ruff hooks once per clone.

~~~sh
uv sync --locked
uv run --locked pre-commit install
uv run --locked python -m unittest discover -s tests -p 'test_autoencoder*.py'
~~~

Use the output of the shared MLP preparation pipeline. The required files are
`preprocessor.json`, `train_features.parquet` and `validation_features.parquet`.
The preprocessor supplies the training vocabulary sizes and the feature order.
The data reader loads only the feature files and checks their stored split names. Regenerate legacy feature files without split metadata. The upstream MLP cohort already
selects flows with usable labels, which affects the population studied.

~~~sh
uv run --locked python -m autoencoder.pretrain --config configs/ae_pretrain.yaml --data-dir data/full_mlp_16_24 --output-dir data/ae-pretrain-42 --seed 42
~~~

Each flow has 7 categorical tokens followed by 8 numerical tokens. At the default
mask ratio each row hides four columns. The encoder sees the remaining columns.
The decoder reconstructs masked numerical values with squared error and categorical
IDs with cross-entropy. Each hidden cell contributes once to the mean. Missing
and unseen IDs are included as categories. Numeric values are already scaled.

The training loop writes `history.json` and keeps `best.pt` by minimum validation
reconstruction loss, with fixed validation masks across epochs. The checkpoint
includes the model dimensions, seed and a SHA-256 fingerprint of the fitted state.
Use a fresh output directory per run. Select `--device cuda` on a compatible GPU
worker. To continue an interrupted run from `last.pt`, repeat the command with
`--resume` and the same settings and prepared files. Only completed epochs
are restored. Keep generated outputs under the ignored `data/` folder.
