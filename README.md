# CERN_RTT_Prediction

## MeluXina

Submit from the project root with the raw release in `student_dataset/`.
Replace `ACCOUNT` with your project account. Use a fresh output directory after
changing preprocessing. The current schema has 15 features.

```bash
# End-to-end check on a small sample
sbatch -A ACCOUNT -q test -t 00:30:00 -n 1 -c 4 --mem=16G scripts/submit_meluxina_job.sh --smoke
# One GPU, one million training rows and 100,000 validation rows
sbatch -A ACCOUNT -t 02:00:00 -n 1 --mem=96G scripts/submit_meluxina_job.sh --benchmark
# Full run, one GPU each for seeds 42, 43, 44 and 45
sbatch -A ACCOUNT scripts/submit_meluxina_job.sh
```

The benchmark writes `data/meluxina-benchmark-JOBID/benchmark.csv`. It times one
pretraining epoch and one frozen probe epoch per model and batch size on a
shared sample. It records peak GPU memory and validation MAE. It skips test
evaluation. Larger batches reduce optimizer updates, so check validation
performance before changing the defaults. Set `RTT_AE_BATCH_SIZE` for AE
pretraining (128) or `RTT_JEPA_BATCH_SIZE` for both T-JEPA stages (256) at
submission. The AE probe keeps its configured batch size.

For the full run, follow `slurm-JOBID.out` and
`data/meluxina-JOBID/seed-*/training-JOBID.log`. Progress includes rows per
second and estimated minutes remaining in the current pass. The job keeps
frozen train and validation embeddings in host RAM, about 8 GB per AE worker
or 23 GB per T-JEPA worker at full scale. Each seed has its own cache. Test
flows are scored separately. Results are in `per_seed.csv` and `report.csv`.

To continue an interrupted full run, resubmit the same revision and settings
with `RTT_OUTPUT_DIR="$PWD/data/meluxina-JOBID"` set to the original directory.
Completed stages are reused. Both pretrainers resume at epoch boundaries.
An interrupted AE probe starts again from the selected encoder.

## Local runs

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

```mark
CERN_RTT_Prediction/
├── MLP/
│   ├── experiments/
│   │   ├── prefix_ablation.py  # compare IPv4/IPv6 prefix pairs on the sample
│   │   ├── regularization.py   # compare regularization
│   │   └── sample.py           # shared sample training, scoring, and plotting code
│   ├── batches.py              # read prepared Parquet data in training batches
│   ├── model.py  
│   ├── prepare.py              # build the full train, validation, and test data
│   ├── prepare_sample.py       # select raw flows for the sample experiments
│   └── train.py  
└── processing/
    ├── feature_builder.py     # filter eligible flows and extract source features and labels
    ├── flow_data.py           # open raw flows and read the UTC split boundaries
    ├── ip_addresses.py        # convert IP addresses to IPv4 and IPv6 specific prefixes
    ├── preprocessor.py         # fit training-only scales and category vocabularies;
    │                           # transform flows into model inputs
    └── zero_rtt_audit.py      # report zero final RTT values (suspicious)

```
