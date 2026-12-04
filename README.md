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
│   ├── preprocessor.py         # fit training-only scales and category vocabularies;
│   │                           # transform flows into model inputs
│   └── train.py  
└── processing/
    ├── feature_builder.py     # filter eligible flows and extract source features and labels
    ├── flow_data.py           # open raw flows and read the UTC split boundaries
    ├── ip_addresses.py        # convert IP addresses to IPv4 and IPv6 specific prefixes
    └── zero_rtt_audit.py      # report zero final RTT values (suspicious)

```
