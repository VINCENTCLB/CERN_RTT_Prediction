# Firefly preprocessing and small JEPA-style pilot

This is an exploratory, bounded implementation of the proposed pipeline. It reads Firefly flows in batches, fits preprocessing on training inputs, saves the processed inputs and preprocessing state, and runs a small masked-prediction model followed by a regression probe. It is a prototype for the group to review, not a reproduction of T-JEPA or a final benchmark.

## Setup

Use Python 3.12 and run the commands from the repository root. The versions in `requirements-kora.txt` were used for the pilot. The input directory must contain the released `flows.parquet` and `splits.json` files; do not upload the dataset to the repository.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-kora.txt
```

Choose a new output directory outside the source dataset. Paths in these examples are placeholders:

```bash
python prepare_data.py \
  --dataset-dir /path/to/student_dataset \
  --output-dir /path/to/new_processed_pilot \
  --fit-rows 1024 --train-rows 1024 --validation-rows 256 \
  --batch-size 128 --hash-threshold 20 --seed 42

python run_tiny.py \
  --data-dir /path/to/new_processed_pilot \
  --output-dir /path/to/new_model_results \
  --epochs 3 --head-epochs 8 --batch-size 128 --seed 42
```

Add `--save-model` to the second command to save a local checkpoint. Use a new results directory for each run. `prepare_data.py` refuses to overwrite its existing outputs. Run the tests with `python -m unittest discover -s tests -v`.

## Data and preprocessing

The prediction target is `delta_rtt = end_rtt - start_rtt`; predicted end RTT could then be obtained by adding the start RTT. The prediction is made after the start RTT observation arrives. Physical RTT units have not been verified.

Input columns are `flow_start`, `start_rtt`, `meta.application`, `meta.experiment_name`, `meta.activity_id`, and `meta.ip_version`. Confirm with the data provider that each metadata field is actually available at prediction time before deployment.

* Start RTT uses a signed `log1p` transform; hour of day and day of week use sine/cosine encoding in UTC. Each is centered by the training median and scaled by the training interquartile range, with a fallback scale of one. Missing start RTT is filled using the training median and has a separate indicator.
* Each categorical field uses its 32 most frequent values in the fitting sample. Index 0 denotes missing, index 1 denotes unknown or out-of-vocabulary values, and known categories start at 2.
* Raw IP addresses, ports and site/ASN features are not included in this first model. Grouped masking for dependent fields is not yet implemented. These are design choices to revisit together.

The sample used to fit statistics and category vocabularies comes only from the training start-time partition. The saved state is then reused for training and validation. The bounded fitting sample is kept in memory; data preparation otherwise reads and writes batches with DuckDB and Arrow rather than loading the full release into memory.

The default filter keeps approximately 20/1000 of rows by a hash of flow ID, start time and seed, followed by a row limit in scan order. The supervised eligibility checks are applied **after** this bounded candidate sample is selected. Consequently, the final number of labeled rows can be lower than the requested cap. Because of the scan-order limit, the pilot sample is not guaranteed to represent the population or remain identical if scan order changes. Pin the DuckDB version when comparing runs. `--fit-rows`, `--train-rows`, and `--validation-rows` control the caps. The model script currently accepts at most 200,000 rows per file and is not a full-scale training system.

## Split and leakage rules

`splits.json` determines the chronological training and validation partitions by flow start time. The prototype does not read the test partition. For the supervised files, it excludes exact-zero end RTT, requires finite end RTT and delta RTT, and requires the flow to have ended by the relevant partition cutoff. End time is only a proxy for when the label became available; it does not establish the actual telemetry arrival time. The release also has no intermediate RTT observations.

Those end-event checks select eligible offline labels; they do not become model inputs. In particular, `end_rtt`, `delta_rtt`, `flow_end`, duration and endpoint-comparison flags are excluded from the feature arrays. The SSL training file uses start-time fields only, without inspecting end-event columns or labels. Therefore, a flow with an exact-zero end RTT may still provide an unlabeled start record for SSL, even though its final RTT is excluded as a supervised label. Any aggregate involving earlier flows would also need an as-of-time availability check; none is implemented here.

The supervised eligibility audit reports exact-zero end-RTT exclusions by start-record source site and application, and separately by start-record destination site and application. Do not add the source-side and destination-side totals: they describe the same candidate flows. These are counts within the bounded candidate sample, not counts for the full release. The site labels describe the orientation in the start event; they do not identify client and server roles. The released paired-flow dataset does not contain the final byte counters, so this pipeline cannot independently check whether zero end RTT coincides with zero final byte counts.

Each candidate receives one eligibility outcome, using this priority: zero end RTT; invalid end RTT; invalid delta RTT; invalid end time (unparseable or before flow start); end after the partition cutoff; or kept. A zero-RTT row that also has another issue is therefore counted under zero RTT. Check the separate audit files for site/application breakdowns and null indicators.

The generated directory contains:

* `preprocessor.json`: training-fitted medians, scales and category vocabularies. It can contain category names from the data.
* `preparation.json`: preparation choices and candidate eligibility counts.
* `train_eligibility_by_site_application.csv` and `validation_eligibility_by_site_application.csv`: candidate eligibility counts by labeled site side, site, application and outcome; null indicators distinguish missing values.
* `train_ssl_features.parquet`: inputs for self-supervised pretraining.
* `train_features.parquet`, `validation_features.parquet` and their corresponding `*_targets.parquet`: separate model inputs and supervised labels. Generated `row_id` values align each feature/target pair; they are not original flow IDs.

Keep the generated data, preprocessing state, checkpoints and site/application audit results local unless their disclosure has been cleared for the project. Aggregation alone does not establish that the site-level report is suitable for public upload.

## Model and pilot results

`processing/tiny_jepa.py` tokenizes individual numerical and categorical fields. A context encoder sees unmasked tokens; a predictor estimates the masked target embeddings, produced by a target encoder updated by exponential moving average. A frozen context encoder and a small trained regression head then predict delta RTT. The model does not reproduce T-JEPA's full architecture and includes no explicit anti-collapse regularizer. The logged embedding standard deviation is only one rough diagnostic and cannot rule out partial collapse.

`results.json` records SSL training diagnostics and validation MAE and RMSE for zero predicted change, the training-median delta and the frozen-model probe. A run on this small capped scan-order sample with limited training is an integration check, not evidence of generalization or model superiority. Evaluate meaningful comparisons across representative samples and multiple seeds. Physical RTT units remain unverified, and the test partition is reserved for later evaluation.

## Choices for group discussion

1. Confirm prediction-time availability of start RTT and each metadata field, and agree on end-time cutoff versus actual label arrival.
2. Compare IP prefix, site/ASN and port representations, including unseen endpoints, without inferring client/server roles from endpoint orientation.
3. Review missing-value handling, transformations, categorical vocabulary size, and whether dependent tokens should be masked together.
4. Produce a reproducible, representative sampling plan and extend the exact-zero final RTT audit by site and application to the full eligible release when appropriate.
5. Compare against start-RTT persistence, training-median delta and stronger raw-feature supervised baselines on the same chronological splits, across seeds and relevant site/application groups. Reserve the test partition for final evaluation.
