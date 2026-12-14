#!/bin/bash -l
#SBATCH --job-name=rtt-train
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=480G
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.out

# Submit from the repository root with sbatch -A ACCOUNT scripts/submit_meluxina_job.sh.
# First run: sbatch -A ACCOUNT -q test -t 00:30:00 -n 1 -c 4 --mem=16G scripts/submit_meluxina_job.sh --smoke
# RTT_DATASET_DIR points to student_dataset. Alternatively, supply RTT_PREPARED_DIR.
# Set RTT_OUTPUT_DIR to a persistent, shared path to continue after a time limit.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root using sbatch}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

out=${RTT_OUTPUT_DIR:-"$PWD/data/meluxina-$SLURM_JOB_ID"}
prepared=${RTT_PREPARED_DIR:-"$out/prepared"}
raw=${RTT_DATASET_DIR:-"$PWD/student_dataset"}
python=(uv run --no-sync python)
worker_command=(bash "$PWD/scripts/submit_meluxina_job.sh")
ae_batch=${RTT_AE_BATCH_SIZE:-128}
jepa_batch=${RTT_JEPA_BATCH_SIZE:-256}
smoke=0
if [[ ${1:-} == --smoke ]]; then
    shift
    smoke=1
    out="${RTT_OUTPUT_DIR:-$PWD/data/meluxina}-smoke-$SLURM_JOB_ID"
    prepared="$out/prepared"
    worker_command+=(--smoke)
fi

train_seed() {
    local seed=$1 job="$out/seed-$1" stage
    local -a mlp=(--config configs/mlp.yaml --data-dir "$prepared"
                  --output-dir "$job/mlp" --seed "$seed" --device cuda)
    local -a train_args
    if [[ ! -f $job/mlp/results.json ]]; then
        train_args=(-m MLP.train "${mlp[@]}")
        if [[ -f $job/mlp/last.pt || -f $job/mlp/best.pt ]]; then train_args+=(--resume); fi
        "${python[@]}" "${train_args[@]}"
    fi
    if [[ ! -f $job/mlp/test_results.json ]]; then
        "${python[@]}" -m MLP.train "${mlp[@]}" --evaluate-test
    fi

    # Publish complete stages separately. Resume pretraining from its last epoch.
    mkdir -p "$job/ae"
    if [[ ! -d $job/ae/pretrain ]]; then
        stage="$job/ae/pretrain.partial"
        train_args=(-m autoencoder.pretrain --data-dir "$prepared" --output-dir "$stage"
                    --config configs/ae_pretrain.yaml --seed "$seed" --device cuda --batch-size "$ae_batch")
        if [[ -f $stage/last.pt ]]; then
            train_args+=(--resume)
        elif [[ -e $stage ]]; then
            mv "$stage" "$stage.$SLURM_JOB_ID"
        fi
        "${python[@]}" "${train_args[@]}"
        mv "$stage" "$job/ae/pretrain"
    fi
    if [[ ! -d $job/ae/probe ]]; then
        stage=$(mktemp -d "$job/ae/probe.partial.XXXXXX")
        "${python[@]}" -m autoencoder.probe train --cache-embeddings --data-dir "$prepared" --output-dir "$stage" \
            --config configs/ae_probe.yaml --pretrained "$job/ae/pretrain/best.pt" --seed "$seed" --device cuda
        mv "$stage" "$job/ae/probe"
    fi
    if [[ ! -f $job/ae/test.json ]]; then
        stage=$(mktemp -d "$job/ae/score.partial.XXXXXX")
        "${python[@]}" -m autoencoder.probe evaluate --data-dir "$prepared" \
            --checkpoint "$job/ae/probe/best.pt" --split test --device cuda --output "$stage/test.json"
        mv "$stage/test.json" "$job/ae/test.json"
        rmdir "$stage"
    fi

    if [[ ! -f $job/jepa/results.json ]]; then
        train_args=(-m T_JEPA.run_JEPA --prepared-dir "$prepared" --output-dir "$job/jepa"
                    --seed "$seed" --device cuda --pretrain-epochs 3 --finetune-epochs 8 --patience 3
                    --cache-embeddings --batch-size "$jepa_batch")
        if [[ -d $job/jepa ]]; then train_args+=(--resume); fi
        "${python[@]}" "${train_args[@]}"
    fi
}

if [[ ${1:-} == --worker ]]; then
    shift
    seeds=("$@")
    for ((i=SLURM_PROCID; i<${#seeds[@]}; i+=SLURM_NTASKS)); do
        seed=${seeds[i]}
        mkdir -p "$out/seed-$seed"
        echo "GPU task $SLURM_PROCID running seed $seed on $(hostname) at $(date)"
        echo "Training log $out/seed-$seed/training-$SLURM_JOB_ID.log"
        train_seed "$seed" >> "$out/seed-$seed/training-$SLURM_JOB_ID.log" 2>&1
    done
    exit 0
fi

benchmark=0
if [[ ${1:-} == --benchmark && $smoke == 0 ]]; then
    shift
    benchmark=1
    out="${RTT_OUTPUT_DIR:-$PWD/data/meluxina}-benchmark-$SLURM_JOB_ID"
    [[ $SLURM_NTASKS == 1 ]] || { echo "Submit --benchmark with --ntasks=1"; exit 2; }
fi

if (( $# )); then
    echo "Usage: sbatch [Slurm options] scripts/submit_meluxina_job.sh [--smoke|--benchmark]" >&2
    exit 2
fi
mkdir -p "$out"
exec 9>"$out/.job.lock"
flock -n 9 || { echo "Cannot lock $out for this job" >&2; exit 1; }
echo "Job $SLURM_JOB_ID on $(hostname) at $(date). Results in $out"
uv sync --locked --no-dev
if (( smoke )); then
    seeds=(42)
else
    seed_list=$("${python[@]}" -c 'import yaml; print(*yaml.safe_load(open("configs/ae_comparison.yaml"))["final"])')
    read -r -a seeds <<< "$seed_list"
fi
srun_args=(--nodes=1 --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus-per-task=1)
srun "${srun_args[@]}" "${python[@]}" -c '
import os, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible CUDA GPU per Slurm task")
torch.ones(1, device="cuda").sum().item()
print("Task", os.environ["SLURM_PROCID"], torch.cuda.get_device_name(0),
      "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), "PyTorch", torch.__version__)
'

if (( benchmark )); then
    srun "${srun_args[@]}" "${python[@]}" -m scripts.benchmark_training "$raw" "$out"
    exit 0
fi

if [[ ! -f $prepared/preparation.json ]]; then
    if [[ ( $smoke == 0 && -n ${RTT_PREPARED_DIR:-} ) || -e $prepared || -f $out/run.json ]]; then
        echo "Missing completed preparation at $prepared" >&2
        exit 1
    fi
    if (( smoke )); then
        # Use actual eligible rows and the release cutoffs, then run normal full preparation on the subset.
        "${python[@]}" - "$raw" "$out/input/student_dataset" <<'PY'
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from processing.flow_data import FlowData

source, sample = map(Path, sys.argv[1:])
source = source.expanduser().resolve()
if source.name != "student_dataset":
    raise SystemExit("RTT_DATASET_DIR must point to the raw student_dataset directory")
data = FlowData(source.parent)
cutoffs = {key: data.splits[key] for key in ("train_end_inclusive", "validation_end_inclusive")}
tables = []
try:
    for split, limit, cutoff in [
        ("train", 4096, cutoffs["train_end_inclusive"]),
        ("validation", 256, cutoffs["validation_end_inclusive"]),
        ("test", 256, None),
    ]:
        sql = f"""
            SELECT * FROM flows WHERE ({data.split_label()}) = ?
              AND end_rtt <> 0 AND isfinite(end_rtt) AND isfinite(delta_rtt)
              AND try_cast(flow_end AS TIMESTAMPTZ) >= try_cast(flow_start AS TIMESTAMPTZ)
        """
        params = [split]
        if cutoff is not None:
            sql += " AND try_cast(flow_end AS TIMESTAMPTZ) <= ?::TIMESTAMPTZ"
            params.append(cutoff)
        table = data.con.sql(sql + " LIMIT ?", params=[*params, limit]).to_arrow_table()
        if not table.num_rows:
            raise SystemExit(f"No eligible {split} flows in {source}")
        tables.append(table)
        print(f"Smoke sample: {table.num_rows} {split} flows")
finally:
    data.con.close()
sample.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.concat_tables(tables), sample / "flows.parquet")
(sample / "splits.json").write_text(json.dumps(cutoffs))
PY
        raw="$out/input/student_dataset"
    fi
    stage=$(mktemp -d "$out/prepared.partial.XXXXXX")
    "${python[@]}" -m MLP.prepare --dataset-dir "$raw" --output-dir "$stage"
    mv "$stage" "$prepared"
fi

# Keep resubmissions on the same code, settings and prepared splits.
"${python[@]}" - "$out" "$prepared" "$ae_batch" "$jepa_batch" "${seeds[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq
from processing.prepared_files import check_labeled_pair
from processing.preprocessor import FullPreprocessor

out, data = map(Path, sys.argv[1:3])
FullPreprocessor.load(data / "preprocessor.json")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

paths = [Path("scripts/submit_meluxina_job.sh"), Path("uv.lock"), Path("configs/mlp.yaml"),
         Path("configs/ae_pretrain.yaml"), Path("configs/ae_probe.yaml")]
run = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
       "settings": {str(path): digest(path) for path in paths},
       "preprocessor_hash": digest(data / "preprocessor.json"),
       "ae_batch": int(sys.argv[3]), "jepa_batch": int(sys.argv[4]),
       "seeds": list(map(int, sys.argv[5:])), "splits": {}}
counts = json.loads((data / "preparation.json").read_text())["counts"]
for split in ("train", "validation", "test"):
    features = pq.read_metadata(data / f"{split}_features.parquet")
    targets = pq.read_metadata(data / f"{split}_targets.parquet")
    pair = check_labeled_pair(split, features, targets)
    if features.num_rows != counts[split] or features.num_rows < 1:
        raise ValueError(f"Invalid row count for {split}")
    run["splits"][split] = {"pair_id": pair, "rows": features.num_rows}
manifest = out / "run.json"
if manifest.exists() and json.loads(manifest.read_text()) != run:
    raise SystemExit("The code, settings or prepared data changed. Choose a new RTT_OUTPUT_DIR.")
tmp = manifest.with_suffix(".tmp")
tmp.write_text(json.dumps(run, indent=2))
tmp.replace(manifest)
PY

srun "${srun_args[@]}" --kill-on-bad-exit=0 "${worker_command[@]}" --worker "${seeds[@]}"

"${python[@]}" - "$out" <<'PY'
import json
import math
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text())

run = read(root / "run.json")
rows = []
for seed in run["seeds"]:
    job = root / f"seed-{seed}"
    jepa = read(job / "jepa/results.json")
    for split, mlp_file, ae_file in [
        ("validation", "results.json", "probe/metrics.json"),
        ("test", "test_results.json", "test.json"),
    ]:
        mlp = read(job / "mlp" / mlp_file)
        ae = read(job / "ae" / ae_file)
        pair = run["splits"][split]["pair_id"]
        count = run["splits"][split]["rows"]
        mlp_count = mlp["rows"][split] if split == "validation" else mlp["rows"]
        if not (pair == mlp[f"{split}_pair_id"] == jepa[f"{split}_pair_id"] == ae["pair_id"]
                and count == mlp_count == jepa["rows"][split] == ae["rows"]
                and run["preprocessor_hash"] == mlp["preprocessor_hash"] == jepa["preprocessor_hash"] == ae["preprocessor_hash"]
                and seed == mlp["seed"] == jepa["config"]["seed"] == ae["seed"] and ae["split"] == split):
            raise ValueError(f"Evaluation inputs differ for seed {seed}, {split}")
        scores = {**mlp[split], "autoencoder": ae, "T-JEPA": jepa[split]["jepa"]}
        for model, metrics in scores.items():
            mae, rmse = metrics["mae"], metrics["rmse"]
            if not all(math.isfinite(x) and x >= 0 for x in (mae, rmse)):
                raise ValueError(f"Invalid metrics for {model}, seed {seed}, {split}")
            rows.append([seed, split, model, count, pair, mae, rmse])

df = pd.DataFrame(rows, columns=["seed", "split", "model", "flows", "pair_id", "mae", "rmse"])
summary = df.groupby(["split", "model"], as_index=False).agg(
    seeds=("seed", "nunique"), flows=("flows", "first"),
    mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
    rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
)
for name, table in [("per_seed", df), ("report", summary)]:
    tmp = root / f"{name}.csv.tmp"
    table.to_csv(tmp, index=False)
    tmp.replace(root / f"{name}.csv")
print(summary.round(4).to_string(index=False))
PY
echo "Finished at $(date). Report: $out/report.csv"
if (( smoke )); then echo "SMOKE CHECK PASSED"; fi
