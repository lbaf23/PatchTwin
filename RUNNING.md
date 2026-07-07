# Running Guide

This document covers environment setup, model configuration, execution, evaluation, and output structure for PatchTwin.

## Requirements

### Software

- Ubuntu 24.04 x86_64 recommended
- Python 3.12
- An accessible OpenAI-compatible API
- Git
- 500 SWE-bench Verified Docker images

### Resources

Each task starts one Docker container with the following default limits:

- CPU: 1 core
- Memory: 1 GiB

Concurrency is controlled by `--max_workers`. For example, `--max_workers 20` may start up to 20 containers at once. A machine with at least 20 CPU cores and 20 GiB of available memory is recommended, together with enough disk space for images and results. Reduce the worker count if resources are limited.

## Environment Setup

### 1. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Docker images

Each SWE-bench instance uses an image named:

```text
swebench/sweb.eval.x86_64.<instance_id.replace("__", "_1776_")>:latest
```

If the images are not already available locally, pull them before execution:

```bash
python download_all_img.py --parallel 5
```

The project installs `resources/ripgrep_15.1.0-1_amd64.deb` inside each container. Do not remove this file.

### 3. Configure the dataset

Download [SWE-bench Verified](https://github.com/swe-bench/SWE-bench):

```bash
python save_dataset.py
```

The dataset is saved to:

```text
data/dataset.jsonl
```

Use `--dataset path/to/dataset.jsonl` to select another JSONL or JSON dataset.

### 4. Configure the model API

Prepare the model endpoint and credentials:

```bash
base_url="https://your-api-endpoint/v1"
api_key="your-api-key"
model_name="openai/qwen3-coder-480b-a35b-instruct"
```

For manual commands, export the same values as environment variables:

```bash
export BASE_URL="https://your-api-endpoint/v1"
export API_KEY="your-api-key"
```

`model_name` is interpreted by LiteLLM. OpenAI-compatible endpoints generally use `openai/<model-name>`.

Agent settings are stored in:

```text
config/config_qwen3-coder-480b-a35b-instruct.json
```

This file controls the maximum step count, maximum Guard calls, temperature, maximum output tokens, and other model parameters.

## Running PatchTwin

Start with a small smoke test:

```bash
python run_agent.py \
  --run_name qwen-smoke-test \
  --config config/config_qwen3-coder-480b-a35b-instruct.json \
  --model_name openai/qwen3-coder-480b-a35b-instruct \
  --base_url "$BASE_URL" \
  --api_key "$API_KEY" \
  --max_workers 1 \
  --limit 1
```

### PatchTwin run

```bash
PATCHTWIN_RUN_NAME="qwen3-coder-480b-a35b-instruct"

python run_agent.py \
  --run_name "$PATCHTWIN_RUN_NAME" \
  --config config/config_qwen3-coder-480b-a35b-instruct.json \
  --model_name openai/qwen3-coder-480b-a35b-instruct \
  --base_url "$BASE_URL" \
  --api_key "$API_KEY" \
  --max_workers 20
```

Results are written to:

```text
results_qwen3-coder-480b-a35b-instruct/
```

### PatchTwin + Guard run

A Guard run requires completed PatchTwin results:

```bash
PATCHTWIN_RUN_NAME="qwen3-coder-480b-a35b-instruct"
GUARD_RUN_NAME="${PATCHTWIN_RUN_NAME}__guard"

python run_agent.py \
  --run_name "$GUARD_RUN_NAME" \
  --config config/config_qwen3-coder-480b-a35b-instruct.json \
  --model_name openai/qwen3-coder-480b-a35b-instruct \
  --base_url "$BASE_URL" \
  --api_key "$API_KEY" \
  --enable_guard \
  --base_results "results_${PATCHTWIN_RUN_NAME}" \
  --max_workers 20
```

`--base_results` must point to the PatchTwin output directory and must differ from the Guard output directory.

### Resume unfinished runs

If a run is interrupted, reuse the same `--run_name` and add:

```bash
--load_messages
```

`RepoAgent` restores messages, patches, and Guard state from the latest saved safe boundary.

### Common options

| Option | Description |
| --- | --- |
| `--dataset` | Dataset path; defaults to `data/dataset.jsonl` |
| `--max_workers` | Number of instances processed concurrently |
| `--limit` | Number of instances to process; `0` means all instances |
| `--offset` | Starting dataset index |
| `--run_id` | Sample ID for repeated runs of the same instance; defaults to `0` |
| `--load_messages` | Resume existing unfinished messages and runtime state |
| `--enable_guard` | Enable Guard |
| `--base_results` | PatchTwin result directory used by Guard replay |

`run_agent.py` skips an instance if its target directory already contains `result.json`. Use a new `run_name` to rerun it, or manually remove the corresponding instance directory after confirming that the existing results are no longer needed.

## Evaluation

The following examples evaluate a PatchTwin + Guard run:

```bash
RUN_NAME="qwen3-coder-480b-a35b-instruct__guard"
```

### 1. Evaluate code patches

This checks whether agent-generated code patches pass the official SWE-bench parsing and grading logic:

```bash
python evaluate_traj.py \
  --run_name "$RUN_NAME" \
  --max_workers 20
```

Main outputs:

```text
results_<run_name>/<instance_id>/0/result_eval.json
results_<run_name>/evaluate_traj_summary.json
```

### 2. Evaluate test patches

This checks whether an agent-generated test patch:

1. Fails on the original code.
2. Passes after applying the official dataset code patch.

```bash
python evaluate_traj_test.py \
  --run_name "$RUN_NAME" \
  --max_workers 20
```

Main outputs:

```text
results_<run_name>/<instance_id>/0/result_eval_test.json
results_<run_name>/evaluate_traj_test_summary.json
```

### 3. Evaluate code/test agreement

This applies the agent's final code patch and test patch together and checks whether they agree:

```bash
python evaluate_agreement.py \
  --run_name "$RUN_NAME" \
  --max_workers 20
```

Main outputs:

```text
results_<run_name>/<instance_id>/0/result_agreement.json
results_<run_name>/evaluate_agreement_summary.json
```

Evaluation scripts skip existing results by default. Add `--overwrite` to recompute them:

```bash
python evaluate_traj.py --run_name "$RUN_NAME" --max_workers 20 --overwrite
```

## Printing Results

### Decision statistics

```bash
RESULT_DIR="results_qwen3-coder-480b-a35b-instruct__guard"
TOTAL_INSTANCES="$(wc -l < data/dataset.jsonl | tr -d ' ')"

python stats_decision.py \
  --result_dir "$RESULT_DIR" \
  --dataset data/dataset.jsonl \
  --run_id 0 \
  --total_instances "$TOTAL_INSTANCES"
```

The output includes:

- Final code resolution and test reproduction rates
- Agent workflow selection distribution
- Lost-success rates
- Wrong-agreement rates
- Edit-decision metrics grouped by code and test status
- Average model calls and token usage for Agent and Guard

## Output Structure

A complete run produces the following main directory structure:

```text
results_<run_name>/
├── summary_run_0.json
├── evaluate_traj_summary.json
├── evaluate_traj_test_summary.json
├── evaluate_agreement_summary.json
└── <instance_id>/
    └── 0/
        ├── RepoAgent.jsonl
        ├── Guard.jsonl
        ├── result.json
        ├── result_eval.json
        ├── result_eval_test.json
        ├── result_agreement.json
        └── actions/
            ├── <step>-<index>-<action>.json
            ├── <step>-<index>-<action>_eval.json
            └── <step>-<index>-<action>_eval_test.json
```

Run logs are stored at:

```text
logs_results_<run_name>/<instance_id>/0/run.log
```

Evaluation logs are stored at:

```text
logs_results_<run_name>/<instance_id>/evaluate_traj.log
logs_results_<run_name>/<instance_id>/evaluate_traj_test.log
logs_results_<run_name>/<instance_id>/evaluate_agreement.log
```

When investigating a failed instance, first inspect `result.json`, `run.log`, and the `error` fields in the evaluation summaries.

## Official Evaluation Predictions

`make_preds.py` converts run results into the official `preds.json` format used by SWE-bench and SWT-Bench. SWE exports `code_patch` by default, while SWT exports `test_patch`. Entries whose exported patch is empty are skipped by default; pass `--include_empty` to keep them.

Generate SWE-bench predictions:

```bash
python make_preds.py \
  --run_name qwen3-coder-480b-a35b-instruct__guard \
  --benchmark swe
```

The output is written to:

```text
results_<run_name>/preds_run_0.json
```

SWT-Bench predictions require `--dataset` to define the instance set and ordering. First save the SWT dataset:

```bash
python save_swe_swt_dataset.py
```

Then export predictions:

```bash
python make_preds.py \
  --run_name qwen3-coder-480b-a35b-instruct__guard \
  --benchmark swt \
  --dataset data/dataset_swe_swt.jsonl
```

The output is written to:

```text
results_<run_name>/test_preds_run_0.json
```
