# AutoVLA CoT Annotation Pipeline

This directory adds a side-path CoT production pipeline without replacing the
original preprocessing scripts.

## Modes

- `gt_guided`: the annotator sees the raw future trajectory and a derived best
  driving action. It outputs appendix-style CoT only; the original
  `gt_trajectory` remains the training target.
- `self_plan`: the annotator does not see GT. It outputs both CoT and a
  10-point future trajectory. The generated trajectory is stored as
  `pseudo_gt_trajectory`; replacing `gt_trajectory` requires the explicit
  `--use-pseudo-trajectory-as-gt` flag.

Both modes keep the input images/videos read-only. JSON annotations and
compatible training JSON files are written only under the requested output
directory.

## Backends

- `hf_qwen`: local Hugging Face Qwen-VL model, e.g. Qwen3-VL-8B-Instruct.
- `openai_compatible`: OpenAI-compatible chat API, including many vLLM servers.
- `gemini`: Gemini API via `google-genai`.
- `dry_run`: schema-only smoke tests.

## Example Smoke

```bash
python -m tools.cot_annotation.annotate \
  --input ${ARTIFACT_ROOT}/prepared/nuplan/navtest_smoke_json \
  --output-dir ${ARTIFACT_ROOT}/cot_annotation_smoke \
  --mode gt_guided \
  --backend dry_run \
  --limit 2 \
  --overwrite

python -m tools.cot_annotation.validate \
  --annotations ${ARTIFACT_ROOT}/cot_annotation_smoke/annotations.jsonl \
  --output-dir ${ARTIFACT_ROOT}/cot_annotation_smoke_validated \
  --judge-backend heuristic \
  --overwrite

python -m tools.cot_annotation.select \
  --validated ${ARTIFACT_ROOT}/cot_annotation_smoke_validated/validated.jsonl \
  --output-dir ${ARTIFACT_ROOT}/cot_annotation_smoke_selected \
  --max-per-bucket 2 \
  --overwrite
```

## Input Schema

Each input sample is a JSON object or one JSONL row. The minimal expected fields
match the prepared AutoVLA JSON samples:

```json
{
  "token": "sample_id",
  "instruction": "go straight / turn left / turn right ...",
  "velocity": [0.0, 0.0],
  "acceleration": [0.0, 0.0],
  "his_trajectory": [[0.0, 0.0, 0.0]],
  "gt_trajectory": [[1.0, 0.0, 0.0]],
  "front_camera_paths": ["/read/only/image_or_frame.jpg"],
  "front_left_camera_paths": ["/read/only/image_or_frame.jpg"],
  "front_right_camera_paths": ["/read/only/image_or_frame.jpg"]
}
```

`gt_guided` prints `gt_trajectory` into the prompt as a hidden annotation hint.
`self_plan` keeps `gt_trajectory` out of the prompt; it is used only later for
offline consistency scoring when available.

## Output Schema

`annotate.py` writes:

- `annotations.jsonl`: full records with raw model text, parsed annotation,
  annotation metadata, and the compatible sample.
- `compatible_json/*.json`: directly consumable AutoVLA-style samples with
  `cot_output`.
- `errors.jsonl`: per-sample failures, only created when failures occur.

For `self_plan`, the generated trajectory is stored as
`pseudo_gt_trajectory`. It becomes `gt_trajectory` only when
`--use-pseudo-trajectory-as-gt` is explicitly enabled.

`validate.py` writes `validated.jsonl` and bucketed `kept_json/{easy,medium,hard}`.
`select.py` then chooses up to `--max-per-bucket` high-quality samples from each
difficulty bucket.

## Example Qwen3-VL Local Annotation

```bash
python -m tools.cot_annotation.annotate \
  --input <prepared-json-dir> \
  --output-dir <out-dir> \
  --mode gt_guided \
  --backend hf_qwen \
  --model-path ${MODEL_ROOT}/qwen3-vl-8b-instruct
```

Run GPU cleanup before launching real local GPU annotation jobs.

## Example vLLM Annotation for Unified JSONL

`annotate_vllm_unified.py` is the vLLM/OpenAI-compatible path for the repo
unified VL JSONL. It reads Feishu-style internal `video` dict items, decodes
three camera streams into a local JPG cache, sends the frames to a vLLM server
as `image_url` data URIs, and writes `annotated_unified.jsonl` for the later
trajectory codebook/token stage.

The prompt follows AutoVLA's Qwen2.5-VL-72B annotation setup: camera streams,
ego state, driving instruction, a ground-truth best-action hint derived from
the GT trajectory, and four reasoning sections. Defaults match the original
HF annotation script's deterministic generation style: `temperature=0.0`,
`top_p=1.0`, `max_tokens=700`.

```bash
BASE_URL=http://127.0.0.1:8000/v1 \
MODEL=/path/or/served-model-name \
LIMIT=8 \
bash scripts/cot_annotation/run_vllm_cot_unified_smoke.sh
```

For schema and frame-cache smoke without a vLLM server:

```bash
DRY_RUN=1 LIMIT=1 bash scripts/cot_annotation/run_vllm_cot_unified_smoke.sh
```

The full data pipeline can insert this stage before trajectory tokenization:

```bash
ENABLE_COT=1 \
COT_BASE_URL=http://127.0.0.1:8000/v1 \
COT_MODEL=/path/or/served-model-name \
bash scripts/data_pipeline/run_vl_unified_smoke_pipeline.sh
```

## Example Self-Plan + Selection

```bash
python -m tools.cot_annotation.annotate \
  --input <prepared-json-dir> \
  --output-dir <self-plan-out> \
  --mode self_plan \
  --backend hf_qwen \
  --model-path ${MODEL_ROOT}/qwen3-vl-8b-instruct

python -m tools.cot_annotation.validate \
  --annotations <self-plan-out>/annotations.jsonl \
  --output-dir <validated-out> \
  --judge-backend heuristic

python -m tools.cot_annotation.select \
  --validated <validated-out>/validated.jsonl \
  --output-dir <selected-out> \
  --max-per-bucket 100 \
  --min-total-score 0.7 \
  --min-visual-score 0.6
```

For production visual consistency, replace `--judge-backend heuristic` with
`hf_qwen`, `openai_compatible`, or `gemini`. The same backend abstraction is
used by annotation and validation, so later Gemini or vLLM service integration
does not change the surrounding data flow.
