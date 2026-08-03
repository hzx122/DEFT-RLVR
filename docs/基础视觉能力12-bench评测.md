# 基础视觉能力评测

使用 `scripts/eval/run_bench12_eval_local.sh` 在本地通过 VLMEvalKit 评测视觉模型。设置 `PROJECT_ROOT`、`ARTIFACT_ROOT`、`MODEL_ROOT` 和可写的数据缓存 `LMUData`。用 `MODELS_SPEC` 指定模型名称和本地权重目录。

```bash
export MODELS_SPEC="base=${MODEL_ROOT}/Qwen3-VL-8B-Instruct"
bash scripts/eval/run_bench12_eval_local.sh
```

可用 `BENCHMARKS=ERQA` 运行单项评测。DA-2K、RefSpatial-Bench 和 ViewSpatialBench 的数据位置通过 `DA2K_ROOT`、`REFSPATIAL_ROOT` 和 `VIEWSPATIAL_ROOT` 设置。比较两组结果时，应同时核对已完成的数据集和每项评测的样本数。
