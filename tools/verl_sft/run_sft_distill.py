"""verl SFT 入口 wrapper(for Qwen3.5-4B distill): monkeypatch rope 后再跑 sft_trainer。

为什么需要: multiturn_sft_dataset.__getitem__ 的 Qwen-VL rope 分支(verl/utils/dataset/
multiturn_sft_dataset.py:410-428)对 Qwen3VLProcessor 会调 get_qwen3_vl_rope_index —— 那是
qwen3_vl 的 MRoPE 参数(mrope_section[24,20,20]/rope_theta5e6), 对 qwen3.5(section[11,11,10]/
theta1e7/partial_rotary0.25)算出的 4D position_ids 是错的, 训练会用错位置编码。
修法: 把模块级 get_qwen3_vl_rope_index 换成委托给 HF processor 自己的 get_rope_index ——
processor 从 4B 模型目录加载, 自带正确 qwen3.5 rope 配置。

用法(torchrun): torchrun ... -m tools.verl_sft.run_sft_distill <hydra overrides...>
"""
from __future__ import annotations

import verl.utils.dataset.multiturn_sft_dataset as _sft_ds


def _make_qwen35_rope_index(original_fn):
    def _rope_index(processor, *, input_ids, image_grid_thw=None, video_grid_thw=None,
                    second_per_grid_ts=None, attention_mask=None):
        # qwen3.5 的 HF processor 自带 get_rope_index, 用其自己的 mrope_section/theta 算
        proc_get = getattr(processor, "get_rope_index", None)
        if callable(proc_get):
            try:
                return proc_get(
                    input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                    attention_mask=attention_mask,
                )
            except TypeError:
                # 某些 processor 签名略有差异, 退回位置参数
                return proc_get(input_ids, image_grid_thw, video_grid_thw,
                                second_per_grid_ts, attention_mask)
        # 退路: 非 qwen3.5 或 processor 无该方法 -> 用原 qwen3_vl 实现
        return original_fn(processor, input_ids=input_ids, image_grid_thw=image_grid_thw,
                           video_grid_thw=video_grid_thw,
                           second_per_grid_ts=second_per_grid_ts, attention_mask=attention_mask)
    return _rope_index


# 必须在 sft_trainer 创建 dataset 之前替换模块级名字(__getitem__ 每次调用按名字解析, 运行时生效)
_sft_ds.get_qwen3_vl_rope_index = _make_qwen35_rope_index(_sft_ds.get_qwen3_vl_rope_index)

from verl.trainer.sft_trainer import main  # @hydra.main 装饰; main() 读 sys.argv hydra overrides

if __name__ == "__main__":
    main()
