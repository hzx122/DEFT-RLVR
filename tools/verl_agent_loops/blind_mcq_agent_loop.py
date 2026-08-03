# 因果 MCQ two-turn 盲选 agent-loop。
# turn-1: 给场景+三相机video(无选项) -> 模型规划 HIGH_LEVEL_DECISION;
# turn-2: 程序注入候选选项(extra_info.options_prompt)作为一个 user turn -> 模型出 FINAL_CHOICE。
# 两轮拼成一条序列, turn-1/turn-2 的 assistant token response_mask=1、注入选项 token mask=0,
# GRPO 标量 advantage 把 turn-2 reward 梯度回传 turn-1(盲选规划)。
#
# 仿 single_turn_agent_loop.py。经 rollout.agent.agent_loop_config_path 注册(name=blind_mcq_agent)。
# 关键: turn-2 generate 必须重传 image_data/video_data(vLLM server 无状态)。
import logging
import os
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("blind_mcq_agent")
class BlindMcqAgentLoop(AgentLoopBase):
    """Two-turn blind-choice causal MCQ: plan (no options) -> inject options -> FINAL_CHOICE."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        # 每轮(turn-1规划/turn-2答案)生成上限, 与评测 max-tokens 对齐, 与 response_length(两轮总容器)解耦
        self.turn_max_tokens = int(os.getenv("BLIND_MCQ_TURN_MAX_TOKENS", "12000"))

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])  # system + user(scene+video, NO options)
        extra_info = kwargs.get("extra_info") or {}
        options_prompt = str(extra_info.get("options_prompt") or "")

        # 1. 抽 video/image(仅一次, 两轮复用)
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        request_id = uuid4().hex  # 两轮同 id 命中 prefix cache
        metrics: dict[str, Any] = {}
        # 每轮单独的采样参数: 覆盖框架按 response_length(两轮总容器)注入的 max_tokens,
        # 限单轮 <= turn_max_tokens(默认12000), 防 turn-1 长 CoT 吃满总容器把 turn-2 的 FINAL_CHOICE 挤没。
        turn_sampling_params = dict(sampling_params)
        turn_sampling_params["max_tokens"] = self.turn_max_tokens

        # 2. turn-1 prompt(add_generation_prompt 自动加 assistant 起始)
        turn1_prompt_ids = await self.apply_chat_template(messages, images=images, videos=videos)

        # 3. turn-1 generate: 盲选规划 -> HIGH_LEVEL_DECISION
        with simple_timer("generate_sequences", metrics):
            out1: TokenOutput = await self.server_manager.generate(
                request_id=request_id, prompt_ids=turn1_prompt_ids,
                sampling_params=turn_sampling_params, image_data=images, video_data=videos,
            )
        turn1_resp_ids = list(out1.token_ids)

        # 4. 注入选项 user turn(纯文本, remove_system_prompt 去重复 system 前缀)
        inject_ids: list[int] = []
        turn2_resp_ids: list[int] = []
        if options_prompt:
            # turn-1 模型生成通常不含结尾 <|im_end|>, 需补上让 assistant 段正确闭合,
            # 否则拼接的 turn-2 对话格式非法(turn-1 assistant 没闭合就接 user)。
            im_end_ids = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
            inject_msg = [{"role": "user", "content": options_prompt}]
            inject_body_ids = await self.apply_chat_template(
                inject_msg, images=None, videos=None, remove_system_prompt=True,
            )
            inject_ids = im_end_ids + inject_body_ids
            # 5. 拼 turn-2 完整 prompt = turn1_prompt + turn1_resp + <|im_end|>\n + inject_body
            turn2_prompt_ids = turn1_prompt_ids + turn1_resp_ids + inject_ids
            # 6. turn-2 generate: FINAL_CHOICE (★重传 video_data, server 无状态)
            with simple_timer("generate_sequences", metrics):
                out2: TokenOutput = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=turn2_prompt_ids,
                    sampling_params=turn_sampling_params, image_data=images, video_data=videos,
                )
            turn2_resp_ids = list(out2.token_ids)

        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = out1.num_preempted if out1.num_preempted is not None else -1

        # 7. 组装 response: turn1_resp + <|im_end|>(turn1闭合,算turn1 loss) + inject_body(mask0) + turn2_resp
        if inject_ids:
            im_end_len = len(self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False))
            inject_body_len = len(inject_ids) - im_end_len
            response_ids = turn1_resp_ids + inject_ids + turn2_resp_ids
            response_mask = (
                [1] * (len(turn1_resp_ids) + im_end_len)   # turn-1 生成 + 其闭合符
                + [0] * inject_body_len                     # 注入选项(非模型生成)
                + [1] * len(turn2_resp_ids)                 # turn-2 生成
            )
        else:
            response_ids = turn1_resp_ids
            response_mask = [1] * len(turn1_resp_ids)

        output = AgentLoopOutput(
            prompt_ids=turn1_prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            multi_modal_data=multi_modal_data,
            num_turns=4 if inject_ids else 2,
            metrics=metrics,
            extra_fields={"turn_scores": [], "tool_rewards": []},
        )
        return output
