# 节点本地路由(node-local routing): 让 AgentLoopWorker 只把请求路由到与自己同节点的 vLLM server,
# 彻底绕开跨节点 Ray object transfer(传 video 解码张量)。
#
# 背景: 多节点 DLC(4 节点/64 卡)上, verl 默认全局 LB(GlobalRequestLoadBalancer)按"全局最少 in-flight"
# 选 server, 不知道调用方 worker 在哪个节点 -> 常把 node-A 的 worker 路由到 node-B 的 server ->
# server.generate.remote(video_data=...) 把解码后的视频张量经 Ray object store 跨节点推送。
# 若该网络平面上 Ray 跨节点 object transfer 卡死, 则 generate 永久 hang, generate_sequences 的
# asyncio.gather 等不齐全部 rollout -> 整步挂死(任务运行中无输出)。
# 单节点 smoke2 因所有 server 同节点(共享内存)从不触发, 故覆盖不到。
#
# 方案: 在 worker 侧的 server_manager 做节点本地路由。每个 worker 知道自己的 node IP
# (ray.util.get_node_ip_address), server 地址即其 node IP(vllm_async_server.py:132),
# 据此过滤出本地 server 子集, 在子集内自己做"最少 in-flight + sticky"选择, 不再依赖全局 LB 的选择。
# 前提(本配置成立): TP=1 时每节点都有 n_gpus_per_node 个本地 server -> 本地子集永远非空。
#
# 注入: 零改 verl 源码。通过 actor_rollout_ref.rollout.agent.agent_loop_manager_class 指向
# 本文件的 NodeLocalAgentLoopManager(ray_trainer.py:851 支持该 config 项)。
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import ray

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopManager,
    AgentLoopWorker,
    AsyncLLMServerManager,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _server_node_ip(server_id: str) -> str:
    """从 server 地址(如 'JUDGE_HOST:PORT' 或 '[::1]:8000')提取 node IP。

    server 地址由 vllm_async_server.py:132 经 ray.util.get_node_ip_address().strip('[]') 生成,
    再附 ':port'。IPv4 用最后一个 ':' rsplit; IPv6 形如 '[addr]:port' 取 ']' 前。
    """
    if server_id.startswith("["):
        # IPv6: [addr]:port
        return server_id[1 : server_id.index("]")]
    return server_id.rsplit(":", 1)[0]


class NodeLocalLLMServerManager(AsyncLLMServerManager):
    """只路由到与本 worker 同节点的 vLLM server 的 server manager。

    - 节点本地: 用本 worker 的 node IP 过滤 server, 仅在本地子集内选 -> 不跨节点传 video 张量。
    - 最少 in-flight: 在本地子集内按本 worker 维护的 in-flight 计数选最闲 server。
    - sticky session: 同 request_id(同一条 multi-turn 对话)复用同一 server, 命中 vLLM prefix cache。
    全局 GlobalRequestLoadBalancer 仍被构造(避免改父类初始化), 但不参与路由决策。
    """

    def __init__(self, config, servers, load_balancer_handle):
        super().__init__(config, servers, load_balancer_handle)
        node_ip = ray.util.get_node_ip_address().strip("[]")
        # 本节点 server 子集
        self._local_server_ids = [
            sid for sid in self._server_id_to_handle if _server_node_ip(sid) == node_ip
        ]
        if not self._local_server_ids:
            # 兜底: 本节点无 server(不该发生于 TP=1/每节点有 server 的配置)则退回全部 server,
            # 行为等价默认全局路由, 不致崩。
            logger.warning(
                "NodeLocalLLMServerManager: no local server on node %s; "
                "falling back to all %d servers (cross-node transfer not avoided).",
                node_ip,
                len(self._server_id_to_handle),
            )
            self._local_server_ids = list(self._server_id_to_handle)
        # 本 worker 内的 in-flight 计数与 sticky 映射(替代全局 LB 的对应状态)
        self._local_inflight: dict[str, int] = {sid: 0 for sid in self._local_server_ids}
        self._sticky: dict[str, str] = {}
        # 用 warning 级别确保在 VERL_LOGGING_LEVEL=WARN 默认下也可见(确认 node-local 已生效)
        logger.warning(
            "NodeLocalLLMServerManager on node %s: %d local servers / %d total.",
            node_ip,
            len(self._local_server_ids),
            len(self._server_id_to_handle),
        )

    async def _acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:
        # sticky: 同一对话复用同 server(turn-1/turn-2 命中 prefix cache)
        server_id = self._sticky.get(request_id)
        if server_id is None:
            # 本地子集内选最少 in-flight
            server_id = min(self._local_inflight, key=self._local_inflight.get)
            self._sticky[request_id] = server_id
        self._local_inflight[server_id] += 1
        handle = self._server_id_to_handle.get(server_id)
        if handle is None:
            raise RuntimeError(f"Unknown server_id in node-local routing: {server_id}")
        return server_id, handle

    def _release_server(self, server_id: str) -> None:
        # 维护本地 in-flight 计数(下溢保护)
        if server_id in self._local_inflight and self._local_inflight[server_id] > 0:
            self._local_inflight[server_id] -= 1


class NodeLocalAgentLoopWorker(AgentLoopWorker):
    """预置 NodeLocalLLMServerManager 的 AgentLoopWorker。

    AgentLoopWorker.__init__ 用 `if not hasattr(self, 'server_manager')` 守卫(agent_loop.py:512),
    故在 super().__init__ 前先建好 server_manager 即可生效, 无需改父类。
    """

    def __init__(
        self,
        config,
        servers,
        load_balancer_handle,
        teacher_servers=None,
        teacher_load_balancer_handle=None,
        reward_loop_worker_handles=None,
    ):
        # 提前建本地路由 server_manager; 父类 __init__ 检测到已存在则跳过默认构造。
        self.server_manager = NodeLocalLLMServerManager(
            config,
            servers,
            load_balancer_handle=load_balancer_handle,
        )
        super().__init__(
            config,
            servers,
            load_balancer_handle,
            teacher_servers,
            teacher_load_balancer_handle,
            reward_loop_worker_handles,
        )


class NodeLocalAgentLoopManager(AgentLoopManager):
    """用 NodeLocalAgentLoopWorker 替换默认 worker 类的 AgentLoopManager。

    AgentLoopManager.__init__ 用 `if not hasattr(self, 'agent_loop_workers_class')` 守卫
    (agent_loop.py:1210), 故在 super().__init__ 前设好该属性即可, 无需改父类。
    经 actor_rollout_ref.rollout.agent.agent_loop_manager_class 注入。
    """

    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(NodeLocalAgentLoopWorker)
        super().__init__(*args, **kwargs)

    async def _init_agent_loop_workers(self):
        """覆写父类: 把 AgentLoopWorker 的 round-robin 节点池限制为"承载 vLLM server 的节点"。

        ★ 根因(第一步 rollout 挂起):
        verl 原版(agent_loop.py:1305)按"所有 CPU>0 的 alive 节点"round-robin 放置 worker。
        多节点 DLC 是 head(coordinator, 无 GPU/无 vLLM server) + N 个 GPU worker 节点的**非对称**
        拓扑, ray.nodes() 含 head。于是约 1/(N+1) 的 AgentLoopWorker 被放到 head 节点, 这些 worker
        的本地 server 子集为空 -> 命中 NodeLocalLLMServerManager 兜底 -> fallback 回全部 server
        -> turn-2 重传 video 跨节点 -> generate 永久 hang -> generate_sequences 的 asyncio.gather
        等不齐 -> 整步挂死。单节点 smoke 池里只有自己, 永远命不中此坑, 故覆盖不到。

        修复: 仅在 server_addresses 实际所在的节点上 round-robin, 保证每个 worker 都与 ≥1 个本地
        server 同节点 -> 本地子集永不空 -> 不触发跨节点 fallback。其余逻辑与父类逐字一致。
        """
        self.agent_loop_workers = []
        num_workers = self.rollout_config.agent.num_workers
        load_balancer_handle = self.global_load_balancer
        servers = list(zip(self.server_addresses, self.server_handles, strict=True))

        if self.distillation_enabled:
            teacher_servers = {
                key: list(
                    zip(
                        self.teacher_model_manager.server_addresses[key],
                        self.teacher_model_manager.server_handles[key],
                        strict=True,
                    )
                )
                for key in self.teacher_model_manager.server_addresses
            }
            teacher_load_balancer_handle = dict(self.teacher_model_manager.load_balancer_handle)
        else:
            teacher_servers = None
            teacher_load_balancer_handle = None

        # ★ 关键: 只选"有 vLLM server 的节点"作为 round-robin 池(排除 head 等无 server 的 CPU 节点)。
        server_ips = {_server_node_ip(addr) for addr in self.server_addresses}
        alive_cpu_nodes = [
            node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0
        ]
        node_ids = [n["NodeID"] for n in alive_cpu_nodes if n.get("NodeManagerAddress") in server_ips]
        if not node_ids:
            # 兜底: IP 映射意外失败时退回父类原行为(全部 CPU 节点), 不致崩(但可能再现 hang, 故告警)。
            logger.warning(
                "NodeLocal placement: no server-bearing node matched server_ips=%s; "
                "falling back to ALL %d CPU nodes (head-placement hang risk!).",
                server_ips,
                len(alive_cpu_nodes),
            )
            node_ids = [n["NodeID"] for n in alive_cpu_nodes]
        logger.warning(
            "NodeLocal placement: %d AgentLoopWorker(s) over %d server-bearing node(s) "
            "(filtered from %d alive CPU nodes; server_ips=%s).",
            num_workers,
            len(node_ids),
            len(alive_cpu_nodes),
            sorted(server_ips),
        )

        for i in range(num_workers):
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                self.agent_loop_workers_class.options(
                    name=f"agent_loop_worker_{i}" + f"_{uuid4().hex[:8]}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(
                    self.config,
                    servers,
                    load_balancer_handle,
                    teacher_servers,
                    teacher_load_balancer_handle,
                    self.reward_loop_worker_handles,
                )
            )
