"""Step-level global progress counter for causal MCQ RL (best-effort, zero-NCCL).

一个 Ray named actor (num_cpus=0) 持有计数器, 被 AgentLoopWorker (rollout/rubric done)
和 reward 函数 (judge fail/timeout/fallback) 增量更新。后台线程每 PRINT_INTERVAL 秒
往 stdout 打一行聚合进度 (Ray 会把 actor stdout 转发进 driver 日志, 你 tail 的那个 .log):

  [progress step=1 t=125s] rollout=612/1024 rubric=403/1024 judge_fail=47 judge_timeout=12 fallback=8

跨节点成本: 零。tqdm/print 只是本地整数计数 + stdout; incr 走普通 Ray actor RPC
(毫秒级, 与 NCCL allreduce 是两条独立通道), 不传张量不碰 collective。
- rollout worker (AgentLoopWorker): `from tools.reward.progress_counter import ...`
  (rollout worker env 的 PYTHONPATH 含 repo 根, 与 tools.verl_agent_loops 同链路)。
- reward worker (RewardLoopWorker 跑自定义 reward 函数): `from progress_counter import ...`
  (reward 函数所在目录 tools/reward/ 在 reward worker sys.path 上, 同 `from judge_client import`)。

所有 public helper 吞异常: 进度是 best-effort, 绝不破坏 rollout/reward。Ray 未初始化
(离线脚本复用 judge_client.chat_with_retry) 时 no-op。
"""
import os
import threading
import time

import ray

ACTOR_NAME = "causal_mcq_progress"
NAMESPACE = "progress"
PRINT_INTERVAL = float(os.environ.get("CAUSAL_MCQ_PROGRESS_INTERVAL", "5"))
_KEYS = ("rollout_done", "rubric_done", "judge_fail", "judge_timeout", "rubric_fallback")


@ray.remote(num_cpus=0)
class _ProgressCounter:
    def __init__(self):
        self._lock = threading.Lock()
        self._c = {k: 0 for k in _KEYS}
        self._total = 0
        self._step = -1
        self._step_t0 = time.time()
        self._done = False  # rollout+rubric 均达 total 后置 True, step_start 重置; 抑制满后刷屏
        self._printer = threading.Thread(target=self._print_loop, daemon=True)
        self._printer.start()

    def step_start(self, step, n_samples):
        """新 step 的第一个调用者 (step 严格增大) 重置计数器; 所有调用者累加 total。

        64 个 AgentLoopWorker 各以自己的分片大小 (16) 调一次 → total=1024。
        用严格增大判 reset, 防止上一个 step 的迟来调用把刚开的新 step 又抹掉。
        """
        with self._lock:
            step = int(step)
            if step > self._step:
                self._c = {k: 0 for k in _KEYS}
                self._total = 0
                self._step = step
                self._step_t0 = time.time()
                self._done = False
            self._total += int(n_samples)

    def incr(self, key, n=1):
        with self._lock:
            self._c[key] = self._c.get(key, 0) + int(n)

    def _print_loop(self):
        while True:
            time.sleep(PRINT_INTERVAL)
            with self._lock:
                c = dict(self._c)
                total = self._total
                step = self._step
                elapsed = int(time.time() - self._step_t0)
                # rollout+rubric 均达 total (且 total>0) → 打一行 DONE 摘要后静默,
                # 不再每 5s 刷 1024/1024 噪音, 直到下个 step 的 step_start 重置 _done。
                if total > 0 and c['rollout_done'] >= total and c['rubric_done'] >= total:
                    if self._done:
                        continue
                    self._done = True
                    print(
                        f"[progress step={step} t={elapsed}s] DONE "
                        f"rollout={c['rollout_done']}/{total} "
                        f"rubric={c['rubric_done']}/{total} "
                        f"judge_fail={c['judge_fail']} "
                        f"judge_timeout={c['judge_timeout']} "
                        f"fallback={c['rubric_fallback']} "
                        f"(waiting for trainer to finish step)",
                        flush=True,
                    )
                    continue
            print(
                f"[progress step={step} t={elapsed}s] "
                f"rollout={c['rollout_done']}/{total} "
                f"rubric={c['rubric_done']}/{total} "
                f"judge_fail={c['judge_fail']} "
                f"judge_timeout={c['judge_timeout']} "
                f"fallback={c['rubric_fallback']}",
                flush=True,
            )


_handle = None


def _get_counter():
    """Get-or-create 命名 progress actor。不可用返回 None。"""
    global _handle
    if _handle is not None:
        return _handle
    if not ray.is_initialized():
        return None
    try:
        _handle = ray.get_actor(ACTOR_NAME, namespace=NAMESPACE)
        return _handle
    except Exception:
        pass
    try:
        _handle = _ProgressCounter.options(name=ACTOR_NAME, namespace=NAMESPACE).remote()
        return _handle
    except Exception:
        try:
            _handle = ray.get_actor(ACTOR_NAME, namespace=NAMESPACE)
            return _handle
        except Exception:
            _handle = None
            return None


def step_start(step, n_samples):
    """Fire-and-forget。吞所有异常。"""
    h = _get_counter()
    if h is None:
        return
    try:
        h.step_start.remote(step, n_samples)
    except Exception:
        global _handle
        _handle = None


def incr(key, n=1):
    """Fire-and-forget 增量。吞所有异常。"""
    h = _get_counter()
    if h is None:
        return
    try:
        h.incr.remote(key, n)
    except Exception:
        global _handle
        _handle = None
