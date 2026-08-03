"""rubric judge HTTP 调用共享客户端(选择器 + 重试 + 4xx 早退 + 日志)。

抽自 causal_mcq_reward._call_judge 的完整重试语义, 供 reward legacy 4 轴 / reward
perquestion grader / 离线标注脚本共用(CLAUDE.md 复用优先: 不重写 HTTP/重试/日志)。

语义(与 reward _call_judge 逐字对齐, 零行为漂移):
- 选择器: 默认 HealthGatedPicker(iteration 进展健康门 + least-load), env
  CAUSAL_MCQ_JUDGE_LB_MODE=roundrobin 可回退到纯轮询。裸 host:port 补 http://。
- 重试: 每 retry_interval 秒一次, 最多 max_attempts 次。200 但 parse_fail 也算可重试失败
  (temp 采样, 换一次可能就 parse 成功——reward 原行为, 必须保留)。
- 4xx(除 429 限流)确定性失败: 重试无效, 立即返回(不烧 max_attempts 次); 5xx/429/超时/连接错仍重试。
- 日志: log_fn 回调, 首次 + 每 10 次 + 全部失败时打(对齐 reward _log, step0 卡住时可见)。

不依赖 reward 模块(避免循环 import)。调用方自带 parse_fn。
"""
from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Callable, Optional

try:  # step-level progress counter (best-effort; no-op if ray 未初始化/离线脚本)
    from progress_counter import incr as _progress_incr
except Exception:  # pragma: no cover
    _progress_incr = None


def _incr_judge_fail(is_timeout: bool) -> None:
    """Best-effort: 把单次 judge 失败按 timeout 与否计入 step 进度行。吞异常。"""
    if _progress_incr is None:
        return
    try:
        _progress_incr("judge_timeout" if is_timeout else "judge_fail")
    except Exception:
        pass


def parse_judge_urls(urls_env_or_str: str | None = None) -> list[str]:
    """从 env CAUSAL_MCQ_JUDGE_URLS 或传入逗号分隔串取 URL 列表, 裸 host:port 补 http://。"""
    raw = urls_env_or_str if urls_env_or_str is not None else os.environ.get("CAUSAL_MCQ_JUDGE_URLS", "")
    out: list[str] = []
    for u in raw.split(","):
        u = u.strip()
        if not u:
            continue
        if not u.startswith("http"):
            u = "http://" + u
        out.append(u.rstrip("/"))
    return out


class RoundRobin:
    """round-robin URL 选择器。reward 多 worker 共享一个模块级实例(对齐原 _rr_counter)。"""

    def __init__(self, urls: list[str]) -> None:
        self._urls = urls
        self._i = 0

    def next(self) -> str | None:
        if not self._urls:
            return None
        url = self._urls[self._i % len(self._urls)]
        self._i += 1
        return url


# ---------------- HealthGatedPicker: iteration 进展健康门 + least-load ----------------
# /metrics 抓取正则(编译一次, 只取 3 个 gauge/counter, 不在 128KB 全文里做重活)。
# 行样例: vllm:num_requests_running{engine="2",model_name="default"} 1.0
#         vllm:iteration_tokens_total_sum{engine="2",model_name="default"} 2.8986545e+07
_RE_RUNNING = re.compile(r'^vllm:num_requests_running\{engine="(\d+)"[^}]*\}\s+(\S+)')
_RE_WAITING = re.compile(r'^vllm:num_requests_waiting\{engine="(\d+)"[^}]*\}\s+(\S+)')
_RE_ITER_SUM = re.compile(r'^vllm:iteration_tokens_total_sum\{engine="(\d+)"[^}]*\}\s+(\S+)')


class HealthGatedPicker:
    """least-load + iteration-progress 健康门 URL 选择器(drop-in 替代 RoundRobin)。

    动机: vLLM dp-engine 在 39k 大 prompt + 512 burst 下会集体通信(NCCL/MoE all-reduce)
    hang 死——engine 进程活着(/metrics 200)但推理循环死了: running=1、iteration_tokens
    零增长、KV 几乎空、waiting 排队不进、num_preemptions=0 不驱逐。死锁 engine 不会自愈,
    只有重启 pod 才清。此时:
      - 纯 round-robin 会把新请求送到死引擎;
      - 队列深度 least-load 也判不出(死引擎可能 running=1 waiting=0 看着"最轻");
      - 只有 iteration_tokens_total 的增量能识别"在跑但不出活"的死锁。

    设计: 后台 daemon 线程每 refresh 秒并发抓各 URL /metrics(每抓 scrape_timeout 秒),
    算每节点(=URL, 后面 4 个 dp-engine 求和):
      load   = Σ_engines (running + waiting)
      wedged = 任一 engine (running>0 且 iteration_tokens 增量==0)  ← 死锁信号
    next(): 先在非 wedged 节点里选 load 最小; 全 wedged 则 best-effort 选 load 最小;
      平手 round-robin; 启动初期无数据/抓取全失败 → 退化纯 round-robin(零 blast radius)。

    注: 节点级信号是粗粒度(看不到单 engine 死锁, 但新请求送到有死引擎的节点会被该节点
    dp-router 分到健康 sibling engine, 风险有限; 真 in-flight 卡死的请求靠 timeout 砍断
    重试回到本选择器再选——故必须配合理 timeout, 选择器单独救不了已在飞的请求)。

    env:
      CAUSAL_MCQ_JUDGE_LB_MODE=health(默认)|roundrobin
      CAUSAL_MCQ_JUDGE_LB_REFRESH=5.0        # 抓取间隔
      CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT=2.5 # 单次 /metrics 抓取超时
    """

    def __init__(
        self,
        urls: list[str],
        refresh: float = 5.0,
        scrape_timeout: float = 2.5,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._urls = urls
        self._refresh = refresh
        self._scrape_timeout = scrape_timeout
        self._log_fn = log_fn
        self._lock = threading.Lock()
        self._load: dict[str, float] = {u: 0.0 for u in urls}
        self._wedged: dict[str, bool] = {u: False for u in urls}
        self._prev_iter: dict[str, dict[str, float]] = {u: {} for u in urls}  # {url: {engine: prev_sum}}
        self._have_data = False
        self._rr_i = 0  # 平手/退化 round-robin 计数
        if urls:
            threading.Thread(target=self._loop, daemon=True).start()

    def _scrape_one(self, url: str) -> str | None:
        import requests
        r = requests.get(f"{url}/metrics", timeout=self._scrape_timeout)
        if r.status_code != 200:
            return None
        return r.text

    @staticmethod
    def _parse(text: str) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        running: dict[str, float] = {}
        waiting: dict[str, float] = {}
        iters: dict[str, float] = {}
        for line in text.splitlines():
            m = _RE_RUNNING.match(line)
            if m:
                running[m.group(1)] = float(m.group(2))
                continue
            m = _RE_WAITING.match(line)
            if m:
                waiting[m.group(1)] = float(m.group(2))
                continue
            m = _RE_ITER_SUM.match(line)
            if m:
                iters[m.group(1)] = float(m.group(2))
        return running, waiting, iters

    def _loop(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(max_workers=max(1, len(self._urls)))
        while True:
            try:
                self._tick(ex)
            except Exception as exc:  # 后台线程不能因异常死掉
                if self._log_fn:
                    self._log_fn(f"[lb] 后台 tick 异常(忽略继续): {type(exc).__name__}: {exc}")
            time.sleep(self._refresh)

    def _tick(self, ex) -> None:
        futs = {u: ex.submit(self._scrape_one, u) for u in self._urls}
        new_load: dict[str, float] = {}
        new_wedged: dict[str, bool] = {}
        for u, f in futs.items():
            try:
                text = f.result(timeout=self._scrape_timeout + 1.0)
            except Exception:
                text = None
            if text is None:
                # 抓取失败: 重罚(不选该节点), 视为 wedged
                new_load[u] = 1e9
                new_wedged[u] = True
                continue
            running, waiting, iters = self._parse(text)
            load = sum(running.values()) + sum(waiting.values())
            # 死锁判定: 任一 engine running>0 且有前值且 iteration 增量==0
            prev = self._prev_iter.get(u, {})
            wedged = False
            for eng, cur in iters.items():
                if eng in prev and running.get(eng, 0.0) > 0.0 and cur - prev[eng] == 0.0:
                    wedged = True
                    break
            self._prev_iter[u] = iters
            new_load[u] = load
            new_wedged[u] = wedged
        with self._lock:
            self._load = new_load
            self._wedged = new_wedged
            self._have_data = True

    def next(self) -> str | None:
        if not self._urls:
            return None
        with self._lock:
            have = self._have_data
            load = dict(self._load)
            wedged = dict(self._wedged)
        # 启动初期无数据 → 退化 round-robin(零 blast radius)
        if not have:
            url = self._urls[self._rr_i % len(self._urls)]
            self._rr_i += 1
            return url
        # 优先非死锁节点; 全死则 best-effort 全选
        healthy = [u for u in self._urls if not wedged.get(u, False)]
        cand = healthy if healthy else list(self._urls)
        cand.sort(key=lambda u: load.get(u, 1e9))
        min_load = load.get(cand[0], 1e9)
        ties = [u for u in cand if load.get(u, 1e9) == min_load]
        if len(ties) == 1:
            return ties[0]
        url = ties[self._rr_i % len(ties)]
        self._rr_i += 1
        return url

    def status(self) -> str:
        """调试用: 返回当前各节点 load/wedged 概览(reward 失败时打日志可见)。"""
        with self._lock:
            load = dict(self._load)
            wedged = dict(self._wedged)
        parts = [f"{u.rsplit('//',1)[-1]}:load={int(load.get(u,0))}/{'WEDGED' if wedged.get(u) else 'ok'}" for u in self._urls]
        return "[lb] " + " ".join(parts)


def chat_with_retry(
    urls: list[str],
    payload: dict[str, Any],
    *,
    timeout: float = 30.0,
    retry_interval: float = 2.0,
    max_attempts: int = 50,
    parse_fn: Optional[Callable[[str], Any]] = None,
    rr: Optional[RoundRobin] = None,
    tag: str = "judge",
    log_fn: Optional[Callable[[str], None]] = None,
) -> tuple[Any, str]:
    """POST /v1/chat/completions 到 judge, round-robin + 重试 + 4xx 早退。

    parse_fn 非 None: 200 且 parse_fn(text) 非 None 才算成功, 返回 (parsed, ""); 200 但 parse 失败
        → 记 parse_fail 并进下一轮重试(保留 reward 原 temp 采样重试语义)。
    parse_fn 为 None: 200 即成功, 返回 (text, "")。
    4xx(除 429): 立即返回 (None, http_err), 不重试(确定性失败)。
    全部重试失败/无 URL: 返回 (None, err)。
    """
    import requests  # 延迟 import, 调用方环境必有

    if rr is None:
        rr = RoundRobin(urls)
    last_err = ""
    for attempt in range(max_attempts):
        url = rr.next()
        if url is None:
            if log_fn:
                log_fn(f"CAUSAL_MCQ_JUDGE_URLS 为空, 跳过 {tag} → fallback")
            _incr_judge_fail(False)
            return None, "no judge urls configured"
        try:
            resp = requests.post(
                f"{url}/v1/chat/completions", json=payload, timeout=timeout
            )
            if resp.status_code != 200:
                last_err = f"http {resp.status_code}: {resp.text[:200]}"
                # 4xx(除 429 限流)是确定性失败: 重试无效, 立即 fallback, 不烧 max_attempts 次。
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    if log_fn:
                        log_fn(f"{tag} 确定性失败 attempt {attempt+1}/{max_attempts} "
                               f"url={url} {last_err} → 不重试直接 fallback")
                    _incr_judge_fail(False)
                    return None, last_err
            else:
                data = resp.json()
                txt = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                if parse_fn is None:
                    return txt, ""
                parsed = parse_fn(txt)
                if parsed is not None:
                    return parsed, ""
                last_err = f"parse_fail: {txt[:200]!r}"
        except Exception as exc:  # 超时/连接错误
            last_err = f"{type(exc).__name__}: {exc}"
        # 进度计数: 走到这里说明是可重试失败(5xx/429/parse_fail/超时/连接错), 按 timeout 与否分类
        _incr_judge_fail("Timeout" in last_err)
        # 日志: 首次 + 每 10 次 + 最后一次, 避免刷屏又保留可见性
        if log_fn and (attempt == 0 or attempt % 10 == 0 or attempt == max_attempts - 1):
            extra = ""
            if attempt == 0 and hasattr(rr, "status"):
                extra = " " + rr.status()
            log_fn(f"{tag} 失败 attempt {attempt+1}/{max_attempts} url={url} {last_err} → 重试{extra}")
        if attempt < max_attempts - 1:
            time.sleep(retry_interval)
    if log_fn:
        log_fn(f"{tag} 全部 {max_attempts} 次重试失败, fallback (last_err={last_err})")
    return None, last_err


# ---------------- reward 侧共享的选择器单例(对齐原 _rr_counter 行为) ----------------
# 类型: RoundRobin | HealthGatedPicker, 都实现 .next() -> str|None, drop-in。
_RR: Optional[Any] = None


def reward_round_robin() -> Any:
    """reward 模块用的全局选择器(读 env 一次, 与原 _JUDGE_URLS 模块级读取一致)。

    默认 HealthGatedPicker(iteration 进展健康门 + least-load, 防止把请求送到死锁 engine);
    env CAUSAL_MCQ_JUDGE_LB_MODE=roundrobin 回退到纯轮询(零 blast radius 逃生口)。
    """
    global _RR
    if _RR is None:
        urls = parse_judge_urls()
        mode = os.environ.get("CAUSAL_MCQ_JUDGE_LB_MODE", "health").strip().lower()
        if mode == "roundrobin" or len(urls) < 2:
            _RR = RoundRobin(urls)
        else:
            _RR = HealthGatedPicker(
                urls,
                refresh=float(os.environ.get("CAUSAL_MCQ_JUDGE_LB_REFRESH", "5")),
                scrape_timeout=float(os.environ.get("CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT", "2.5")),
            )
    return _RR
