# -*- coding: utf-8 -*-
"""OpenAI 兼容异步客户端：限流、重试、usage 记录；附 Mock 客户端用于冒烟测试。"""

import asyncio
import random
import re
import time


class LLMClient:
    """单个模型的客户端（OpenAI 兼容 chat/completions）。"""

    def __init__(self, model_cfg: dict, defaults: dict):
        self.name = model_cfg["name"]
        self.model_id = model_cfg.get("model_id") or model_cfg["name"]
        self.base_url = model_cfg["base_url"]
        self.api_key = model_cfg["api_key"]
        self.temperature = model_cfg.get("temperature", defaults["temperature"])
        self.max_output_tokens = model_cfg.get(
            "max_output_tokens", defaults["max_output_tokens"])
        self.timeout_s = model_cfg.get("timeout_s", defaults["timeout_s"])
        self.max_retries = int(model_cfg.get("max_retries", defaults["max_retries"]))
        self._sem = asyncio.Semaphore(int(model_cfg.get(
            "concurrency", defaults["concurrency"])))
        # 可选透传参数，例如 Qwen3 关闭 thinking:
        # extra_body: {chat_template_kwargs: {enable_thinking: false}}
        self.extra_body = dict(model_cfg.get("extra_body") or {})
        self._client = None
        self._use_completion_tokens = False  # 部分 API 只认 max_completion_tokens

    def _ensure_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                base_url=self.base_url, api_key=self.api_key,
                timeout=self.timeout_s, max_retries=0)
        return self._client

    def _call_kwargs(self, messages, temperature, max_tokens):
        cap = max_tokens or self.max_output_tokens
        kwargs = dict(model=self.model_id, messages=messages,
                      temperature=temperature if temperature is not None
                      else self.temperature)
        if self._use_completion_tokens:
            kwargs["max_completion_tokens"] = cap
        else:
            kwargs["max_tokens"] = cap
        if self.extra_body:
            kwargs["extra_body"] = dict(self.extra_body)
        return kwargs

    async def chat(self, messages: list, *, stage: str = "",
                   temperature: float = None, max_tokens: int = None) -> dict:
        """一次对话调用。返回 {ok, text, error, latency_ms, prompt_tokens, completion_tokens, finish_reason}。"""
        t0 = time.perf_counter()
        last_err = None
        async with self._sem:
            for attempt in range(self.max_retries + 1):
                try:
                    client = self._ensure_client()
                    resp = await client.chat.completions.create(
                        **self._call_kwargs(messages, temperature, max_tokens))
                    msg = resp.choices[0].message if resp.choices else None
                    text = (msg.content or "") if msg else ""
                    usage = getattr(resp, "usage", None)
                    pt = getattr(usage, "prompt_tokens", None) if usage else None
                    ct = getattr(usage, "completion_tokens", None) if usage else None
                    # usage 缺失时按字符近似（chars//4）
                    if pt is None:
                        pt = sum(len(m["content"]) for m in messages) // 4
                    if ct is None:
                        ct = len(text) // 4
                    return {"ok": True, "text": text, "error": None,
                            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "prompt_tokens": int(pt), "completion_tokens": int(ct),
                            "finish_reason": str(getattr(
                                resp.choices[0], "finish_reason", "")) if resp.choices else ""}
                except Exception as exc:  # noqa: BLE001 —— 统一重试分类
                    last_err = exc
                    text_err = str(exc)
                    # 参数名不兼容：切换 max_tokens 参数后立即重试（不计入退避）
                    if (not self._use_completion_tokens
                            and "max_completion_tokens" in text_err):
                        self._use_completion_tokens = True
                        continue
                    if self._use_completion_tokens and "max_tokens" in text_err \
                            and "max_completion_tokens" not in text_err:
                        self._use_completion_tokens = False
                        continue
                    if attempt < self.max_retries:
                        backoff = min(60.0, 1.8 ** attempt) + random.random()
                        await asyncio.sleep(backoff)
        return {"ok": False, "text": "", "error": f"{type(last_err).__name__}: {last_err}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "prompt_tokens": 0, "completion_tokens": 0, "finish_reason": ""}


class MockClient:
    """离线冒烟：按消息内容返回可解析的确定性回复，不访问网络。"""

    name = "__mock__"

    def __init__(self, model_cfg=None, defaults=None):
        self.max_retries = 0

    async def chat(self, messages: list, *, stage: str = "",
                   temperature=None, max_tokens=None) -> dict:
        t0 = time.perf_counter()
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")

        last_user = next((m["content"] for m in reversed(messages)
                          if m["role"] == "user"), "")
        if "strict grader" in system:
            text = "VERDICT: yes"
        elif "Candidates:" in last_user:  # PD 第 2 层
            ids = re.findall(r"[A-Za-z0-9]+_\d+", last_user)[:5]
            text = "SELECT: " + ", ".join(ids) if ids else "SELECT: "
        elif "skill librarian" in system:  # 目录浏览
            page_ids = re.findall(r"[A-Za-z0-9]+_\d+", last_user)
            if "--- PAGE" in last_user and page_ids:
                ids = [i for i in dict.fromkeys(page_ids)][:5]
                text = "SELECT: " + ", ".join(ids)
            else:
                text = "PAGE 1"
        elif "function body" in system:  # bigcodebench
            text = "```python\n    return None\n```"
        else:
            text = "The answer is 42.\nAnswer: 42"
        pt = sum(len(m["content"]) for m in messages) // 4
        return {"ok": True, "text": text, "error": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "prompt_tokens": pt, "completion_tokens": len(text) // 4,
                "finish_reason": "stop"}


def make_client(model_cfg: dict, defaults: dict):
    if model_cfg.get("name") == "__mock__":
        return MockClient(model_cfg, defaults)
    return LLMClient(model_cfg, defaults)
