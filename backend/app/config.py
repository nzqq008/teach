from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, set_key
from pydantic import BaseModel, Field

ProviderName = Literal[
    "openai",
    "openrouter",
    "gemini",
    "anthropic",
    "deepseek",
    "dashscope",
    "openai_compatible",
    "mock",
]

PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "anthropic": "https://api.anthropic.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openai_compatible": "http://127.0.0.1:11434/v1",
    "mock": "",
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "openrouter": "google/gemini-2.5-flash",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-5",
    "deepseek": "deepseek-flash",
    "dashscope": "qwen-plus",
    "openai_compatible": "qwen2.5:14b",
    "mock": "mock-deterministic-v1",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"


class EndpointConfig(BaseModel):
    provider: ProviderName = "mock"
    api_key: str = ""
    base_url: str = ""
    model: str = "mock-deterministic-v1"
    fast_model: str = ""
    temperature: float = 0.3
    max_tokens: int = 8192

    @property
    def resolved_base_url(self) -> str:
        return (self.base_url or PROVIDER_DEFAULT_URLS.get(self.provider, "")).rstrip("/")

    @property
    def resolved_model(self) -> str:
        return self.model or PROVIDER_DEFAULT_MODELS.get(self.provider, "")

    @property
    def resolved_fast_model(self) -> str:
        return (self.fast_model or "").strip() or self.resolved_model

    def as_fast_endpoint(self) -> "EndpointConfig":
        if not self.fast_model or self.fast_model.strip() == self.resolved_model:
            return self
        return self.model_copy(update={"model": self.fast_model.strip(), "temperature": 0.1})

    @property
    def is_live(self) -> bool:
        if self.provider == "mock":
            return False
        if self.provider == "openai_compatible":
            return bool(self.resolved_base_url and self.resolved_model)
        return bool(self.api_key and self.resolved_model)


class AppConfig(BaseModel):
    llm: EndpointConfig = Field(default_factory=EndpointConfig)
    simulator: EndpointConfig | None = None
    judge: EndpointConfig | None = None
    data_dir: Path = Field(default_factory=lambda: BACKEND_ROOT / "data")
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    def effective_simulator(self) -> EndpointConfig:
        if self.simulator and (self.simulator.provider == "mock" or self.simulator.is_live):
            return self.simulator
        return self.llm

    def effective_judge(self) -> EndpointConfig:
        if self.judge and (self.judge.provider == "mock" or self.judge.is_live):
            return self.judge
        return self.llm


def _mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def _read_env_merged() -> dict[str, str]:
    merged: dict[str, str] = {}
    if ENV_PATH.exists():
        for k, v in dotenv_values(ENV_PATH).items():
            if v is not None:
                merged[k] = v
    for k, v in os.environ.items():
        if k.startswith(("LLM_", "SIMULATOR_", "JUDGE_", "APP_", "DATA_DIR", "LOG_LEVEL")):
            if v:
                merged[k] = v
    return merged


def load_app_config() -> AppConfig:
    env = _read_env_merged()
    raw_provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    api_key = (env.get("LLM_API_KEY") or "").strip()
    base_url = (env.get("LLM_BASE_URL") or "").strip()
    model = (env.get("LLM_MODEL") or "").strip()

    if not raw_provider:
        raw_provider = "openai" if api_key else "mock"
    if raw_provider not in PROVIDER_DEFAULT_URLS:
        raw_provider = "openai_compatible"

    # If user picked a cloud provider in .env.example without setting a key yet,
    # keep the configured provider visible in metadata, but let caller know is_live=False.
    llm_cfg = EndpointConfig(
        provider=raw_provider,  # type: ignore[arg-type]
        api_key=api_key,
        base_url=base_url,
        model=model or PROVIDER_DEFAULT_MODELS[raw_provider],
        fast_model=(env.get("LLM_FAST_MODEL") or "").strip(),
        temperature=float(env.get("LLM_TEMPERATURE") or 0.3),
        max_tokens=int(env.get("LLM_MAX_TOKENS") or 2400),
    )

    def _load_role(prefix: str) -> EndpointConfig | None:
        rp = (env.get(f"{prefix}_PROVIDER") or "").strip().lower()
        rk = (env.get(f"{prefix}_API_KEY") or "").strip()
        ru = (env.get(f"{prefix}_BASE_URL") or "").strip()
        rm = (env.get(f"{prefix}_MODEL") or "").strip()
        if not any([rp, rk, ru, rm]):
            return None
        provider = rp or llm_cfg.provider
        if provider not in PROVIDER_DEFAULT_URLS:
            provider = "openai_compatible"
        return EndpointConfig(
            provider=provider,  # type: ignore[arg-type]
            api_key=rk or llm_cfg.api_key,
            base_url=ru or ("" if rp and rp != llm_cfg.provider else llm_cfg.base_url),
            model=rm or PROVIDER_DEFAULT_MODELS.get(provider, llm_cfg.resolved_model),
            temperature=0.2 if prefix == "JUDGE" else 0.4,
            max_tokens=2400,
        )

    data_dir_raw = env.get("DATA_DIR") or "data"
    data_dir = Path(data_dir_raw)
    if not data_dir.is_absolute():
        data_dir = BACKEND_ROOT / data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        llm=llm_cfg,
        simulator=_load_role("SIMULATOR"),
        judge=_load_role("JUDGE"),
        data_dir=data_dir,
        app_host=env.get("APP_HOST") or "127.0.0.1",
        app_port=int(env.get("APP_PORT") or 8000),
        log_level=env.get("LOG_LEVEL") or "INFO",
    )


class RuntimeConfigManager:
    """Thread/async-safe runtime config store with optional .env persistence."""

    def __init__(self) -> None:
        self._config: AppConfig = load_app_config()

    @property
    def config(self) -> AppConfig:
        return self._config

    def reload(self) -> AppConfig:
        self._config = load_app_config()
        return self._config

    def public_summary(self) -> dict:
        def _fmt(ep: EndpointConfig | None, fallback: EndpointConfig | None = None) -> dict:
            if ep is None:
                return {
                    "inherited": True,
                    "provider": fallback.provider if fallback else "mock",
                    "base_url": fallback.resolved_base_url if fallback else "",
                    "model": fallback.resolved_model if fallback else "",
                    "api_key_masked": _mask_secret(fallback.api_key) if fallback else "",
                    "is_live": fallback.is_live if fallback else False,
                }
            return {
                "inherited": False,
                "provider": ep.provider,
                "base_url": ep.resolved_base_url,
                "model": ep.resolved_model,
                "fast_model": ep.fast_model,
                "api_key_masked": _mask_secret(ep.api_key),
                "has_api_key": bool(ep.api_key),
                "temperature": ep.temperature,
                "max_tokens": ep.max_tokens,
                "is_live": ep.is_live,
            }

        return {
            "llm": _fmt(self._config.llm),
            "simulator": _fmt(self._config.simulator, self._config.llm),
            "judge": _fmt(self._config.judge, self._config.llm),
            "providers": list(PROVIDER_DEFAULT_URLS.keys()),
            "provider_defaults": {
                p: {"base_url": PROVIDER_DEFAULT_URLS[p], "model": PROVIDER_DEFAULT_MODELS[p]}
                for p in PROVIDER_DEFAULT_URLS
            },
        }

    def update(
        self,
        *,
        provider: ProviderName | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fast_model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        simulator: dict | None = None,
        judge: dict | None = None,
        persist_env: bool = False,
    ) -> AppConfig:
        cur = self._config.llm
        next_provider = provider or cur.provider
        next_key = cur.api_key if (api_key is None or api_key == "") else api_key
        next_url = cur.base_url if base_url is None else base_url
        next_model = model or (
            PROVIDER_DEFAULT_MODELS[next_provider]
            if provider and provider != cur.provider and not model
            else cur.model
        )
        next_fast = cur.fast_model if fast_model is None else fast_model.strip()
        self._config.llm = EndpointConfig(
            provider=next_provider,
            api_key=next_key,
            base_url=next_url,
            model=next_model,
            fast_model=next_fast,
            temperature=cur.temperature if temperature is None else temperature,
            max_tokens=cur.max_tokens if max_tokens is None else max_tokens,
        )

        if simulator is not None:
            if simulator.get("inherit"):
                self._config.simulator = None
            else:
                prev = self._config.simulator
                sp = simulator.get("provider") or (prev.provider if prev else self._config.llm.provider)
                sk = simulator.get("api_key") or (prev.api_key if prev else self._config.llm.api_key)
                self._config.simulator = EndpointConfig(
                    provider=sp,
                    api_key=sk,
                    base_url=simulator.get("base_url", prev.base_url if prev else ""),
                    model=simulator.get("model") or PROVIDER_DEFAULT_MODELS.get(sp, self._config.llm.resolved_model),
                    temperature=0.4,
                    max_tokens=2000,
                )

        if judge is not None:
            if judge.get("inherit"):
                self._config.judge = None
            else:
                prev = self._config.judge
                jp = judge.get("provider") or (prev.provider if prev else self._config.llm.provider)
                jk = judge.get("api_key") or (prev.api_key if prev else self._config.llm.api_key)
                self._config.judge = EndpointConfig(
                    provider=jp,
                    api_key=jk,
                    base_url=judge.get("base_url", prev.base_url if prev else ""),
                    model=judge.get("model") or PROVIDER_DEFAULT_MODELS.get(jp, self._config.llm.resolved_model),
                    temperature=0.1,
                    max_tokens=2400,
                )

        if persist_env:
            if not ENV_PATH.exists():
                ENV_PATH.write_text("", encoding="utf-8")
            set_key(str(ENV_PATH), "LLM_PROVIDER", self._config.llm.provider)
            if self._config.llm.api_key:
                set_key(str(ENV_PATH), "LLM_API_KEY", self._config.llm.api_key)
            set_key(str(ENV_PATH), "LLM_BASE_URL", self._config.llm.base_url)
            set_key(str(ENV_PATH), "LLM_MODEL", self._config.llm.model)
            set_key(str(ENV_PATH), "LLM_TEMPERATURE", str(self._config.llm.temperature))
            set_key(str(ENV_PATH), "LLM_MAX_TOKENS", str(self._config.llm.max_tokens))

            if self._config.simulator:
                set_key(str(ENV_PATH), "SIMULATOR_PROVIDER", self._config.simulator.provider)
                set_key(str(ENV_PATH), "SIMULATOR_MODEL", self._config.simulator.model)
                if self._config.simulator.base_url:
                    set_key(str(ENV_PATH), "SIMULATOR_BASE_URL", self._config.simulator.base_url)
            if self._config.judge:
                set_key(str(ENV_PATH), "JUDGE_PROVIDER", self._config.judge.provider)
                set_key(str(ENV_PATH), "JUDGE_MODEL", self._config.judge.model)
                if self._config.judge.base_url:
                    set_key(str(ENV_PATH), "JUDGE_BASE_URL", self._config.judge.base_url)

        return self._config


config_manager = RuntimeConfigManager()
