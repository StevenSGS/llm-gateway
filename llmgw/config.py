"""TOML configuration: defaults, file, environment overrides, validation.

Precedence is file, then environment, then command line flags. Unknown keys are
rejected instead of ignored, because a silently ignored typo in a port or a model
map is the kind of failure that only shows up as a confusing timeout later.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

APP = "llm-gateway"

KNOWN = {
    "proxy": {"host", "port", "token", "require_token"},
    "backend": {"url", "health_path", "api_key", "command", "start_timeout",
                "idle_seconds", "request_timeout"},
    "models": {"default", "map", "catalog", "strict"},
    "clients": {"claude", "codex"},
}


class ConfigError(Exception):
    """Configuration missing, unreadable or invalid."""


@dataclass(frozen=True)
class ProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8077
    token: str = APP
    require_token: bool = False

    @property
    def base_url(self) -> str:
        return "http://%s:%d" % (self.host, self.port)


@dataclass(frozen=True)
class BackendConfig:
    url: str = "http://127.0.0.1:8080/v1"
    health_path: str = "/health"
    api_key: str = ""
    command: tuple[str, ...] = ()
    start_timeout: float = 120.0
    idle_seconds: float = 300.0
    request_timeout: float = 1800.0


@dataclass(frozen=True)
class ModelsConfig:
    default: str = "local-model"
    map: dict[str, str] = field(default_factory=dict)
    catalog: tuple[str, ...] = ()
    strict: bool = False


@dataclass(frozen=True)
class ClientsConfig:
    claude: str = "claude"
    codex: str = "codex"


@dataclass(frozen=True)
class Config:
    path: Path | None = None
    proxy: ProxyConfig = ProxyConfig()
    backend: BackendConfig = BackendConfig()
    models: ModelsConfig = ModelsConfig()
    clients: ClientsConfig = ClientsConfig()

    def with_overrides(self, env=None, **flags) -> "Config":
        env = os.environ if env is None else env
        proxy, backend, models = self.proxy, self.backend, self.models

        port = env.get("LLMGW_PORT")
        host = env.get("LLMGW_HOST")
        token = env.get("LLMGW_TOKEN")
        if port:
            proxy = replace(proxy, port=_int(port, "LLMGW_PORT"))
        if host:
            proxy = replace(proxy, host=host)
        if token:
            proxy = replace(proxy, token=token)

        url = env.get("LLMGW_BACKEND_URL")
        if url:
            backend = replace(backend, url=url)

        model = env.get("LLMGW_MODEL")
        if model:
            models = replace(models, default=model)

        if flags.get("port") is not None:
            proxy = replace(proxy, port=flags["port"])
        if flags.get("backend_url"):
            backend = replace(backend, url=flags["backend_url"])
        if flags.get("model"):
            models = replace(models, default=flags["model"])
        return replace(self, proxy=proxy, backend=backend, models=models)

    def validate(self) -> "Config":
        if not self.proxy.host:
            raise ConfigError("proxy.host must not be empty")
        if not 1 <= self.proxy.port <= 65535:
            raise ConfigError("proxy.port must be between 1 and 65535")
        if not self.backend.url.startswith(("http://", "https://")):
            raise ConfigError("backend.url must start with http:// or https://")
        if self.backend.idle_seconds < 0:
            raise ConfigError("backend.idle_seconds must not be negative")
        if self.backend.start_timeout <= 0:
            raise ConfigError("backend.start_timeout must be positive")
        if not self.models.default:
            raise ConfigError("models.default must not be empty")
        loopback = ("127.0.0.1", "::1", "localhost")
        if self.proxy.host not in loopback and os.environ.get("LLMGW_ALLOW_PUBLIC") != "1":
            raise ConfigError(
                "proxy.host must be loopback (%s); LLMGW_ALLOW_PUBLIC=1 overrides"
                % ", ".join(loopback))
        return self


def default_config_path() -> Path:
    explicit = os.environ.get("LLMGW_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP / "config.toml"


def state_dir() -> Path:
    explicit = os.environ.get("LLMGW_STATE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / APP


def runtime_dir() -> Path:
    explicit = os.environ.get("LLMGW_RUNTIME_DIR")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base:
        return Path(base) / APP
    return state_dir() / "run"


def _int(value, name):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError("%s must be an integer" % name) from None


def _float(value, name):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError("%s must be a number" % name) from None


def _table(data, name):
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError("[%s] must be a table" % name)
    unknown = set(value) - KNOWN[name]
    if unknown:
        raise ConfigError("[%s] has unknown keys: %s" % (name, ", ".join(sorted(unknown))))
    return value


def _string(table, key, default, section):
    value = table.get(key, default)
    if not isinstance(value, str):
        raise ConfigError("%s.%s must be a string" % (section, key))
    return value


def _bool(table, key, default, section):
    value = table.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError("%s.%s must be true or false" % (section, key))
    return value


def from_mapping(data, path=None) -> Config:
    if not isinstance(data, dict):
        raise ConfigError("the configuration must be a TOML table")

    unknown = set(data) - set(KNOWN)
    if unknown:
        raise ConfigError("unknown sections: %s" % ", ".join(sorted(unknown)))

    proxy_t = _table(data, "proxy")
    backend_t = _table(data, "backend")
    models_t = _table(data, "models")
    clients_t = _table(data, "clients")

    command = backend_t.get("command", [])
    if isinstance(command, str):
        command = command.split()
    if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
        raise ConfigError("backend.command must be a list of strings")

    mapping = models_t.get("map", {})
    if not isinstance(mapping, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
    ):
        raise ConfigError("models.map must map names to model ids")

    catalog = models_t.get("catalog", [])
    if not isinstance(catalog, list) or not all(isinstance(x, str) for x in catalog):
        raise ConfigError("models.catalog must be a list of model ids")

    config = Config(
        path=path,
        proxy=ProxyConfig(
            host=_string(proxy_t, "host", ProxyConfig.host, "proxy"),
            port=_int(proxy_t.get("port", ProxyConfig.port), "proxy.port"),
            token=_string(proxy_t, "token", ProxyConfig.token, "proxy"),
            require_token=_bool(proxy_t, "require_token", ProxyConfig.require_token, "proxy"),
        ),
        backend=BackendConfig(
            url=_string(backend_t, "url", BackendConfig.url, "backend").rstrip("/"),
            health_path=_string(backend_t, "health_path", BackendConfig.health_path, "backend"),
            api_key=_string(backend_t, "api_key", BackendConfig.api_key, "backend"),
            command=tuple(command),
            start_timeout=_float(
                backend_t.get("start_timeout", BackendConfig.start_timeout), "backend.start_timeout"
            ),
            idle_seconds=_float(
                backend_t.get("idle_seconds", BackendConfig.idle_seconds), "backend.idle_seconds"
            ),
            request_timeout=_float(
                backend_t.get("request_timeout", BackendConfig.request_timeout),
                "backend.request_timeout",
            ),
        ),
        models=ModelsConfig(
            default=_string(models_t, "default", ModelsConfig.default, "models"),
            map=dict(mapping),
            catalog=tuple(catalog),
            strict=_bool(models_t, "strict", ModelsConfig.strict, "models"),
        ),
        clients=ClientsConfig(
            claude=_string(clients_t, "claude", ClientsConfig.claude, "clients"),
            codex=_string(clients_t, "codex", ClientsConfig.codex, "clients"),
        ),
    )
    return config.validate()


def load(path=None) -> Config:
    target = Path(path).expanduser() if path else default_config_path()
    if not target.exists():
        return from_mapping({})
    try:
        with open(target, "rb") as handle:
            data = tomllib.load(handle)
    except OSError as error:
        raise ConfigError("cannot read %s: %s" % (target, error.strerror)) from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError("%s is not valid TOML: %s" % (target, error)) from None
    return from_mapping(data, target)


EXAMPLE = """\
# llm-gateway configuration. Everything here has a working default.

[proxy]
host = "127.0.0.1"
port = 8077
# Value handed to the clients as their API key. The proxy does not check it
# unless require_token is enabled, because the socket is loopback only.
token = "llm-gateway"
require_token = false

[backend]
# Any OpenAI-compatible server: llama.cpp, vLLM, Ollama, LM Studio.
url = "http://127.0.0.1:8080/v1"
health_path = "/health"
api_key = ""
# Started on the first request and stopped after idle_seconds without traffic.
# Empty list means the backend is managed elsewhere and only probed.
command = []
start_timeout = 120
idle_seconds = 300

[models]
default = "local-model"
# Names the clients ask for mapped to the ids the backend exposes.
map = { "local-model" = "local-model" }
# Ids advertised by /v1/models. Empty means "whatever the backend lists".
catalog = []
strict = false

[clients]
claude = "claude"
codex = "codex"
"""


def write_example(path, force=False) -> bool:
    target = Path(path).expanduser()
    if target.exists() and not force:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(EXAMPLE, encoding="utf-8")
    return True
