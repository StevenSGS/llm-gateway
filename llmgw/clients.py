"""Launchers for the two clients that speak something other than OpenAI.

Both are thin: compute the environment the client needs, then exec it. The
proxy URL and token come from the configuration, the model from `--model` or
`models.default`. Nothing about a specific model is baked in, and a missing
client binary is reported as such instead of being replaced by a shell that
fails with "command not found".
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys

CLAUDE_MODEL_VARS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
)


def claude_env(config, model=None, base_url=None):
    """Environment for Claude Code pointed at the Anthropic face of the proxy."""
    model = model or config.models.default
    url = (base_url or config.proxy.base_url).rstrip("/")
    env = {
        "ANTHROPIC_BASE_URL": url,
        # Claude Code reads either a token or a key; a dummy token is what keeps
        # it from falling back to an interactive login.
        "ANTHROPIC_AUTH_TOKEN": config.proxy.token,
        # The proxy reports the real context window, and Claude Code refuses
        # models it does not know unless this is set.
        "CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT": "1",
    }
    for name in CLAUDE_MODEL_VARS:
        env[name] = model
    env.pop("ANTHROPIC_API_KEY", None)
    return env


def claude_argv(executable, config, args, model=None, base_url=None):
    model = model or config.models.default
    url = (base_url or config.proxy.base_url).rstrip("/")
    return [executable, "--settings", _claude_settings(url, config.proxy.token, model)] + list(args)


def _claude_settings(url, token, model):
    """Inline JSON so nothing is written to the user's Claude config."""
    import json
    return json.dumps({
        "env": {
            "ANTHROPIC_BASE_URL": url,
            "ANTHROPIC_AUTH_TOKEN": token,
            "ANTHROPIC_MODEL": model,
        }
    }, separators=(",", ":"))


def codex_env(config, model=None, base_url=None):
    """Environment for Codex, which reads providers from its own TOML."""
    url = (base_url or config.proxy.base_url).rstrip("/")
    return {
        "OPENAI_BASE_URL": url + "/v1",
        "OPENAI_API_KEY": config.proxy.token,
        "LLMGW_BASE_URL": url,
        "LLMGW_MODEL": model or config.models.default,
    }


def codex_argv(executable, config, args, model=None, base_url=None):
    """Codex takes overrides as -c key=value, so no file is touched."""
    model = model or config.models.default
    url = (base_url or config.proxy.base_url).rstrip("/")
    overrides = [
        "model=%s" % _toml_string(model),
        'model_provider="llm-gateway"',
        'model_providers.llm-gateway.name="llm-gateway"',
        "model_providers.llm-gateway.base_url=%s" % _toml_string(url + "/v1"),
        'model_providers.llm-gateway.wire_api="responses"',
        'model_providers.llm-gateway.env_key="LLMGW_API_KEY"',
    ]
    argv = [executable]
    for item in overrides:
        argv.extend(["-c", item])
    return argv + list(args)


def _toml_string(value):
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return '"%s"' % escaped


def exports(env):
    """`export K=V` lines, for `--print-env` and for eval in a shell."""
    lines = []
    for key in sorted(env):
        lines.append("export %s=%s" % (key, shlex.quote(env[key])))
    return "\n".join(lines)


class Missing(Exception):
    """The client executable is not installed."""


def locate(kind, config):
    name = config.clients.claude if kind == "claude" else config.clients.codex
    path = shutil.which(name)
    if not path:
        raise Missing(
            "%s not found on PATH (looked for %r); install it or set clients.%s "
            "in the configuration" % (kind, name, kind)
        )
    return path


def build(kind, config, args, model=None, base_url=None):
    """Return (argv, env) for a client invocation."""
    if kind == "claude":
        env = claude_env(config, model, base_url)
        argv = claude_argv(locate("claude", config), config, args, model, base_url)
        # The settings JSON carries the same values, but ANTHROPIC_* in the real
        # environment wins over an inline settings file.
        return argv, env
    if kind == "codex":
        env = codex_env(config, model, base_url)
        env["LLMGW_API_KEY"] = config.proxy.token
        argv = codex_argv(locate("codex", config), config, args, model, base_url)
        return argv, env
    raise ValueError("unknown client: %s" % kind)


def run(kind, config, args, model=None, base_url=None, dry_run=False,
        print_env=False):
    """Exec the client, or describe what would run. Returns an exit code."""
    if print_env:
        env = claude_env(config, model, base_url) if kind == "claude" \
            else codex_env(config, model, base_url)
        sys.stdout.write(exports(env) + "\n")
        return 0
    try:
        argv, env = build(kind, config, args, model, base_url)
    except Missing as error:
        sys.stderr.write("llm-gateway: %s\n" % error)
        return 4
    if dry_run:
        for key in sorted(env):
            sys.stdout.write("%s=%s\n" % (key, shlex.quote(env[key])))
        sys.stdout.write("exec %s\n" % " ".join(shlex.quote(part) for part in argv))
        return 0
    os.environ.update(env)
    try:
        os.execv(argv[0], argv)
    except OSError as error:
        sys.stderr.write("llm-gateway: cannot run %s: %s\n" % (argv[0], error.strerror))
        return 4
    return 0
