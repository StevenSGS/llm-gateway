# llm-gateway

[![CI](https://github.com/StevenSGS/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/StevenSGS/llm-gateway/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

[Español](README.md) · **English**

One loopback endpoint for OpenAI, Codex and Claude Code clients talking to a local model server.

`llm-gateway` translates the protocols of all three clients into the one an
OpenAI-compatible backend speaks, starts that backend on the first request and
unloads it after an idle period. No dependencies outside the standard library.

```console
$ llm-gateway selftest
bind 127.0.0.1:8077 ok
backend http://127.0.0.1:8080/v1 reachable
config ~/.config/llm-gateway/config.toml

$ llm-gateway models
local-model
local-model-codex

$ llm-gateway claude --model local-model
```

![The three protocols against a real backend](docs/screenshots/01-protocols.png)

## Why it exists

Three clients speaking three different protocols, and one local server speaking
one:

| Client | Sends | The gateway translates to |
|---|---|---|
| OpenAI client | `POST /v1/chat/completions` | passthrough |
| Codex | `POST /v1/responses` | Chat Completions |
| Claude Code | `POST /v1/messages` | Chat Completions |

Without the translation layer there are two options, both poor: give up the
clients that do not speak the native protocol, or run three servers on three
ports. The gateway concentrates translation in one process, with one port and
one model lifecycle.

The translators also fix two concrete failures that appear with real clients:

- A `system` message arriving after the first user turn. The translator moves it
  back to the front, which is the only placement the backend accepts.
- `tool_use`, `tool_result` and `thinking` blocks from the Anthropic API, which
  the OpenAI format does not have. They become `tool_calls` and text, in both
  directions.

## Install

Requires Python 3.11 or newer. No external dependencies.

```sh
git clone https://github.com/StevenSGS/llm-gateway.git
cd llm-gateway
./install.sh
```

Installs to `~/.local/bin/llm-gateway` and `~/.local/lib/llm-gateway/`. Accepts
`--prefix` and `--uninstall`.

Alternative with `pipx` or `uv`:

```sh
pipx install .
```

## Usage

```sh
llm-gateway config --init          # write an example configuration
llm-gateway selftest               # check bind, config and backend
llm-gateway serve                  # proxy in the foreground
llm-gateway status                 # proxy and backend state
llm-gateway status --json
llm-gateway models                 # ids advertised on /v1/models
llm-gateway stop                   # unload the backend
llm-gateway claude --model M -- -p "question"
llm-gateway codex  --model M
```

`claude` and `codex` export the environment each client expects
(`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `CODEX_HOME`, and so on) and exec
the binary. No Anthropic or OpenAI account is involved.

## Configuration

In `~/.config/llm-gateway/config.toml`. Every key has a working default.

| Section | Key | Effect |
|---|---|---|
| `proxy` | `host`, `port` | Where it listens. Loopback by default |
| `proxy` | `token`, `require_token` | Credential handed to the clients |
| `backend` | `url` | OpenAI-compatible server |
| `backend` | `command` | Command to start it. Empty when managed elsewhere |
| `backend` | `idle_seconds` | Idle time before it is stopped |
| `models` | `default` | Model used when the client asks for none |
| `models` | `map` | Client alias → backend id |
| `models` | `catalog` | Ids on `/v1/models`. Empty means the backend's own |
| `models` | `strict` | Reject models outside the catalog |
| `clients` | `claude`, `codex` | Binary to launch |

Any OpenAI-compatible backend works: llama.cpp, vLLM, Ollama or LM Studio. The
only change is `backend.url`.

## Backend lifecycle

With `backend.command` set, the first request starts the process and a watchdog
stops it after `idle_seconds` without traffic. A file lock prevents two
instances from starting two backends on the same port.

With an empty `command` the gateway only checks that the backend answers, without
managing it.

## Tests

```sh
python3 -m unittest discover -s tests -v
bats tests/*.bats
```

![93 unit tests and 12 CLI tests](docs/screenshots/02-tests.png)

The translators are tested without network or GPU, because they are pure logic.
The proxy is tested against a fake OpenAI-compatible server running on a thread,
so the wiring is covered without a real model. The suite carries regressions for
three failures that reached production: a config attribute read from the wrong
level, a `bytes` method handed to `http.client`, and a fixed `Content-Length` of
zero that dropped every response body.

## Compatibility

Requires `python3` 3.11 or newer.

| Platform | Status |
|---|---|
| Linux | Yes |
| macOS | Yes |
| FreeBSD | Yes |
| Windows | Yes, with native Python or WSL |
| Termux | Yes |

## License

MIT — see [LICENSE](LICENSE).
