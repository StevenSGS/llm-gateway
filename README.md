# llm-gateway

[![CI](https://github.com/StevenSGS/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/StevenSGS/llm-gateway/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**Español** · [English](README.en.md)

Un endpoint de loopback para clientes OpenAI, Codex y Claude Code contra un servidor de modelos local.

`llm-gateway` traduce los protocolos de los tres clientes al de un backend OpenAI-compatible, arranca ese backend con la primera petición y lo descarga tras un periodo de inactividad. Sin dependencias fuera de la biblioteca estándar.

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

![Los tres protocolos contra un backend real](docs/screenshots/01-protocols.png)

## Por qué existe

Tres clientes que hablan tres protocolos distintos y un solo servidor local que habla uno:

| Cliente | Envía | El gateway traduce a |
|---|---|---|
| Cliente OpenAI | `POST /v1/chat/completions` | passthrough |
| Codex | `POST /v1/responses` | Chat Completions |
| Claude Code | `POST /v1/messages` | Chat Completions |

Sin la capa de traducción hay dos salidas, ninguna buena: renunciar a los clientes que no hablan el protocolo propio, o mantener tres servidores y tres puertos. El gateway concentra la traducción en un proceso, con un solo puerto y un solo ciclo de vida del modelo.

Los traductores resuelven además dos fallos concretos que aparecen con clientes reales:

- Un mensaje `system` que llega después del primer turno de usuario. El traductor lo reordena al principio, que es lo único que acepta el backend.
- Bloques `tool_use`, `tool_result` y `thinking` de la API de Anthropic, que el formato OpenAI no tiene. Se convierten a `tool_calls` y texto, en ambas direcciones.

## Instalación

Requiere Python 3.11 o superior. Sin dependencias externas.

```sh
git clone https://github.com/StevenSGS/llm-gateway.git
cd llm-gateway
./install.sh
```

Instala en `~/.local/bin/llm-gateway` y `~/.local/lib/llm-gateway/`. Acepta `--prefix` y `--uninstall`.

Alternativa con `pipx` o `uv`:

```sh
pipx install .
```

## Uso

```sh
llm-gateway config --init          # crear configuración de ejemplo
llm-gateway selftest               # comprobar bind, config y backend
llm-gateway serve                  # proxy en primer plano
llm-gateway status                 # estado del proxy y del backend
llm-gateway status --json
llm-gateway models                 # ids anunciados en /v1/models
llm-gateway stop                   # descargar el backend
llm-gateway claude --model M -- -p "pregunta"
llm-gateway codex  --model M
```

`claude` y `codex` exportan el entorno que cada cliente espera (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `CODEX_HOME`, etc.) y lanzan el binario. No se necesita ninguna cuenta de Anthropic ni de OpenAI.

## Configuración

En `~/.config/llm-gateway/config.toml`. Todas las claves tienen un valor por defecto funcional.

| Sección | Clave | Efecto |
|---|---|---|
| `proxy` | `host`, `port` | Dónde escucha. Loopback por defecto |
| `proxy` | `token`, `require_token` | Credencial que reciben los clientes |
| `backend` | `url` | Servidor OpenAI-compatible |
| `backend` | `command` | Comando para arrancarlo. Vacío si se gestiona aparte |
| `backend` | `idle_seconds` | Inactividad tras la cual se detiene |
| `models` | `default` | Modelo cuando el cliente no pide ninguno |
| `models` | `map` | Alias del cliente → id del backend |
| `models` | `catalog` | Ids de `/v1/models`. Vacío usa los del backend |
| `models` | `strict` | Rechazar modelos fuera del catálogo |
| `clients` | `claude`, `codex` | Binario a lanzar |

Cualquier backend OpenAI-compatible sirve: llama.cpp, vLLM, Ollama o LM Studio. El único cambio es `backend.url`.

## Ciclo de vida del backend

Con `backend.command` definido, la primera petición arranca el proceso y un watchdog lo detiene tras `idle_seconds` sin tráfico. Un lock de fichero impide que dos instancias levanten dos backends sobre el mismo puerto.

Con `command` vacío el gateway solo comprueba que el backend responde, sin gestionarlo.

## Tests

```sh
python3 -m unittest discover -s tests -v
bats tests/*.bats
```

![93 pruebas unitarias y 12 de CLI](docs/screenshots/02-tests.png)

Los traductores se prueban sin red y sin GPU, porque son lógica pura. El proxy se prueba contra un servidor OpenAI-compatible falso levantado en un hilo, de modo que el cableado queda cubierto sin depender de un modelo real. La suite incluye regresiones de tres fallos que llegaron a producción: un atributo de configuración leído en el nivel equivocado, un método en `bytes` entregado a `http.client`, y un `Content-Length` fijo a cero que descartaba el cuerpo de toda respuesta.

## Compatibilidad

Requiere `python3` 3.11 o superior.

| Plataforma | Estado |
|---|---|
| Linux | Sí |
| macOS | Sí |
| FreeBSD | Sí |
| Windows | Sí, con Python nativo o WSL |
| Termux | Sí |

## Licencia

MIT — ver [LICENSE](LICENSE).
