"""Command line entry point.

Exit codes are part of the contract and documented in both READMEs:

  0  success
  1  runtime failure (backend unreachable, another instance already serving)
  2  usage or configuration error
  3  port already in use
  4  client binary not found
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__, catalog, clients, config as cfg
from .backend import Backend, BackendError
from .proxy import Proxy, acquire_lock

PROGRAM = "llm-gateway"
COMMANDS = ("serve", "status", "models", "stop", "config", "selftest", "claude", "codex")


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="One loopback endpoint for OpenAI, Codex and Claude Code clients.",
        epilog="Exit codes: 0 ok, 1 runtime failure, 2 usage or config error, "
               "3 port in use, 4 client not found.",
    )
    parser.add_argument("--version", "-V", action="version",
                        version="%s %s" % (PROGRAM, __version__))
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def common(name, help_text):
        node = sub.add_parser(name, help=help_text)
        node.add_argument("-c", "--config", metavar="FILE", help="configuration file to read")
        node.add_argument("--json", action="store_true", help="machine readable output")
        return node

    serve = common("serve", "run the proxy in the foreground")
    serve.add_argument("--host", help="loopback address to bind")
    serve.add_argument("--port", type=int, help="port to bind")
    serve.add_argument("--backend-url", metavar="URL",
                       help="OpenAI-compatible backend base URL")
    serve.add_argument("--model", metavar="NAME", help="default model name")

    common("status", "report proxy and backend state")
    common("models", "list the models the proxy advertises")
    common("stop", "unload or stop the backend")
    common("selftest", "check binding, configuration and backend reachability")

    conf = common("config", "show, create or locate the configuration")
    conf.add_argument("--init", action="store_true", help="write an example configuration")
    conf.add_argument("--force", action="store_true", help="overwrite an existing file")
    conf.add_argument("--path", action="store_true", help="print the configuration path")

    for name in ("claude", "codex"):
        node = sub.add_parser(
            name, help="run %s against the proxy" % name,
            add_help=False,
            usage="%%(prog)s [--model M] [--url URL] [--print-env|--dry-run] [--] ARGS",
            description="The proxy environment is computed from the configuration and "
                        "the client is exec'd. Anything after -- is passed through.")
        node.add_argument("-c", "--config", metavar="FILE")
        node.add_argument("--model", metavar="NAME", help="model to request")
        node.add_argument("--url", metavar="URL", help="proxy base URL")
        node.add_argument("--print-env", action="store_true",
                          help="print the environment and exit, do not exec")
        node.add_argument("--dry-run", action="store_true",
                          help="print environment and command, do not exec")
        node.add_argument("-h", "--help", action="store_true", help="this message")
    return parser


LAUNCHER_VALUES = {"--model": "model", "--url": "url", "-c": "config", "--config": "config"}
LAUNCHER_SWITCHES = {"--print-env": "print_env", "--dry-run": "dry_run",
                     "-h": "help", "--help": "help"}


def split_launcher(argv):
    """Own flags first, then everything else goes to the client untouched.

    argparse cannot express this: a pass-through argument may be an option the
    launcher does not know (`-p`, `--resume`), and REMAINDER only starts at the
    first positional. Scanning stops at `--` or at the first unknown token.
    """
    flags = {"model": None, "url": None, "print_env": False, "dry_run": False,
             "help": False, "config": None}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return flags, argv[index + 1:]
        name, _, inline = token.partition("=")
        if name in LAUNCHER_VALUES and name.startswith("--") and inline:
            flags[LAUNCHER_VALUES[name]] = inline
            index += 1
            continue
        if token in LAUNCHER_VALUES and index + 1 < len(argv):
            flags[LAUNCHER_VALUES[token]] = argv[index + 1]
            index += 2
            continue
        if token in LAUNCHER_SWITCHES:
            flags[LAUNCHER_SWITCHES[token]] = True
            index += 1
            continue
        return flags, argv[index:]
    return flags, []


def cmd_serve(config):
    lock = acquire_lock(cfg.state_dir())
    if lock is None:
        sys.stderr.write("%s: another instance is already serving on %s\n"
                         % (PROGRAM, config.proxy.base_url))
        return 1
    proxy = Proxy(config)
    try:
        asyncio.run(proxy.serve())
    except OSError as error:
        sys.stderr.write("%s: cannot bind %s:%d: %s\n"
                         % (PROGRAM, config.proxy.host, config.proxy.port, error.strerror))
        return 3
    except KeyboardInterrupt:
        pass
    finally:
        lock.close()
    return 0


def cmd_status(config, as_json=False):
    backend = Backend(config.backend.url, config.backend.api_key, 2.0)
    reachable = backend.health(config.backend.health_path, 1.5)
    try:
        state = json.loads((cfg.state_dir() / "state.json").read_text())
    except (OSError, ValueError):
        state = None
    info = {
        "proxy": config.proxy.base_url,
        "backend": config.backend.url,
        "backend_managed": bool(config.backend.command),
        "backend_reachable": reachable,
        "config": str(config.path) if config.path else None,
        "state": state,
    }
    if as_json:
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
        return 0
    sys.stdout.write("proxy    %s\n" % info["proxy"])
    sys.stdout.write("backend  %s (%s)\n"
                     % (info["backend"], "reachable" if reachable else "unreachable"))
    sys.stdout.write("managed  %s\n" % ("yes" if info["backend_managed"] else "no"))
    if state:
        sys.stdout.write("state    %s\n" % state.get("state", "unknown"))
        if state.get("pid"):
            sys.stdout.write("pid      %s\n" % state["pid"])
    return 0


def cmd_models(config, as_json=False):
    backend = Backend(config.backend.url, config.backend.api_key, 3.0)
    try:
        upstream = backend.models().get("data", [])
    except (BackendError, ValueError):
        upstream = []
    listing = catalog.listing(config, upstream)
    if as_json:
        sys.stdout.write(json.dumps(listing, indent=2) + "\n")
        return 0
    for entry in listing["data"]:
        sys.stdout.write(entry["id"] + "\n")
    return 0


def cmd_stop(config):
    backend = Backend(config.backend.url, config.backend.api_key, 5.0)
    try:
        pid = json.loads((cfg.state_dir() / "state.json").read_text()).get("pid")
    except (OSError, ValueError):
        pid = None
    unloaded = backend.unload()
    if pid and not unloaded:
        try:
            os.kill(int(pid), 15)
        except OSError:
            pid = None
    if unloaded or pid:
        sys.stdout.write("stopped\n")
    else:
        sys.stdout.write("nothing to stop\n")
    return 0


def cmd_config(config_path, args):
    path = Path(config_path).expanduser() if config_path else cfg.default_config_path()
    if args["path"]:
        sys.stdout.write(str(path) + "\n")
        return 0
    if args["init"]:
        created = cfg.write_example(path, args["force"])
        sys.stdout.write(("wrote %s\n" if created else "kept %s (--force overwrites)\n") % path)
        return 0
    config = cfg.load(path)
    data = {
        "path": str(config.path) if config.path else str(path),
        "proxy": {"host": config.proxy.host, "port": config.proxy.port},
        "backend": {"url": config.backend.url,
                    "managed": bool(config.backend.command),
                    "idle_seconds": config.backend.idle_seconds},
        "models": {"default": config.models.default, "map": config.models.map},
    }
    sys.stdout.write(json.dumps(data, indent=2) + "\n")
    return 0


def cmd_selftest(config):
    ok = True
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((config.proxy.host, config.proxy.port))
        sys.stdout.write("bind %s:%d ok\n" % (config.proxy.host, config.proxy.port))
    except OSError as error:
        sys.stdout.write("bind %s:%d failed: %s\n"
                         % (config.proxy.host, config.proxy.port, error.strerror))
        ok = False
    finally:
        probe.close()
    backend = Backend(config.backend.url, config.backend.api_key, 2.0)
    reachable = backend.health(config.backend.health_path, 1.5)
    sys.stdout.write("backend %s %s\n"
                     % (config.backend.url, "reachable" if reachable else "unreachable"))
    if config.backend.command:
        sys.stdout.write("command %s\n" % " ".join(config.backend.command))
    sys.stdout.write("config %s\n" % (config.path or "defaults"))
    return 0 if ok else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        build_parser().print_help(sys.stderr)
        return 2

    command = next((token for token in argv if token in COMMANDS), None)
    if command is None:
        if any(token in ("--version", "-V") for token in argv):
            sys.stdout.write("%s %s\n" % (PROGRAM, __version__))
            return 0
        if any(token in ("--help", "-h") for token in argv):
            build_parser().print_help(sys.stdout)
            return 0
        sys.stderr.write("%s: unknown command; see --help\n" % PROGRAM)
        return 2

    position = argv.index(command)
    head, tail = argv[:position], argv[position + 1:]

    if command in ("claude", "codex"):
        flags, rest = split_launcher(head + tail)
        config_path = flags["config"]
    else:
        try:
            parsed = build_parser().parse_args(argv)
        except SystemExit as exit_signal:
            return int(exit_signal.code or 0)
        config_path = parsed.config
        parsed_values = vars(parsed)

    try:
        config = cfg.load(config_path)
        if command == "serve":
            config = config.with_overrides(
                port=parsed_values.get("port"),
                backend_url=parsed_values.get("backend_url"),
                model=parsed_values.get("model"))
            if parsed_values.get("host"):
                config = replace(
                    config,
                    proxy=replace(config.proxy, host=parsed_values["host"]))
                config.validate()
            return cmd_serve(config)
        if command == "status":
            return cmd_status(config, parsed_values.get("json", False))
        if command == "models":
            return cmd_models(config, parsed_values.get("json", False))
        if command == "stop":
            return cmd_stop(config)
        if command == "config":
            return cmd_config(config_path, parsed_values)
        if command == "selftest":
            return cmd_selftest(config)
        if flags["help"]:
            build_parser().parse_args([command, "--help"])
            return 0
        return clients.run(
            command, config, rest,
            model=flags["model"], base_url=flags["url"],
            dry_run=flags["dry_run"], print_env=flags["print_env"])
    except cfg.ConfigError as error:
        sys.stderr.write("%s: %s\n" % (PROGRAM, error))
        return 2
    except BackendError as error:
        sys.stderr.write("%s: %s\n" % (PROGRAM, error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
