"""Client launcher tests. A fake executable on PATH stands in for the client."""

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llmgw import clients, config as cfg


def fake_binary(directory, name, exit_code=0):
    """A stub that records its argv and environment to files, then exits."""
    path = Path(directory) / name
    path.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$@" > "$STUB_OUT.argv"\n'
        'env > "$STUB_OUT.env"\n'
        "exit " + str(exit_code) + "\n",
        encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class ClaudeEnvTest(unittest.TestCase):
    def setUp(self):
        self.config = cfg.from_mapping({"models": {"default": "base-model"},
                                        "proxy": {"port": 9101, "token": "tok"}})

    def test_base_url_and_token_are_present(self):
        env = clients.claude_env(self.config)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9101")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "tok")

    def test_model_vars_point_at_the_configured_model(self):
        env = clients.claude_env(self.config)
        for name in clients.CLAUDE_MODEL_VARS:
            self.assertEqual(env[name], "base-model")

    def test_override_model_wins(self):
        env = clients.claude_env(self.config, model="other")
        self.assertEqual(env["ANTHROPIC_MODEL"], "other")

    def test_api_key_is_removed_so_no_real_login_happens(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "real"}):
            env = clients.claude_env(self.config)
        self.assertNotIn("ANTHROPIC_API_KEY", env)

    def test_url_override_is_used(self):
        env = clients.claude_env(self.config, base_url="http://127.0.0.1:7777/")
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:7777")

    def test_unknown_model_window_enforcement_is_disabled(self):
        env = clients.claude_env(self.config)
        self.assertEqual(env["CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT"], "1")


class CodexEnvTest(unittest.TestCase):
    def setUp(self):
        self.config = cfg.from_mapping({"models": {"default": "base-model"},
                                        "proxy": {"port": 9102, "token": "tok"}})

    def test_openai_base_url_carries_the_v1_suffix(self):
        env = clients.codex_env(self.config)
        self.assertEqual(env["OPENAI_BASE_URL"], "http://127.0.0.1:9102/v1")

    def test_token_is_shared_as_api_key(self):
        env = clients.codex_env(self.config)
        self.assertEqual(env["OPENAI_API_KEY"], "tok")

    def test_model_is_reported(self):
        env = clients.codex_env(self.config)
        self.assertEqual(env["LLMGW_MODEL"], "base-model")


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.config = cfg.from_mapping({"models": {"default": "base-model"},
                                        "proxy": {"port": 9103}})

    def test_claude_receives_its_arguments_untouched(self):
        argv = clients.claude_argv("/usr/bin/claude", self.config, ["-p", "hi", "--resume"])
        self.assertEqual(argv[0], "/usr/bin/claude")
        self.assertIn("-p", argv)
        self.assertEqual(argv[-2:], ["hi", "--resume"])

    def test_claude_passes_the_model_on_its_own_flag(self):
        argv = clients.claude_argv("/usr/bin/claude", self.config, [], model="chosen")
        joined = " ".join(argv)
        self.assertIn("chosen", joined)
        self.assertIn("ANTHROPIC_BASE_URL", joined)

    def test_codex_uses_config_overrides_not_files(self):
        argv = clients.codex_argv("/usr/bin/codex", self.config, ["exec", "hi"])
        self.assertEqual(argv[0], "/usr/bin/codex")
        self.assertEqual(argv.count("-c"), 6)
        self.assertIn("exec", argv)
        self.assertIn('model="base-model"', argv)

    def test_codex_wire_api_is_responses(self):
        argv = clients.codex_argv("/usr/bin/codex", self.config, [])
        self.assertIn('model_providers.llm-gateway.wire_api="responses"', argv)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "out"
        self.config = cfg.from_mapping({
            "models": {"default": "base-model"},
            "proxy": {"port": 9104},
            "clients": {"claude": "claude-stub", "codex": "codex-stub"},
        })

    def _env(self):
        return {"PATH": self.tmp.name + os.pathsep + os.environ.get("PATH", ""),
                "STUB_OUT": str(self.out)}

    def test_missing_client_is_a_clear_failure(self):
        config = cfg.from_mapping({"clients": {"claude": "definitely-not-here"}})
        with mock.patch.dict(os.environ, self._env()), \
                mock.patch("sys.stderr") as fake_stderr:
            code = clients.run("claude", config, [])
        self.assertEqual(code, 4)
        message = "".join(call.args[0] for call in fake_stderr.write.call_args_list)
        self.assertIn("definitely-not-here", message)

    def test_dry_run_prints_the_command_and_runs_nothing(self):
        fake_binary(self.tmp.name, "claude-stub")
        with mock.patch.dict(os.environ, self._env()), \
                mock.patch("sys.stdout") as fake_stdout:
            code = clients.run("claude", self.config, ["-p", "hi"], dry_run=True)
        self.assertEqual(code, 0)
        printed = "".join(call.args[0] for call in fake_stdout.write.call_args_list)
        self.assertIn("ANTHROPIC_BASE_URL", printed)
        self.assertIn("exec ", printed)
        self.assertFalse(self.out.with_suffix(".argv").exists())

    def test_print_env_lists_only_the_environment(self):
        with mock.patch("sys.stdout") as fake_stdout:
            code = clients.run("codex", self.config, [], print_env=True)
        self.assertEqual(code, 0)
        printed = "".join(call.args[0] for call in fake_stdout.write.call_args_list)
        self.assertIn("export OPENAI_BASE_URL=", printed)
        self.assertNotIn("exec ", printed)

    def test_exec_passes_the_generated_environment_to_the_client(self):
        fake_binary(self.tmp.name, "claude-stub")
        environment = self._env()
        with mock.patch.dict(os.environ, environment):
            pid = os.fork()
            if pid == 0:  # pragma: no cover - child process
                try:
                    os.execv(sys.executable, [sys.executable, "-c",
                             "import sys; from llmgw import clients, config;"
                             "cfg = config.from_mapping({'models': {'default': 'base-model'},"
                             "'proxy': {'port': 9104}, 'clients': {'claude': 'claude-stub'}});"
                             "sys.exit(clients.run('claude', cfg, ['-p', 'hi']))"])
                finally:
                    os._exit(127)
            _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        argv = self.out.with_suffix(".argv").read_text().split()
        self.assertIn("-p", argv)
        recorded = self.out.with_suffix(".env").read_text()
        self.assertIn("ANTHROPIC_BASE_URL=http://127.0.0.1:9104", recorded)
        self.assertIn("ANTHROPIC_MODEL=base-model", recorded)


if __name__ == "__main__":
    unittest.main()
