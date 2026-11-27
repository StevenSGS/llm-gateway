"""Configuration loading and precedence."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llmgw import config as cfg


class DefaultsTest(unittest.TestCase):
    def test_defaults_are_valid(self):
        config = cfg.from_mapping({})
        self.assertEqual(config.proxy.host, "127.0.0.1")
        self.assertEqual(config.proxy.port, 8077)
        self.assertEqual(config.backend.url, "http://127.0.0.1:8080/v1")
        self.assertEqual(config.backend.command, ())
        self.assertFalse(config.proxy.require_token)

    def test_missing_file_yields_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = cfg.load(Path(tmp) / "absent.toml")
        self.assertEqual(config.proxy.port, 8077)
        self.assertIsNone(config.path)


class ParsingTest(unittest.TestCase):
    def test_full_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("""
[proxy]
port = 9000
require_token = true

[backend]
url = "http://127.0.0.1:9001/v1/"
command = ["server", "--port", "9001"]
idle_seconds = 30

[models]
default = "base"
map = { "alias" = "base" }
catalog = ["base", "alias"]
strict = true

[clients]
claude = "claude-dev"
""", encoding="utf-8")
            config = cfg.load(path)
        self.assertEqual(config.proxy.port, 9000)
        self.assertTrue(config.proxy.require_token)
        self.assertEqual(config.backend.url, "http://127.0.0.1:9001/v1")
        self.assertEqual(config.backend.command, ("server", "--port", "9001"))
        self.assertEqual(config.models.map, {"alias": "base"})
        self.assertTrue(config.models.strict)
        self.assertEqual(config.clients.claude, "claude-dev")

    def test_command_may_be_a_string(self):
        config = cfg.from_mapping({"backend": {"command": "server --port 9001"}})
        self.assertEqual(config.backend.command, ("server", "--port", "9001"))

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            cfg.from_mapping({"proxy": {"prt": 9000}})
        self.assertIn("unknown keys", str(caught.exception))

    def test_unknown_section_is_rejected(self):
        with self.assertRaises(cfg.ConfigError):
            cfg.from_mapping({"proxi": {"port": 9000}})

    def test_bad_toml_is_reported_with_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("[proxy\nport = 1\n", encoding="utf-8")
            with self.assertRaises(cfg.ConfigError) as caught:
                cfg.load(path)
        self.assertIn("config.toml", str(caught.exception))

    def test_port_out_of_range(self):
        with self.assertRaises(cfg.ConfigError):
            cfg.from_mapping({"proxy": {"port": 70000}})

    def test_non_integer_port(self):
        with self.assertRaises(cfg.ConfigError):
            cfg.from_mapping({"proxy": {"port": "eighty"}})

    def test_backend_url_scheme_is_checked(self):
        with self.assertRaises(cfg.ConfigError):
            cfg.from_mapping({"backend": {"url": "ftp://127.0.0.1/v1"}})

    def test_public_bind_requires_the_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLMGW_ALLOW_PUBLIC", None)
            with self.assertRaises(cfg.ConfigError):
                cfg.from_mapping({"proxy": {"host": "0.0.0.0"}})
        with mock.patch.dict(os.environ, {"LLMGW_ALLOW_PUBLIC": "1"}):
            config = cfg.from_mapping({"proxy": {"host": "0.0.0.0"}})
        self.assertEqual(config.proxy.host, "0.0.0.0")

    def test_map_must_be_flat(self):
        with self.assertRaises(cfg.ConfigError):
            cfg.from_mapping({"models": {"map": {"a": {"b": "c"}}}})


class PrecedenceTest(unittest.TestCase):
    def test_environment_overrides_the_file(self):
        config = cfg.from_mapping({"proxy": {"port": 8000},
                                   "backend": {"url": "http://127.0.0.1:8100/v1"}})
        with mock.patch.dict(os.environ, {"LLMGW_PORT": "8200",
                                          "LLMGW_BACKEND_URL": "http://127.0.0.1:8300/v1",
                                          "LLMGW_MODEL": "env-model"}):
            merged = config.with_overrides()
        self.assertEqual(merged.proxy.port, 8200)
        self.assertEqual(merged.backend.url, "http://127.0.0.1:8300/v1")
        self.assertEqual(merged.models.default, "env-model")

    def test_flags_override_the_environment(self):
        config = cfg.from_mapping({})
        with mock.patch.dict(os.environ, {"LLMGW_PORT": "8200"}):
            merged = config.with_overrides(port=8400)
        self.assertEqual(merged.proxy.port, 8400)

    def test_bad_environment_value_is_a_config_error(self):
        with mock.patch.dict(os.environ, {"LLMGW_PORT": "nope"}):
            with self.assertRaises(cfg.ConfigError):
                cfg.from_mapping({}).with_overrides()

    def test_config_path_comes_from_the_environment(self):
        with mock.patch.dict(os.environ, {"LLMGW_CONFIG": "/tmp/x.toml"}):
            self.assertEqual(str(cfg.default_config_path()), "/tmp/x.toml")

    def test_state_dir_follows_xdg(self):
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "/tmp/state"}):
            self.assertEqual(str(cfg.state_dir()), "/tmp/state/llm-gateway")


class ExampleTest(unittest.TestCase):
    def test_written_example_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "config.toml"
            self.assertTrue(cfg.write_example(path))
            config = cfg.load(path)
        self.assertEqual(config.proxy.host, "127.0.0.1")

    def test_existing_file_is_not_overwritten_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("[proxy]\nport = 1\n", encoding="utf-8")
            self.assertFalse(cfg.write_example(path))
            self.assertTrue(cfg.write_example(path, force=True))


if __name__ == "__main__":
    unittest.main()
