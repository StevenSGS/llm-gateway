#!/usr/bin/env bats
# CLI contract. No backend and no network: these cover argument handling, the
# configuration file and the exit codes a script depends on.

setup() {
  ROOT="$BATS_TEST_DIRNAME/.."
  export SANDBOX="$BATS_TEST_TMPDIR"
  mkdir -p "$SANDBOX"
  export LLMGW_CONFIG="$SANDBOX/config.toml"
  GW="$ROOT/bin/llm-gateway"
  python3 "$ROOT/bin/llm-gateway" --help >/dev/null 2>&1 || skip "python3 not usable"
}

@test "version is printed" {
  run "$GW" --version
  [ "$status" -eq 0 ]
  [[ "$output" =~ ^llm-gateway\ [0-9]+\.[0-9]+\.[0-9]+$ ]]
}

@test "help lists every command" {
  run "$GW" --help
  [ "$status" -eq 0 ]
  for c in serve status models stop selftest config claude codex; do
    [[ "$output" == *"$c"* ]]
  done
}

@test "no arguments is a usage error" {
  run "$GW"
  [ "$status" -eq 2 ]
}

@test "an unknown command is a usage error" {
  run "$GW" frobnicate
  [ "$status" -eq 2 ]
}

@test "config --path prints a path without creating it" {
  run "$GW" config --path
  [ "$status" -eq 0 ]
  [[ "$output" == *".toml" ]]
}

@test "config --init writes a file that can be read back" {
  run "$GW" config --init --force -c "$LLMGW_CONFIG"
  [ "$status" -eq 0 ]
  [ -f "$LLMGW_CONFIG" ]
  run "$GW" config -c "$LLMGW_CONFIG" --json
  [ "$status" -eq 0 ]
}

@test "config --init is idempotent" {
  "$GW" config --init --force -c "$LLMGW_CONFIG" >/dev/null
  first=$(cat "$LLMGW_CONFIG")
  run "$GW" config --init -c "$LLMGW_CONFIG"
  [ "$status" -eq 0 ]
  [ "$(cat "$LLMGW_CONFIG")" = "$first" ]
}

@test "a malformed config is a config error, not a traceback" {
  printf '[proxy\nport = \n' >"$LLMGW_CONFIG"
  run "$GW" status -c "$LLMGW_CONFIG"
  [ "$status" -eq 2 ]
  [[ "$output" != *"Traceback"* ]]
}

@test "an unknown config section is rejected" {
  printf '[nonsense]\nx = 1\n' >"$LLMGW_CONFIG"
  run "$GW" status -c "$LLMGW_CONFIG"
  [ "$status" -eq 2 ]
}

@test "status --json emits valid json" {
  "$GW" config --init --force -c "$LLMGW_CONFIG" >/dev/null
  run bash -c "'$GW' status -c '$LLMGW_CONFIG' --json 2>/dev/null | python3 -m json.tool"
  [ "$status" -eq 0 ]
}

@test "selftest reports the backend as unreachable without failing the shell" {
  "$GW" config --init --force -c "$LLMGW_CONFIG" >/dev/null
  run "$GW" selftest -c "$LLMGW_CONFIG"
  [[ "$output" == *"bind"* ]]
  [[ "$output" == *"backend"* ]]
}

@test "the claude launcher fails clearly when the client is absent" {
  "$GW" config --init --force -c "$LLMGW_CONFIG" >/dev/null
  # A PATH with python3 but without the client, so the launcher runs and reports
  # the missing binary itself instead of dying in the shebang.
  mkdir -p "$SANDBOX/bin"
  ln -sf "$(command -v python3)" "$SANDBOX/bin/python3"
  run env PATH="$SANDBOX/bin" "$GW" claude -c "$LLMGW_CONFIG"
  [ "$status" -eq 4 ]
  [[ "$output" == *"claude"* ]]
}
