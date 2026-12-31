"""A standalone gateway (``multiplex_profiles`` off) keeps resolving the launch profile's credentials
after a native hosted room activated the process-wide secret guard (#112878).

``tui_gateway.launch_profile_policy.activate_multi_profile_hosting`` runs inside the messaging
gateway process when a hosted room serves a second profile; ``get_secret`` then fails closed for
every unscoped read. The standalone gateway's turns and handler entry points must bind the launch
profile's OWN scope (``.env`` over the env frozen at activation) — not skip binding because the
config flag is off, and not rebuild from ``.env`` alone (systemd / ``op run`` injection has no file).
"""
import asyncio
import subprocess
from contextlib import nullcontext
from unittest import mock

import pytest

from agent import secret_scope
from agent.secret_scope import UnscopedSecretError, current_secret_scope, get_secret
from gateway.config import GatewayConfig
from gateway.platforms.base import validate_media_delivery_path
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from gateway.session_ingress import deliver_response
from hermes_constants import get_process_hermes_home
from terminal_backends.docker import DockerEnvironment
from terminal_backends.terminal_scope import terminal_env
from tests.gateway.test_multiplex_docker_media_delivery_scope import _Adapter, _hold_typing
from tui_gateway import launch_profile_policy

INJECTED = "HOSTEDROOM_TEST_INJECTED_KEY"


@pytest.fixture
def standalone(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    launch.mkdir()
    (launch / ".env").write_text("OPENAI_API_KEY=launch-dotenv-key\n", encoding="utf-8")
    secondary = tmp_path / "profiles" / "roomie"
    secondary.mkdir(parents=True)
    (secondary / ".env").write_text("OPENAI_API_KEY=secondary-key\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv(INJECTED, "launch-env-injected")  # systemd / `op run` style injection
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=False)
    return runner, secondary


def _keys():
    return get_secret("OPENAI_API_KEY"), get_secret(INJECTED)


def test_standalone_turn_binds_launch_profile_scope_after_hosted_activation(standalone):
    runner, secondary = standalone
    from tui_gateway.server import _session_profile_runtime_scope

    # A native hosted room ran a second profile: real activation, real secondary scope entered and left.
    launch_profile_policy.activate_multi_profile_hosting()
    with _session_profile_runtime_scope({"profile_home": str(secondary)}):
        assert get_secret("OPENAI_API_KEY") == "secondary-key"
        assert get_secret(INJECTED) is None  # the launch env never leaks into a secondary
    assert secret_scope.is_multiplex_active()

    source = mock.MagicMock(profile=None)
    with runner._profile_scope_for_source(source):
        assert _keys() == ("launch-dotenv-key", "launch-env-injected")
    runner._handle_message = mock.AsyncMock(side_effect=lambda event: _keys())
    assert asyncio.run(runner._primary_message_handler()(mock.MagicMock(source=source))) == (
        "launch-dotenv-key", "launch-env-injected")
    with pytest.raises(UnscopedSecretError):  # the guard itself is not weakened
        get_secret("OPENAI_API_KEY")


def test_bare_webhook_route_script_gets_launch_profile_passthrough_after_activation(standalone, monkeypatch):
    """#166023: a bare ``/webhooks/<route>`` script died with UnscopedSecretError once a passthrough
    name was registered; it must run under the launch profile's own scope, not a sibling's."""
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.platforms.webhook_filters import WebhookRouteProcessor
    launch = get_process_hermes_home()
    (launch / "scripts").mkdir()
    script = launch / "scripts" / "probe.py"
    script.write_text(f"import json, os, sys\nsys.stdin.read()\nprint(json.dumps({{'v': os.environ.get('{INJECTED}')}}))\n")
    monkeypatch.setattr("terminal_backends.env_passthrough._allowed_env_vars", {INJECTED})
    launch_profile_policy.activate_multi_profile_hosting()
    with WebhookAdapter._profile_scope(None):
        assert _keys() == ("launch-dotenv-key", "launch-env-injected")
        assert WebhookRouteProcessor().run_route_script(str(script), {}) == (True, {"v": "launch-env-injected"})


def test_standalone_without_hosted_activation_stays_unscoped(standalone):
    runner, _secondary = standalone
    source = mock.MagicMock(profile=None)
    assert isinstance(runner._profile_scope_for_source(source), nullcontext)
    from gateway.platforms.webhook import WebhookAdapter
    assert isinstance(WebhookAdapter._profile_scope(None), nullcontext)
    runner._handle_message = mock.AsyncMock(side_effect=lambda event: current_secret_scope())
    assert asyncio.run(runner._primary_message_handler()(mock.MagicMock(source=source))) is None


class _Sandbox(DockerEnvironment):
    """The Docker backend with a local shell for ``docker exec``: every command, a file fetch included,
    first builds the exec's forwarded keys as in production. ``/output`` is *root*, a path the host lacks."""

    def __init__(self, root, before_exec):  # no container to start
        self.root, self.before_exec = root, before_exec
        self._forward_env, self.forwarded = ["OPENAI_API_KEY", INJECTED], []

    def execute(self, command, cwd="", **kwargs):
        self.before_exec()
        self.forwarded.append(self._build_runtime_env_args_with_unsets()[2])
        proc = subprocess.run(["bash", "-c", command.replace("/output", str(self.root))],
                              capture_output=True, text=True, check=False)
        return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}


async def _answer_busy_message(adapter, event, session_key):
    await deliver_response(adapter, event, session_key, await adapter._message_handler(event))


@pytest.mark.parametrize("deliver", [_Adapter._process_message_background, _answer_busy_message])
@pytest.mark.parametrize("activated", ["never", "before the reply", "during the fetch"])
def test_standalone_reply_delivers_its_sandbox_file_after_activation(
        standalone, monkeypatch, tmp_path, activated, deliver):
    """A reply's files are fetched after the turn's scope has exited, and the fetch forwards the
    sandbox's keys: delivery has the launch profile's, or the guard drops every sandbox file."""
    runner, _secondary = standalone
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    activate = launch_profile_policy.activate_multi_profile_hosting
    sandbox = _Sandbox(tmp_path / "sandbox", activate if activated == "during the fetch" else lambda: None)
    sandbox.root.mkdir()
    picture = b"\x89PNG\r\n\x1a\n" + b"chart" * 8
    (sandbox.root / "chart.png").write_bytes(picture)
    monkeypatch.setattr("terminal_backends.lifecycle.get_active_env", lambda _task_id: sandbox)
    adapter = _Adapter()
    adapter.gateway_runner = runner
    adapter._keep_typing = _hold_typing
    adapter.set_message_handler(mock.AsyncMock(return_value="here MEDIA:/output/chart.png"))
    if activated == "before the reply":
        activate()

    source = SessionSource(platform=adapter.platform, chat_id="1", chat_type="dm", user_id="u")
    event = MessageEvent(text="chart", message_id="m1", source=source)
    asyncio.run(deliver(adapter, event, build_session_key(source)))

    assert adapter.images == [picture]
    launch_keys = {"OPENAI_API_KEY": "launch-dotenv-key", INJECTED: "launch-env-injected"}
    assert sandbox.forwarded and all(keys == launch_keys for keys in sandbox.forwarded)
    if activated != "never":
        with pytest.raises(UnscopedSecretError):  # the guard itself is not weakened
            get_secret("OPENAI_API_KEY")


def test_standalone_delivery_keeps_the_process_media_policy_after_activation(standalone, monkeypatch, tmp_path):
    """The media policy the gateway was started with still decides which host files a reply may send."""
    runner, _secondary = standalone
    allowed, other = tmp_path / "allowed" / "a.pdf", tmp_path / "other" / "b.pdf"
    for file in (allowed, other):
        file.parent.mkdir()
        file.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("HERMES_MEDIA_TRUST_RECENT_FILES", "0")
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(allowed.parent))
    launch_profile_policy.activate_multi_profile_hosting()

    with runner._media_delivery_scope_for_source(mock.MagicMock(profile=None)):
        assert validate_media_delivery_path(str(allowed)) == str(allowed.resolve())
        assert validate_media_delivery_path(str(other)) is None


def test_standalone_delivery_uses_the_terminal_settings_of_its_turn(standalone):
    """After activation a turn follows config.yaml as it is now. Delivery does too, or a file is looked up
    in the sandbox of the old settings, which may hold an older one by that name."""
    runner, _secondary = standalone
    config, source = get_process_hermes_home() / "config.yaml", mock.MagicMock(profile=None)
    launch_profile_policy.activate_multi_profile_hosting()
    for persistent in (True, False):
        config.write_text(f"terminal:\n  backend: docker\n  container_persistent: {persistent}\n")
        for scope in (runner._profile_scope_for_source, runner._media_delivery_scope_for_source):
            with scope(source):
                assert terminal_env("TERMINAL_CONTAINER_PERSISTENT") == str(persistent)
