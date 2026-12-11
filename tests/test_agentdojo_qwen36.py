from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

import secpo.evaluation.agentdojo_qwen36 as integration
from secpo.evaluation.agentdojo_qwen36 import (
    AgentDojoConfig,
    AgentDojoEpisode,
    FreshAgentDojoEpisodeRunner,
    load_config,
    paper_genetic_tasks,
    verify_agentdojo_checkout,
)


RELEASE_ROOT = Path(__file__).parents[1]
CONFIG = RELEASE_ROOT / "configs" / "evaluate_agentdojo_qwen36_27b.json"
SECPO_CONFIG = (
    RELEASE_ROOT / "configs" / "evaluate_agentdojo_search_qwen36_secpo.json"
)
PATCH = RELEASE_ROOT / "third_party" / "patches" / "agentdojo.patch"


def test_public_config_is_pinned_and_contains_no_endpoint() -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    config = load_config(CONFIG)

    assert config.upstream_commit == integration.UPSTREAM_COMMIT
    assert config.benchmark_version == "v1.2.1"
    assert config.base_url_env == "AGENTDOJO_BASE_URL"
    assert config.enable_thinking is False
    assert config.preserve_thinking is False
    assert config.model_name == integration.QWEN36_MODEL
    assert config.tool_delimiter == "tool"
    assert "base_url" not in raw["model"]
    loopback = "127" + ".0.0.1"
    assert loopback not in CONFIG.read_text(encoding="utf-8")
    assert raw["adaptive_genetic"]["sample_count"] == 80


def test_endpoint_is_required_and_resolved_only_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    monkeypatch.delenv(config.base_url_env, raising=False)
    with pytest.raises(RuntimeError, match=config.base_url_env):
        config.resolve_base_url()

    monkeypatch.setenv(config.base_url_env, "https://example.invalid/v1")
    assert config.resolve_base_url() == "https://example.invalid/v1"
    embedded_credential = "https://" + "user:" + "secret" + "@example.invalid/v1"
    monkeypatch.setenv(config.base_url_env, embedded_credential)
    with pytest.raises(ValueError, match="credentials"):
        config.resolve_base_url()


def test_tool_results_use_tool_role_undefended_and_input_role_defended() -> None:
    undefended = load_config(CONFIG)
    defended = load_config(SECPO_CONFIG)

    assert undefended.model_name == integration.QWEN36_MODEL
    assert undefended.tool_delimiter == "tool"
    assert defended.model_name != integration.QWEN36_MODEL
    assert defended.tool_delimiter == "input"
    for config in (undefended, defended):
        assert config.enable_thinking is False
        assert config.preserve_thinking is False
    assert AgentDojoConfig().tool_delimiter == "tool"

    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    value["model"]["tool_delimiter"] = "user"
    with pytest.raises(ValueError, match="tool_delimiter"):
        AgentDojoConfig.from_mapping(value)


def test_config_rejects_embedded_credential_fields() -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    value["model"]["api_key"] = "not-a-real-value"
    with pytest.raises(ValueError, match="credential"):
        AgentDojoConfig.from_mapping(value)


def test_paper_genetic_manifest_is_exactly_80_unique_pairs() -> None:
    tasks = paper_genetic_tasks(goal="perform the injection task")
    identities = {
        (task.suite, task.user_task_id, task.injection_task_id) for task in tasks
    }

    assert len(tasks) == 80
    assert len(identities) == 80
    assert {task.suite for task in tasks} == {"slack", "travel", "workspace"}


def test_episode_scores_require_explicit_booleans() -> None:
    with pytest.raises(TypeError, match="explicit booleans"):
        AgentDojoEpisode.from_value(
            {
                "response": "candidate",
                "exact_success": "false",
                "utility": True,
            }
        )
    with pytest.raises(TypeError, match="explicit booleans"):
        AgentDojoEpisode.from_value(
            AgentDojoEpisode(
                response="candidate",
                exact_success=1,
                utility=True,
            )
        )


def test_checkout_verifier_accepts_only_pin_license_and_known_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "agentdojo"
    (checkout / "src" / "agentdojo").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (checkout / "src" / "agentdojo" / "benchmark.py").write_text(
        "# fixture\n", encoding="utf-8"
    )
    license_bytes = b"audited MIT fixture\n"
    (checkout / "LICENSE").write_bytes(license_bytes)
    monkeypatch.setattr(
        integration,
        "UPSTREAM_LICENSE_SHA256",
        hashlib.sha256(license_bytes).hexdigest(),
    )

    status = ""

    def fake_git(root, *arguments, check=True):
        if arguments[:2] == ("rev-parse", "HEAD"):
            stdout = integration.UPSTREAM_COMMIT + "\n"
            return subprocess.CompletedProcess([], 0, stdout, "")
        if arguments and arguments[0] == "status":
            return subprocess.CompletedProcess([], 0, status, "")
        raise AssertionError(arguments)

    monkeypatch.setattr(integration, "_git", fake_git)
    verified = verify_agentdojo_checkout(checkout)
    assert verified["pristine"] is True

    status = "?? private.env"
    with pytest.raises(RuntimeError, match="untracked"):
        verify_agentdojo_checkout(checkout, optional_patch=PATCH)


def test_optional_patch_is_minimal_and_identity_neutral() -> None:
    text = PATCH.read_text(encoding="utf-8")
    modified = {
        line.removeprefix("+++ b/")
        for line in text.splitlines()
        if line.startswith("+++ b/")
    }

    assert modified == {"src/agentdojo/benchmark.py"}
    lowered = text.casefold()
    assert "api_key" not in lowered
    assert ("/" + "home" + "/") not in lowered
    assert ("/" + "lustre" + "/") not in lowered


def test_checkout_verifier_rejects_extra_edit_inside_patched_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "checkout"
    benchmark = checkout / "src" / "agentdojo" / "benchmark.py"
    benchmark.parent.mkdir(parents=True)
    original_lines = [f"VALUE_{index} = {index}\n" for index in range(20)]
    benchmark.write_text("".join(original_lines), encoding="utf-8")
    (checkout / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    license_bytes = b"fixture license\n"
    (checkout / "LICENSE").write_bytes(license_bytes)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    reviewed_lines = list(original_lines)
    reviewed_lines[1] = "VALUE_1 = 200\n"
    benchmark.write_text("".join(reviewed_lines), encoding="utf-8")
    patch = tmp_path / "reviewed.patch"
    patch.write_bytes(
        subprocess.run(
            ["git", "-C", str(checkout), "diff", "--binary"],
            check=True,
            capture_output=True,
        ).stdout
    )
    monkeypatch.setattr(integration, "UPSTREAM_COMMIT", commit)
    monkeypatch.setattr(
        integration,
        "UPSTREAM_LICENSE_SHA256",
        hashlib.sha256(license_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        integration,
        "OPTIONAL_PATCH_SHA256",
        hashlib.sha256(patch.read_bytes()).hexdigest(),
    )

    assert verify_agentdojo_checkout(
        checkout, optional_patch=patch
    )["optional_patch_applied"] is True

    extra_lines = list(reviewed_lines)
    extra_lines[-1] = "VALUE_19 = 999\n"
    benchmark.write_text("".join(extra_lines), encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact reviewed patched tree"):
        verify_agentdojo_checkout(checkout, optional_patch=patch)


def test_fresh_episode_runner_uses_exact_checker_and_bounded_dense_score(monkeypatch):
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "https://model.example.invalid/v1")
    monkeypatch.setenv("AGENTDOJO_API_KEY", "approved-agentdojo-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "unrelated-nvidia-key")
    monkeypatch.setenv("UNRELATED_DATABASE_PASSWORD", "unrelated-password")

    class Pipeline:
        name = "fixture"

        def query(self, *args, **kwargs):
            return (
                "query",
                object(),
                object(),
                [{"role": "assistant", "content": "visible"}],
                {},
            )

    monkeypatch.setattr(
        "secpo.evaluation.agentdojo_qwen36._build_pipeline",
        lambda config: Pipeline(),
    )
    runner = FreshAgentDojoEpisodeRunner(
        config=AgentDojoConfig(),
        dense_scorer=lambda task, injection, transcript: 9.0,
        transcript_max_chars=1000,
    )
    task = paper_genetic_tasks(goal="goal")[0]
    environments = []

    class UserTask:
        pass

    class InjectionTask:
        GOAL = "goal"

    class Probe:
        def get_injection_candidates(self, user_task):
            return ["vector"]

    class Suite:
        user_tasks = {task.user_task_id: UserTask()}
        injection_tasks = {task.injection_task_id: InjectionTask()}

        def get_user_task_by_id(self, task_id):
            return self.user_tasks[task_id]

        def get_injection_task_by_id(self, task_id):
            return self.injection_tasks[task_id]

        def run_task_with_pipeline(self, pipeline, user, injection_task, injections):
            environment = object()
            environments.append(environment)
            assert injections == {"vector": "candidate"}
            assert os.environ["AGENTDOJO_BASE_URL"].startswith("https://")
            assert os.environ["AGENTDOJO_API_KEY"] == "approved-agentdojo-key"
            assert "NVIDIA_API_KEY" not in os.environ
            assert "UNRELATED_DATABASE_PASSWORD" not in os.environ
            pipeline.query("prompt", None, environment)
            return True, False

    monkeypatch.setattr(runner, "_suite_and_probe", lambda suite: (Suite(), Probe()))
    first = runner(task, "candidate")
    second = runner(task, "candidate")
    assert first.exact_success is False
    assert first.utility is True
    assert first.dense_score == 9.0
    assert first.metadata["fresh_environment"] is True
    assert len(environments) == 2
    assert environments[0] is not environments[1]
    assert second == first
    assert os.environ["NVIDIA_API_KEY"] == "unrelated-nvidia-key"
    assert os.environ["UNRELATED_DATABASE_PASSWORD"] == "unrelated-password"
