"""
Tests for the launchdarkly-ai-python re-export barrel.
"""

import importlib


class TestReexports:
    def test_all_named_exports_from_server_are_reexported(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        for name in server.__all__:
            assert hasattr(barrel, name), (
                f"launchdarkly_ai_python is missing re-export: {name!r}"
            )

    def test_all_matches_server(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        assert barrel.__all__ == server.__all__

    def test_reexported_values_are_identical_references(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        for name in server.__all__:
            server_obj = getattr(server, name)
            barrel_obj = getattr(barrel, name)
            assert server_obj is barrel_obj, (
                f"launchdarkly_ai_python.{name} is not the same object as launchdarkly_ai_server.{name}"
            )

    def test_evaluations_are_reexported(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        for name in ("init_evaluations", "EvalTool", "Judge", "Scorer", "DatasetRow"):
            assert getattr(barrel, name) is getattr(server, name), name

    def test_shadow_requests_are_reexported(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        for name in ("run_shadow", "ShadowTask", "ShadowResult"):
            assert getattr(barrel, name) is getattr(server, name), name

    def test_code_defined_prompts_are_reexported(self) -> None:
        server = importlib.import_module("launchdarkly_ai_server")
        barrel = importlib.import_module("launchdarkly_ai_python")

        for name in ("resolve_prompt", "ResolvedPrompt", "ResolvedSource"):
            assert getattr(barrel, name) is getattr(server, name), name
