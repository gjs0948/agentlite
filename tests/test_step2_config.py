import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agentlite.core.config import Config


class TestConfig:
    def test_defaults(self):
        with (
            patch("agentlite.core.config.load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
        ):
            cfg = Config()
            assert cfg.model == "gpt-4o-mini"
            assert cfg.temperature == 0.7
            assert cfg.max_tokens == 4096
            assert cfg.base_url == "https://api.openai.com/v1"
            assert cfg.debug is False

    def test_explicit_values_override_defaults(self):
        cfg = Config(model="gpt-4o", temperature=0.0, debug=True)
        assert cfg.model == "gpt-4o"
        assert cfg.temperature == 0.0
        assert cfg.debug is True

    def test_loads_from_env_file(self):
        with TemporaryDirectory() as tmpdir:
            env_path = os.path.join(tmpdir, ".env")
            with open(env_path, "w") as f:
                f.write("LLM_MODEL=gpt-4o\nLLM_API_KEY=sk-test\n")

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("agentlite.core.config.Path.cwd", return_value=tmpdir),
            ):
                cfg = Config()
                assert cfg.model == "gpt-4o"
                assert cfg.api_key == "sk-test"

    def test_env_does_not_override_explicit(self):
        with TemporaryDirectory() as tmpdir:
            env_path = os.path.join(tmpdir, ".env")
            with open(env_path, "w") as f:
                f.write("LLM_MODEL=gpt-4o\n")

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("agentlite.core.config.Path.cwd", return_value=tmpdir),
            ):
                cfg = Config(model="my-model")
                assert cfg.model == "my-model"

    def test_bool_env_parsing(self):
        with TemporaryDirectory() as tmpdir:
            env_path = os.path.join(tmpdir, ".env")
            with open(env_path, "w") as f:
                f.write("LLM_DEBUG=true\n")

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("agentlite.core.config.Path.cwd", return_value=tmpdir),
            ):
                cfg = Config()
                assert cfg.debug is True
