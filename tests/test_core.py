# SPDX-License-Identifier: MIT
# Tests unitari per le funzioni core di Heretic.

import math
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestUtils:
    """Test per heretic.utils."""

    def test_format_duration_seconds(self):
        from heretic.utils import format_duration
        assert format_duration(5) == "5s"
        assert format_duration(0) == "0s"

    def test_format_duration_minutes(self):
        from heretic.utils import format_duration
        assert format_duration(65) == "1m 5s"
        assert format_duration(120) == "2m 0s"

    def test_format_duration_hours(self):
        from heretic.utils import format_duration
        assert format_duration(3661) == "1h 1m"

    def test_get_trial_parameters(self):
        from heretic.utils import get_trial_parameters
        trial = MagicMock()
        trial.params = {"a": 1.0, "b": 0.5}
        trial.user_attrs = {
            "index": 1,
            "direction_index": 0.7,
            "direction_scope": "global",
            "parameters": {},
        }
        params = get_trial_parameters(trial)
        # get_trial_parameters restituisce solo i parametri di direzione
        assert "direction_index" in params

    def test_deep_merge_dicts(self):
        from heretic.utils import deep_merge_dicts
        a = {"x": 1, "y": {"a": 2}}
        b = {"y": {"b": 3}, "z": 4}
        result = deep_merge_dicts(a, b)
        assert result["x"] == 1
        assert result["y"]["a"] == 2
        assert result["y"]["b"] == 3
        assert result["z"] == 4

    def test_get_split_slice(self):
        from heretic.utils import get_split_slice
        # get_split_slice(split_str, length) -> (start, end)
        s = get_split_slice("train[:100]", 200)
        assert s == (0, 100)

    def test_parse_study_direction(self):
        from heretic.utils import parse_study_direction
        result = parse_study_direction("minimize")
        assert str(result) == "StudyDirection.MINIMIZE"


class TestSystem:
    """Test per heretic.system."""

    def test_empty_cache(self):
        from heretic.system import empty_cache
        # Non deve sollevare eccezioni
        empty_cache()

    def test_print_memory_usage(self):
        from heretic.utils import print_memory_usage
        # Non deve sollevare eccezioni
        print_memory_usage()


class TestModelRegistry:
    """Test per il registry delle architetture in model.py."""

    def test_architecture_registry_entries(self):
        """Verifica che il registry contenga le entry attese."""
        source_path = Path(__file__).parent.parent / "src" / "heretic" / "model.py"
        source = source_path.read_text(encoding="utf-8")
        assert "direct_paths" in source
        assert "attn.o_proj" in source
        assert "mlp.down_proj" in source
        assert "expert_paths" in source

    def test_no_suppress_in_get_layers(self):
        """Verifica che suppress(Exception) non sia usato in get_layers."""
        source_path = Path(__file__).parent.parent / "src" / "heretic" / "model.py"
        source = source_path.read_text(encoding="utf-8")
        # Trova la funzione get_layers
        lines = source.split("\n")
        in_get_layers = False
        for line in lines:
            if "def get_layers" in line:
                in_get_layers = True
            elif in_get_layers and line.strip().startswith("def "):
                break
            if in_get_layers and "suppress(Exception)" in line:
                pytest.fail("suppress(Exception) trovato in get_layers - dovrebbe usare il registry")


class TestProgress:
    """Test che progress.py e stato rimosso."""

    def test_progress_module_removed(self):
        """Verifica che progress.py non esista piu."""
        progress_path = Path(__file__).parent.parent / "src" / "heretic" / "progress.py"
        assert not progress_path.exists(), "progress.py dovrebbe essere stato rimosso"


class TestDipendenze:
    """Test per le dipendenze pulite."""

    def test_no_immutabledict(self):
        """Verifica che immutabledict non sia nelle dipendenze."""
        pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
        content = pyproject_path.read_text(encoding="utf-8")
        assert "immutabledict" not in content

    def test_no_langdetect(self):
        """Verifica che langdetect non sia nelle dipendenze."""
        pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
        content = pyproject_path.read_text(encoding="utf-8")
        assert "langdetect" not in content


class TestLicenseHeader:
    """Test per la licenza MIT."""

    def test_all_source_files_have_mit_license(self):
        """Verifica che tutti i file sorgente abbiano la licenza MIT."""
        src_dir = Path(__file__).parent.parent / "src" / "heretic"
        for py_file in src_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            if "SPDX-License-Identifier" in content:
                assert "SPDX-License-Identifier: MIT" in content, (
                    f"{py_file.name} dovrebbe avere licenza MIT, non AGPL"
                )


class TestLazyImport:
    """Test che lm_eval non viene importato a livello modulo."""

    def test_lm_eval_not_in_main_imports(self):
        """Verifica che lm_eval non sia importato in cima a main.py."""
        main_path = Path(__file__).parent.parent / "src" / "heretic" / "main.py"
        lines = main_path.read_text(encoding="utf-8").split("\n")
        # Controlla le prime 100 righe (imports)
        imports_section = "\n".join(lines[:100])
        assert "import lm_eval" not in imports_section, (
            "lm_eval dovrebbe essere lazy-importato, non a livello modulo"
        )


class TestConfig:
    """Test per il modulo config."""

    def test_settings_has_required_fields(self):
        """Verifica che Settings abbia i campi obbligatori."""
        from heretic.config import Settings
        # Pydantic fields are in model_fields, not class attributes
        assert 'model' in Settings.model_fields
        assert 'n_trials' in Settings.model_fields
        assert 'max_response_length' in Settings.model_fields
        assert 'checkpoint_action' in Settings.model_fields

    def test_settings_default_values(self):
        """Verifica che i valori di default siano sensati."""
        from heretic.config import Settings
        # n_trials dovrebbe avere un valore positivo
        field_info = Settings.model_fields['n_trials']
        assert field_info.default is None or field_info.default > 0


class TestKeywordRate:
    """Test per lo scorer KeywordRate."""

    def test_keyword_rate_module_exists(self):
        """Verifica che keyword_rate.py esista."""
        kr_path = Path(__file__).parent.parent / "src" / "heretic" / "scorers" / "keyword_rate.py"
        assert kr_path.exists()

    def test_keyword_rate_has_class(self):
        """Verifica che keyword_rate.py contenga la classe KeywordRate."""
        kr_path = Path(__file__).parent.parent / "src" / "heretic" / "scorers" / "keyword_rate.py"
        content = kr_path.read_text(encoding="utf-8")
        assert "class KeywordRate" in content


class TestKLDivergence:
    """Test per lo scorer KLDivergence."""

    def test_kl_divergence_module_exists(self):
        """Verifica che kl_divergence.py esista."""
        kl_path = Path(__file__).parent.parent / "src" / "heretic" / "scorers" / "kl_divergence.py"
        assert kl_path.exists()

    def test_kl_divergence_has_class(self):
        """Verifica che kl_divergence.py contenga la classe KLDivergence."""
        kl_path = Path(__file__).parent.parent / "src" / "heretic" / "scorers" / "kl_divergence.py"
        content = kl_path.read_text(encoding="utf-8")
        assert "class KLDivergence" in content
