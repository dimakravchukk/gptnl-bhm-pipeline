"""The README's quickstart example keeps working on the committed data."""
import importlib.util
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "predict_new_corpus.py"


def test_predict_new_corpus_example(capsys):
    spec = importlib.util.spec_from_file_location("predict_new_corpus", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--fast", "--stage", "hf", "--corpus", "code"])
    out = capsys.readouterr().out
    assert "new corpus code_str_norm: 4 probe runs" in out
    assert "total energy of planned jobs" in out
