"""Run batch export on small local images without loading a model."""

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


RUNNER = Path(__file__).resolve().parents[1] / "run_dpsk_ocr_eval_batch.py"
RAW = "<|ref|>text<|/ref|><|det|>[[0,0,1,1]]<|/det|>正文"


def run_batch(source, output, vllm):
    config = SimpleNamespace(
        MODEL_PATH="offline", INPUT_PATH=str(source), OUTPUT_PATH=str(output),
        PROMPT="<image>", MAX_CONCURRENCY=2, CROP_MODE=False, NUM_WORKERS=2,
    )
    vllm.LLM.return_value.generate.side_effect = lambda inputs, **kwargs: [
        SimpleNamespace(outputs=[SimpleNamespace(text=RAW)]) for _ in inputs
    ]
    modules = {
        "config": config, "torch": MagicMock(), "deepseek_ocr": MagicMock(),
        "vllm": vllm, "vllm.model_executor.models.registry": MagicMock(),
        "process.ngram_norepeat": MagicMock(), "process.image_process": MagicMock(),
    }
    with patch.dict(sys.modules, modules), patch.dict(os.environ):
        runpy.run_path(str(RUNNER), run_name="__main__")


@pytest.mark.parametrize("filename", ["page.jpg", "page.JPG", "第 1 页.png", "page.jpg.v1.jpeg"])
def test_batch_output_uses_the_last_suffix(tmp_path, filename):
    source, output = tmp_path / "images", tmp_path / "result"
    source.mkdir()
    Image.new("RGB", (8, 8)).save(source / filename)
    run_batch(source, output, MagicMock())
    stem = Path(filename).stem
    assert (output / f"{stem}_det.md").read_text(encoding="utf-8") == RAW
    assert (output / f"{stem}.md").read_text(encoding="utf-8") == "正文"


def test_batch_can_write_to_a_subdirectory_of_the_image_folder(tmp_path):
    source = tmp_path / "pages [1-2]"
    output = source / "results"
    source.mkdir()
    for name in ("one.jpg", "two.png"):
        Image.new("RGB", (8, 8)).save(source / name)
    run_batch(source, output, MagicMock())
    assert {p.name for p in output.iterdir()} == {"one.md", "one_det.md", "two.md", "two_det.md"}


@pytest.mark.parametrize("second", ["page.png", "page_det.jpg"])
def test_colliding_artifacts_fail_before_generation(tmp_path, second):
    source, output = tmp_path / "images", tmp_path / "result"
    source.mkdir()
    for name in ("page.jpg", second):
        Image.new("RGB", (8, 8)).save(source / name)
    vllm = MagicMock()
    with pytest.raises(ValueError, match="page"):
        run_batch(source, output, vllm)
    vllm.LLM.return_value.generate.assert_not_called()
    assert not list(output.glob("*.md"))
