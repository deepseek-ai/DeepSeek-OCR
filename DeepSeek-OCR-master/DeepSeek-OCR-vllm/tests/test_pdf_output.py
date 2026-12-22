"""Run PDF export on a small local document without loading the model."""

import os
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import fitz
import pytest
from PIL import Image

RUNNER = Path(__file__).resolve().parents[1] / "run_dpsk_ocr_pdf.py"


def export_pdf(source, output, text, *, native=False):
    with fitz.open() as pdf:
        pdf.new_page(width=96, height=64)
        pdf.save(source)

    config = SimpleNamespace(
        MODEL_PATH="offline",
        INPUT_PATH=str(source) if native else source.as_posix(),
        OUTPUT_PATH=str(output),
        PROMPT="<image>",
        SKIP_REPEAT=True,
        MAX_CONCURRENCY=1,
        NUM_WORKERS=1,
        CROP_MODE=False,
    )
    generation = SimpleNamespace(text=text + "<｜end▁of▁sentence｜>")
    vllm = MagicMock()
    vllm.LLM.return_value.generate.return_value = [SimpleNamespace(outputs=[generation])]
    modules = {
        "config": config,
        "torch": MagicMock(),
        "deepseek_ocr": MagicMock(),
        "vllm": vllm,
        "vllm.model_executor.models.registry": MagicMock(),
        "process.ngram_norepeat": MagicMock(),
        "process.image_process": MagicMock(),
    }
    with (
        pytest.MonkeyPatch.context() as mp,
        patch.dict(os.environ),
        patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS),
    ):
        for name, module in modules.items():
            mp.setitem(sys.modules, name, module)
        runpy.run_path(str(RUNNER), run_name="__main__")


@pytest.mark.parametrize("name", ["report.PDF", "pdf-notes.v1.pdf", "page.pdf"])
def test_distinct_artifact_names(tmp_path, name):
    source = tmp_path / name
    output = tmp_path / "result"
    export_pdf(source, output, "Page text", native=name == "page.pdf")

    for suffix in ("_det.mmd", ".mmd"):
        assert "Page text" in (output / (source.stem + suffix)).read_text(encoding="utf-8")
    with fitz.open(output / (source.stem + "_layouts.pdf")) as pdf:
        assert len(pdf) == 1


def test_markdown_tracks_each_written_crop(tmp_path):
    output = tmp_path / "result"
    pair = "<|ref|>image<|/ref|><|det|>[[0, 0, 400, 400], [500, 500, 999, 999]]<|/det|>"
    single = "<|ref|>image<|/ref|><|det|>[[0, 0, 999, 999]]<|/det|>"
    text = f"{pair}Middle{single}End{single}"
    export_pdf(tmp_path / "page.pdf", output, text)

    markdown = (output / "page.mmd").read_text(encoding="utf-8")
    links = re.findall(r"!\[\]\((images/[^)]+)\)", markdown)
    assert links == [f"images/0_{i}.jpg" for i in range(4)]
    assert all((output / link).is_file() for link in links)
    assert markdown.index(links[1]) < markdown.index("Middle") < markdown.index(links[2])
    assert markdown.index(links[2]) < markdown.index("End") < markdown.index(links[3])
    assert text in (output / "page_det.mmd").read_text(encoding="utf-8")


def test_unwritable_crop_does_not_shift_the_next_link(tmp_path):
    output = tmp_path / "result"
    empty = "<|ref|>image<|/ref|><|det|>[[0, 0, 0, 0]]<|/det|>"
    valid = "<|ref|>image<|/ref|><|det|>[[0, 0, 999, 999]]<|/det|>"
    export_pdf(tmp_path / "page.pdf", output, f"before{empty}middle{valid}after")

    markdown = (output / "page.mmd").read_text(encoding="utf-8")
    assert "images/0_0.jpg" not in markdown
    assert "middle![](images/0_1.jpg)" in markdown
    assert (output / "images/0_1.jpg").is_file()
