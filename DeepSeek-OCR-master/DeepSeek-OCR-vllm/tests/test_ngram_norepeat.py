"""Run the vLLM logits processor directly on CPU without loading OCR weights."""

import importlib.util
from pathlib import Path

import torch


SOURCE = Path(__file__).resolve().parents[1] / "process" / "ngram_norepeat.py"
spec = importlib.util.spec_from_file_location("ngram_norepeat", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Processor = module.NoRepeatNGramLogitsProcessor


def test_unigram_uses_only_the_active_window_and_respects_whitelist():
    processor = Processor(ngram_size=1, window_size=3, whitelist_token_ids={5})
    scores = torch.arange(8, dtype=torch.float32)
    original = scores.clone()
    actual = processor([7, 3, 5, 3], scores)
    expected = original.clone()
    expected[3] = -torch.inf
    assert torch.equal(actual, expected)
    assert torch.equal(scores, original)


def test_unigram_after_the_first_token():
    scores = torch.zeros(3)
    processor = Processor(ngram_size=1)
    assert processor([], scores) is scores
    assert processor([2], scores).tolist() == [0.0, 0.0, -torch.inf]


def test_longer_ngrams_still_match_the_full_prefix():
    scores = torch.zeros(8)
    processor = Processor(ngram_size=3, window_size=8)
    # The first (1, 2, 7) is outside the window. Both 3 and 4 complete it inside.
    actual = processor([1, 2, 7, 1, 2, 3, 1, 2, 4, 1, 2], scores)
    assert torch.isneginf(actual).nonzero().flatten().tolist() == [3, 4]
    assert processor([1, 2, 3, 1, 4], scores) is scores
