import torch
from transformers import LogitsProcessor
from typing import List


class NoRepeatNGramLogitsProcessor(LogitsProcessor):

    def __init__(self, ngram_size: int, window_size: int = 100, whitelist_token_ids: set = None):
        if not isinstance(ngram_size, int) or ngram_size <= 0:
            raise ValueError(f"`ngram_size` has to be a strictly positive integer, but is {ngram_size}")
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError(f"`window_size` has to be a strictly positive integer, but is {window_size}")
        self.ngram_size = ngram_size
        self.window_size = window_size
        self.whitelist_token_ids = whitelist_token_ids or set()
    
    def __call__(self, input_ids: List[int], scores: torch.FloatTensor) -> torch.FloatTensor:
        if len(input_ids) < self.ngram_size:
            return scores
        
        search_start = max(0, len(input_ids) - self.window_size)
        prefix_size = self.ngram_size - 1
        if prefix_size == 0:
            # Every token in the window completes the empty unigram prefix.
            banned_tokens = set(input_ids[search_start:])
        else:
            prefix = input_ids[-prefix_size:]
            banned_tokens = set()
            for i in range(search_start, len(input_ids) - prefix_size):
                if input_ids[i] == prefix[0] and input_ids[i:i + prefix_size] == prefix:
                    banned_tokens.add(input_ids[i + prefix_size])

        banned_tokens.difference_update(self.whitelist_token_ids)
        
        if banned_tokens:
            scores = scores.clone()
            for token in banned_tokens:
                scores[token] = -float("inf")
        
        return scores
