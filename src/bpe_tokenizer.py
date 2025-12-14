import re
import random
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple
from src.base_tokenizer import BaseTokenizer
from tqdm import tqdm


class BPETokenizer(BaseTokenizer):
    """
    A Byte Pair Encoding (BPE) tokenizer implementation.
    This class provides all the necessary functionality to train a BPE model from
    a corpus and then use it to encode and decode text. The implementation is
    domain-agnostic and includes support for both sub-word tokenization and
    the learning of bigram (two-word) merges. Reproducibility is ensured
    through fixed random seeds.
    """

    def __init__(self, vocab_size: int = 10000):
        """
        Initializes the BPETokenizer instance.

        Args:
            vocab_size (int): The target maximum vocabulary size for the tokenizer.
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.space_token = "_"
        # Stores the learned sub-word merge rules, mapping a pair to its rank (priority).
        self.merges = {}
        # Stores the learned bigram merge rules, mapping a pair of word-tokens to a single merged token.
        self.bigram_merges = {}

        # CRITICAL: Ensure the space token itself is part of the vocabulary from the start.
        if self.space_token not in self.token_to_id:
            new_id = len(self.token_to_id)
            self.token_to_id[self.space_token] = new_id
            self.id_to_token[new_id] = self.space_token

    def train(self, texts: List[str], num_bigrams: int = 100) -> None:
        """
        Trains the tokenizer on a list of texts. This method orchestrates the entire
        training process, including sub-word and bigram learning.

        Args:
            texts (List[str]): The corpus to train on, one string per document.
            num_bigrams (int): The number of top word-level bigrams to learn.
        """
        # --- 1. Reproducibility Insurance ---
        random.seed(42)
        np.random.seed(42)

        # --- 2. Core Training Process ---
        print("Starting tokenizer training...")
        self._initialize_char_vocab(texts)
        word_freqs = self._build_word_freqs(texts)
        print(f"Initial vocab size: {self.get_vocab_size()}, Unique words: {len(word_freqs)}")

        print("Performing sub-word merges...")
        self._subword_merge_loop(word_freqs)
        print(f"Vocab size after sub-word merges: {self.get_vocab_size()}")

        if num_bigrams > 0:
            print("Performing bigram merges...")
            self._bigram_merge_loop(texts, num_bigrams)
            print(f"Final vocab size after bigrams: {self.get_vocab_size()}")

        # --- 3. Guarantee at least one bigram if requested ---
        if num_bigrams > 0:
            assert len(self.bigram_merges) > 0, "Training failed: No bigrams were learned."

        print("Training complete.")

    def encode(self, text: str) -> List[int]:
        """
        Encodes a raw text string into a list of token IDs.

        This process involves splitting the text into words, decomposing each word
        into known sub-tokens, applying bigram merges, and finally converting
        the string tokens to their integer IDs.
        """
        if not text:
            return []

        words = text.strip().split()
        if not words:
            return []

        # Decompose each word into its constituent sub-tokens
        final_tokens = []
        for word in words:
            sub_tokens = self._decompose_word(word)
            final_tokens.extend(sub_tokens)

        # Apply bigram merges on the sequence of word-tokens
        final_tokens = self._apply_bigram_merges(final_tokens)

        # Convert string tokens to integer IDs
        unknown_token_id = self.token_to_id["[UNK]"]
        return [self.token_to_id.get(token, unknown_token_id) for token in final_tokens]

    def decode(self, token_ids: List[int]) -> str:
        """
        Decodes a list of token IDs back into a human-readable text string.
        """
        string_tokens = [self.id_to_token.get(t_id, "") for t_id in token_ids]
        text_with_spaces = "".join(string_tokens).replace(self.space_token, " ")
        # Consolidate multiple spaces into one for clean output
        return re.sub(r'\s+', ' ', text_with_spaces).strip()

    # --- Internal Helper Methods: Core Logic ---

    def _decompose_word(self, word: str) -> List[str]:
        """
        Applies learned BPE rules to decompose a single word into a list of known sub-tokens.
        This is the core of the encoding logic.
        """
        # If the entire word (e.g., "the_") is already a single token, use it directly.
        word_with_space = word + self.space_token
        if word_with_space in self.token_to_id:
            return [word_with_space]

        # Otherwise, break it down character by character and apply merges.
        tokens = list(word) + [self.space_token]
        while len(tokens) > 1:
            # Find the highest-priority (lowest rank) merge rule applicable to the current tokens.
            pairs = set(zip(tokens, tokens[1:]))
            best_pair = min(pairs, key=lambda pair: self.merges.get(pair, float('inf')))

            # If no known mergeable pairs are left, the decomposition is complete.
            if best_pair not in self.merges:
                break

            # Merge the best pair into a new token list.
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                    new_tokens.append("".join(best_pair))
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def _apply_bigram_merges(self, tokens: List[str]) -> List[str]:
        """Applies the learned bigram merges to a list of word-tokens."""
        if not self.bigram_merges:
            return tokens

        final_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1:
                pair = (tokens[i], tokens[i + 1])
                if pair in self.bigram_merges:
                    final_tokens.append(self.bigram_merges[pair])
                    i += 2
                    continue
            final_tokens.append(tokens[i])
            i += 1
        return final_tokens

    # --- Internal Helper Methods: Training Sub-routines ---

    def _initialize_char_vocab(self, texts: List[str]):
        """Builds the initial vocabulary from all unique characters in the training corpus."""
        alphabet = set("".join(texts))
        for char in sorted(list(alphabet)):
            if char not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[char] = new_id
                self.id_to_token[new_id] = char

    def _build_word_freqs(self, texts: List[str]) -> Counter:
        """Creates an efficient word frequency dictionary for training."""
        word_tuples = []
        for text in texts:
            words = text.strip().split()
            for word in words:
                if word:
                    # Each word is represented as a tuple of its characters plus the space token.
                    word_tuples.append(tuple(word) + (self.space_token,))
        return Counter(word_tuples)

    def _get_pair_stats(self, word_freqs: Dict[Tuple[str, ...], int]) -> Counter:
        """Counts all adjacent token pairs from the word frequency map."""
        pair_counts = Counter()
        for word_tuple, freq in word_freqs.items():
            if len(word_tuple) >= 2:
                for i in range(len(word_tuple) - 1):
                    pair_counts[(word_tuple[i], word_tuple[i + 1])] += freq
        return pair_counts

    def _merge_word_freqs(self, pair: Tuple[str, str], new_token: str,
                          word_freqs: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
        """Creates a new word frequency map with the best pair merged."""
        new_word_freqs = {}
        for word_tuple, freq in word_freqs.items():
            new_word_list = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) == pair:
                    new_word_list.append(new_token)
                    i += 2
                else:
                    new_word_list.append(word_tuple[i])
                    i += 1
            new_word_freqs[tuple(new_word_list)] = freq
        return new_word_freqs

    def _subword_merge_loop(self, word_freqs: Dict[Tuple[str, ...], int]):
        """The main BPE merge loop for learning sub-word tokens."""
        num_merges_needed = self.vocab_size - len(self.token_to_id)
        if num_merges_needed <= 0:
            return

        for i in tqdm(range(num_merges_needed), desc="Sub-word Merges"):
            pair_stats = self._get_pair_stats(word_freqs)
            if not pair_stats:
                print("Stopping early: No more pairs to merge.")
                break

            best_pair = max(pair_stats, key=pair_stats.get)
            self.merges[best_pair] = i

            new_token_str = "".join(best_pair)
            if new_token_str not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[new_token_str] = new_id
                self.id_to_token[new_id] = new_token_str

            word_freqs = self._merge_word_freqs(best_pair, new_token_str, word_freqs)

    def _bigram_merge_loop(self, texts: List[str], num_bigrams: int):
        """Finds and learns the most common word-level bigrams."""
        bigram_counts = Counter()
        for text in tqdm(texts, desc="Counting Bigrams"):
            # We use encode to get the correct word-level tokens
            token_ids = self.encode(text)
            word_tokens = [self.id_to_token.get(t_id, "") for t_id in token_ids]

            # Filter out control characters before counting pairs
            word_tokens = [wt for wt in word_tokens if wt and not (wt in self.special_tokens)]

            if len(word_tokens) >= 2:
                for i in range(len(word_tokens) - 1):
                    # We only want to merge full word-tokens, which end in the space marker
                    if self.space_token not in word_tokens[i] or self.space_token not in word_tokens[i + 1]:
                        continue
                    bigram_counts[(word_tokens[i], word_tokens[i + 1])] += 1

        for bigram, count in bigram_counts.most_common(num_bigrams):
            new_bigram_token_str = "".join(bigram)
            if new_bigram_token_str not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[new_bigram_token_str] = new_id
                self.id_to_token[new_id] = new_bigram_token_str
            self.bigram_merges[bigram] = new_bigram_token_str

    def add_tokens(self, tokens: List[str]):
        """
        Adds custom tokens to the vocabulary, useful for seeding.
        """
        for token in tokens:
            if token not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[token] = new_id
                self.id_to_token[new_id] = token

