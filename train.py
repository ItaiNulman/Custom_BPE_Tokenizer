import os
import argparse
from src.bpe_tokenizer import BPETokenizer


def train_and_save(data_path, save_path, vocab_size):
    """
    Trains a BPE tokenizer on a given corpus and saves it to disk.
    """
    print(f"🚀 Training BPE Tokenizer on {data_path}...")
    print(f"   Config: Target Vocab Size={vocab_size}")

    # 1. Load Data
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    with open(data_path, 'r', encoding='utf-8') as f:
        # Read all lines into a list, as expected by the tokenizer
        corpus = f.readlines()

    # 2. Initialize & Train
    # We only pass vocab_size to __init__ as per your implementation
    tokenizer = BPETokenizer(vocab_size=vocab_size)

    # Train the tokenizer (num_bigrams defaults to 100 in your class)
    tokenizer.train(corpus)

    # 3. Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    print(f"✅ Tokenizer saved successfully to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Custom BPE Tokenizer")

    parser.add_argument("--data", type=str, required=True,
                        help="Path to training corpus (txt file)")

    parser.add_argument("--output", type=str, default="tokenizers/my_bpe.pkl",
                        help="Output path for the saved tokenizer (.pkl)")

    parser.add_argument("--vocab_size", type=int, default=5000,
                        help="Target vocabulary size")

    args = parser.parse_args()

    train_and_save(args.data, args.output, args.vocab_size)