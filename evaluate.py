import argparse
import torch
import pickle
import os
from torch.utils.data import DataLoader
from train_ner import NERModel, NERDataset, collate_fn, evaluate_model, read_ner_data


def run_evaluation(tokenizer_path, test_data, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Tokenizer
    print(f"📂 Loading Tokenizer: {tokenizer_path}")
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)

    # 2. Load Data
    print(f"📂 Loading Test Data: {test_data}")
    texts, labels = read_ner_data(test_data)
    dataset = NERDataset(texts, labels, tokenizer)
    dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)

    # 3. Initialize Model & Load Weights
    # Use real vocab size from tokenizer
    real_vocab_size = len(tokenizer.token_to_id)
    print(f"🧠 Initializing Model (Vocab Size: {real_vocab_size})...")

    model = NERModel(real_vocab_size, num_classes=2)
    model.to(device)

    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return

    print(f"🔄 Loading Weights from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 4. Run Evaluation
    print("🚀 Starting Evaluation...")
    metrics = evaluate_model(model, dataloader, device)

    print("\n📈 Final Results:")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1 Score:  {metrics['f1']:.4f}")
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, help="Path to trained tokenizer pkl")
    parser.add_argument("--test_data", required=True, help="Path to tagged test data")
    parser.add_argument("--model", required=True, help="Path to trained model .pt file")
    args = parser.parse_args()

    run_evaluation(args.tokenizer, args.test_data, args.model)