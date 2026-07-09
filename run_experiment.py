#!/usr/bin/env python3
"""
Run full experiment: train, evaluate, and produce results.
"""
import argparse
from train import train
from evaluate import evaluate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'evaluate', 'full'], default='full',
                        help='Run training only, evaluation only, or full pipeline')
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    parser.add_argument('--model', default='checkpoints/best_model.pt', help='Path to model weights')
    parser.add_argument('--results', default='results.csv', help='Output results file')
    args = parser.parse_args()

    if args.mode in ['train', 'full']:
        print("Starting training...")
        model_path = train(args.config, args.model)
        print(f"Model saved to {model_path}")

    if args.mode in ['evaluate', 'full']:
        print("Starting evaluation...")
        evaluate(args.config, args.model, args.results)
        print("Evaluation complete.")

if __name__ == "__main__":
    main()