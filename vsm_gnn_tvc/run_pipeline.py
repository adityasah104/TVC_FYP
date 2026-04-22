import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

def run_full_pipeline(args):
    print("=" * 60)
    print("VSM-GNN TVC PIPELINE")
    print("=" * 60)

    if args.step in ['all', 'generate']:
        print("\n[1/6] Generating ACOPF scenarios...")
        from src.scenario_generator import generate_all_scenarios
        generate_all_scenarios()

    if args.step in ['all', 'vsm']:
        print("\n[2/6] Precomputing Voltage Sensitivity Matrices...")
        from src.vsm_module import precompute_all_vsm
        precompute_all_vsm()

    if args.step in ['all', 'augment']:
        print("\n[3/6] Generating N-1 contingency augmentation...")
        from src.augment_n1 import generate_n1_scenarios
        generate_n1_scenarios()

    if args.step in ['all', 'graphs']:
        print("\n[4/6] Building PyG graph objects...")
        from src.graph_builder import build_all_graphs
        build_all_graphs()

        print("      Creating train/val/test splits...")
        from src.dataset import create_splits
        create_splits()

    if args.step in ['all', 'train']:
        print("\n[5/6] Training VSM-GNN model...")
        from src.train import train, HYPERPARAMS
        config = HYPERPARAMS.copy()
        if args.epochs:
            config['n_epochs'] = args.epochs
        if args.hidden:
            config['hidden_dim'] = args.hidden
        train(config)

    if args.step in ['all', 'evaluate']:
        print("\n[6/6] Evaluating on test set...")
        from src.evaluate import evaluate_on_test_set
        evaluate_on_test_set(
            checkpoint_path='checkpoints/best_model.pt',
            results_dir='results'
        )

    print("\nPipeline complete. Results in ./results/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='VSM-GNN TVC Training Pipeline')
    parser.add_argument(
        '--step',
        choices=['all', 'generate', 'vsm', 'augment',
                 'graphs', 'train', 'evaluate'],
        default='all',
        help='Pipeline step to run (default: all)'
    )
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of training epochs')
    parser.add_argument('--hidden', type=int, default=None,
                        help='Override hidden dimension')
    args = parser.parse_args()
    run_full_pipeline(args)
