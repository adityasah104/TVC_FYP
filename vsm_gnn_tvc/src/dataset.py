import torch
import os
import numpy as np
from torch_geometric.data import Dataset
from sklearn.model_selection import train_test_split
import json


class ACOPFGraphDataset(Dataset):
    """
    PyTorch Geometric Dataset for VSM-augmented ACOPF graphs.
    Loads pre-built .pt graph files.
    """

    def __init__(self, graph_dir='data/graphs', split='train',
                 splits_dir='data/splits', case_filter=None):
        """
        Args:
            graph_dir: directory containing .pt graph files
            split: 'train', 'val', or 'test'
            splits_dir: directory for split index files
            case_filter: list of case names to include, e.g. ['case14', 'case118']
                         If None, all cases are included.
        """
        super().__init__()
        self.graph_dir = graph_dir
        self.split = split

        # Load or create splits
        split_file = os.path.join(splits_dir, f'{split}_indices.json')
        if not os.path.exists(split_file):
            create_splits(graph_dir, splits_dir)

        with open(split_file, 'r') as f:
            indices = json.load(f)

        all_files = sorted([
            f for f in os.listdir(graph_dir) if f.endswith('_graph.pt')
        ])

        if case_filter is not None:
            all_files = [f for f in all_files
                         if any(c in f for c in case_filter)]

        self.file_list = [all_files[i] for i in indices
                          if i < len(all_files)]

    def len(self):
        return len(self.file_list)

    def get(self, idx):
        fname = self.file_list[idx]
        path = os.path.join(self.graph_dir, fname)
        return torch.load(path, weights_only=False)


def create_splits(graph_dir='data/graphs', splits_dir='data/splits',
                  train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
                  seed=42):
    """
    Create stratified train/val/test splits, stratified by case name
    to ensure each case is represented proportionally in each split.
    """
    os.makedirs(splits_dir, exist_ok=True)
    all_files = sorted([
        f for f in os.listdir(graph_dir) if f.endswith('_graph.pt')
    ])

    # Group by case name
    case_groups = {}
    for i, fname in enumerate(all_files):
        for case in ['case14', 'case30', 'case57', 'case118']:
            if case in fname:
                case_groups.setdefault(case, []).append(i)
                break

    train_idx, val_idx, test_idx = [], [], []
    rng = np.random.default_rng(seed)

    for case, indices in case_groups.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx.extend(indices[:n_train].tolist())
        val_idx.extend(indices[n_train:n_train + n_val].tolist())
        test_idx.extend(indices[n_train + n_val:].tolist())

    for name, idx_list in [('train', train_idx),
                            ('val', val_idx),
                            ('test', test_idx)]:
        with open(os.path.join(splits_dir, f'{name}_indices.json'), 'w') as f:
            json.dump(sorted(idx_list), f)

    print(f"Splits: train={len(train_idx)}, val={len(val_idx)}, "
          f"test={len(test_idx)}")


if __name__ == '__main__':
    create_splits()
    ds = ACOPFGraphDataset(split='train')
    print(f"Train dataset size: {len(ds)}")
    sample = ds[0]
    print(f"Sample: x={sample.x.shape}, edges={sample.edge_index.shape}, "
          f"edge_attr={sample.edge_attr.shape}")
    print(f"Mode label: {sample.y_mode}, "
          f"VSM eigvals: {sample.vsm_eigvals}")

