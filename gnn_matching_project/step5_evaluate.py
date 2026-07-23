"""
Step 5: Evaluate trained model and generate results.
"""

import os
import time
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from collections import Counter

from model import TargetMatchingGNN, compute_matching_loss_and_pred

DATA_DIR = 'data/graphs'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def main():
    # Load
    test_graphs = torch.load(os.path.join(DATA_DIR, 'test_graphs.pt'),
                             weights_only=False)
    ckpt = torch.load(os.path.join('data', 'trained_model.pt'),
                      weights_only=False, map_location=DEVICE)

    model = TargetMatchingGNN(
        node_feat_dim=7, edge_feat_dim=3,
        hidden_dim=128, num_layers=2, dropout=0.2,
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print(f'Test graphs: {len(test_graphs)}')

    # Collect predictions
    all_preds = []
    all_labels = []
    per_graph_acc = []
    times_ms = []

    for graph in tqdm(test_graphs, desc='Evaluating'):
        x = graph['x'].to(DEVICE)
        edge_index = graph['edge_index'].to(DEVICE)
        edge_attr = graph['edge_attr'].to(DEVICE)
        y = graph['y']
        n_obs = graph['n_obs']
        n_targets = graph['n_targets']

        t0 = time.time()
        with torch.no_grad():
            edge_scores, _ = model(x, edge_index, edge_attr, n_obs)
            _, pred = compute_matching_loss_and_pred(
                edge_scores, edge_index, y, n_obs, n_targets)
        elapsed = time.time() - t0

        pred_np = pred.cpu().numpy()
        y_np = y.numpy()
        all_preds.extend(pred_np.tolist())
        all_labels.extend(y_np.tolist())
        per_graph_acc.append(np.mean(pred_np == y_np))
        times_ms.append(elapsed * 1000 / n_obs)

    all_preds_np = np.array(all_preds)
    all_labels_np = np.array(all_labels)

    from sklearn.metrics import precision_score, recall_score, f1_score

    precision = precision_score(all_labels_np, all_preds_np,
                                average='weighted', zero_division=0)
    recall = recall_score(all_labels_np, all_preds_np,
                          average='weighted', zero_division=0)
    f1 = f1_score(all_labels_np, all_preds_np,
                  average='weighted', zero_division=0)
    accuracy = np.mean(all_preds_np == all_labels_np)
    avg_time = np.mean(times_ms)

    print(f'\n{"="*50}')
    print(f'FINAL RESULTS')
    print(f'{"="*50}')
    print(f'Observations: {len(all_labels_np)}')
    print(f'Accuracy:     {accuracy:.4f}')
    print(f'Precision:    {precision:.4f}')
    print(f'Recall:       {recall:.4f}')
    print(f'F1-score:     {f1:.4f}')
    print(f'Avg time:     {avg_time:.2f} ms/obs')
    print(f'{"="*50}')

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(per_graph_acc, bins=20, edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(per_graph_acc), color='red', linestyle='--',
                    label=f'Mean={np.mean(per_graph_acc):.3f}')
    axes[0].set_xlabel('Accuracy')
    axes[0].set_title('Per-Timestep Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    correct = all_preds_np == all_labels_np
    axes[1].bar(['Correct', 'Incorrect'],
                [correct.sum(), (~correct).sum()],
                color=['#2ecc71', '#e74c3c'], alpha=0.8)
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Match Results ({accuracy:.1%} correct)')
    for i, v in enumerate([correct.sum(), (~correct).sum()]):
        axes[1].text(i, v + 50, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join('data', 'evaluation_figures.png'), dpi=150)
    print(f'Figures saved to data/evaluation_figures.png')

    # Save detailed results
    with open(os.path.join('data', 'detailed_results.txt'), 'w') as f:
        f.write(f'Accuracy:  {accuracy:.4f}\n')
        f.write(f'Precision: {precision:.4f}\n')
        f.write(f'Recall:    {recall:.4f}\n')
        f.write(f'F1-score:  {f1:.4f}\n')
        f.write(f'Avg time:  {avg_time:.2f} ms/obs\n')
        f.write(f'Total obs: {len(all_labels_np)}\n')


if __name__ == '__main__':
    main()
