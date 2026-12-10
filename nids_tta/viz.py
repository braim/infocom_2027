"""Paper figures (saved as PDF with embedded TrueType fonts)."""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42   # embed TrueType, no Type 3 fonts
matplotlib.rcParams['ps.fonttype'] = 42

from .config import FIG_DIR


def plot_logit_separation(model, loader, device, title, ax, ylabel='Density'):
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            logits, _, _ = model(x.to(device))
            all_logits.append(logits.cpu().numpy())
            all_y.append(y.numpy())
    logits = np.concatenate(all_logits)
    y = np.concatenate(all_y)
    margin = logits[:, 1] - logits[:, 0]  # attack logit minus benign logit

    ax.hist(margin[y == 0], bins=80, alpha=0.6, color='#2196F3', label='Benign', density=True)
    ax.hist(margin[y == 1], bins=80, alpha=0.6, color='#F44336', label='Attack', density=True)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, label='Decision boundary')
    if title:
        ax.set_title(title, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.legend(fontsize=16)


def visualize_kan_layer(model, layer_idx, feature_names, ax_row, row_title,
                        device, top_k=4):
    encoder = model.encoder
    if not hasattr(encoder, 'layers'):
        return
    layer = encoder.layers[layer_idx]

    with torch.no_grad():
        if hasattr(layer, 'scaled_spline_weight'):
            w = layer.scaled_spline_weight.cpu().numpy()
        elif hasattr(layer, 'spline_weight'):
            w = layer.spline_weight.cpu().numpy()
        else:
            return
        importance = np.sum(np.abs(w), axis=(0, 2))
        top_indices = np.argsort(importance)[-top_k:][::-1]

    for i, (ax, feat_idx) in enumerate(zip(ax_row, top_indices)):
        x_in = torch.zeros(200, w.shape[1], device=device)
        x_in[:, feat_idx] = torch.linspace(-1, 1, 200)
        with torch.no_grad():
            out = layer(x_in).cpu().numpy()

        out_imp = np.sum(np.abs(w[:, feat_idx, :]), axis=-1)
        top_out_idx = np.argsort(out_imp)[-3:][::-1]

        for out_idx in top_out_idx:
            ax.plot(np.linspace(-1, 1, 200), out[:, out_idx], alpha=0.7,
                    label=f'→ h{out_idx}')
        name = feature_names[feat_idx] if feat_idx < len(feature_names) else f'Feature {feat_idx}'
        ax.set_title(f'{name} (imp: {importance[feat_idx]:.2f})', fontsize=15)
        ax.tick_params(labelsize=10)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.set_ylabel(row_title, fontsize=16, fontweight='bold')
            ax.legend(fontsize=14)


def plot_adaptation_trajectory(trajectories, src_name):
    plt.figure(figsize=(10, 5))
    for tgt_name, traj in trajectories.items():
        if traj:
            batches, f1_scores = zip(*traj)
            plt.plot(batches, f1_scores, marker='o', label=f'Target: {tgt_name}')

    title_text = f'CTTA Adaptation Trajectory (Source: {src_name})'
    filename = f'adaptation_trajectory_{src_name.replace("-", "_")}.pdf'

    plt.xlabel('Batches Processed', fontsize=16)
    plt.ylabel('Streaming F1 Score', fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), bbox_inches='tight')
    plt.show()
    plt.close()

    print(f"\n\\begin{{figure}}[htbp]")
    print(f"    \\centering")
    print(f"    \\includegraphics[width=\\textwidth]{{{filename}}}")
    print(f"    \\caption{{{title_text}}}")
    print(f"    \\label{{fig:{filename[:-4]}}}")
    print(f"\\end{{figure}}\n")


def plot_kan_logit_separation(model, model_state, after_state, stream_loader, src_name, tgt_name, device):
    safe_src = src_name.replace('-', '_')
    safe_tgt = tgt_name.replace('-', '_')
    file_before = f'logit_separation_{safe_src}_{safe_tgt}_before.pdf'
    file_after = f'logit_separation_{safe_src}_{safe_tgt}_after.pdf'

    model.load_state_dict(model_state)
    fig_before, ax_before = plt.subplots(figsize=(7, 4))
    plot_logit_separation(model, stream_loader, device, '', ax_before, ylabel='Density (Before)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, file_before), bbox_inches='tight')
    plt.show()
    plt.close()

    model.load_state_dict(after_state)
    fig_after, ax_after = plt.subplots(figsize=(7, 4))
    plot_logit_separation(model, stream_loader, device, '', ax_after, ylabel='Density (After)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, file_after), bbox_inches='tight')
    plt.show()
    plt.close()

    main_title = f'KAN — Logit Separation ({src_name} $\\rightarrow$ {tgt_name})'
    label_base = f'logit_separation_{safe_src}_{safe_tgt}'

    print(f"\n\\begin{{figure}}[htbp]")
    print(f"    \\centering")
    print(f"    \\begin{{subfigure}}[b]{{0.48\\textwidth}}")
    print(f"        \\centering")
    print(f"        \\includegraphics[width=\\textwidth]{{{file_before}}}")
    print(f"        \\caption{{Before CTTA}}")
    print(f"        \\label{{fig:{label_base}_before}}")
    print(f"    \\end{{subfigure}}")
    print(f"    \\hfill")
    print(f"    \\begin{{subfigure}}[b]{{0.48\\textwidth}}")
    print(f"        \\centering")
    print(f"        \\includegraphics[width=\\textwidth]{{{file_after}}}")
    print(f"        \\caption{{After CTTA}}")
    print(f"        \\label{{fig:{label_base}_after}}")
    print(f"    \\end{{subfigure}}")
    print(f"    \\caption{{{main_title}}}")
    print(f"    \\label{{fig:{label_base}}}")
    print(f"\\end{{figure}}\n")


def plot_kan_spline_activations(model, model_state, after_state, feature_names, src_name, tgt_name, device):
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    title_text = f'KAN Spline Activations — Before vs After CTTA ({src_name} $\\rightarrow$ {tgt_name})'
    filename = f'spline_activations_{src_name}_{tgt_name}.pdf'.replace('-', '_')

    hidden_names = [f'Hidden {i}' for i in range(64)]
    model.load_state_dict(model_state)
    visualize_kan_layer(model, 0, feature_names, axes[0], 'First Layer (Before)', device, top_k=4)
    visualize_kan_layer(model, -1, hidden_names,  axes[1], 'Last Layer (Before)',  device, top_k=4)
    model.load_state_dict(after_state)
    visualize_kan_layer(model, 0, feature_names, axes[2], 'First Layer (After)', device, top_k=4)
    visualize_kan_layer(model, -1, hidden_names,  axes[3], 'Last Layer (After)',  device, top_k=4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), bbox_inches='tight')
    plt.show()
    plt.close()

    print(f"\n\\begin{{figure}}[htbp]")
    print(f"    \\centering")
    print(f"    \\includegraphics[width=\\textwidth]{{{filename}}}")
    print(f"    \\caption{{{title_text}}}")
    print(f"    \\label{{fig:{filename[:-4]}}}")
    print(f"\\end{{figure}}\n")


def run_all_visualizations(model_state, model, stream_loader, pool_loader,
                           src_name, tgt_name, device, feature_names, trajectories=None):
    print(f"\n--- Running KAN Visualizations: {src_name} -> {tgt_name} ---")
    after_state = {k: v.clone() for k, v in model.state_dict().items()}
    RUNALL= True
    try:
        # 1. Logit Separation (one selected target)
        if tgt_name == 'UNSW-NB15' or RUNALL:
            plot_kan_logit_separation(model, model_state, after_state, stream_loader, src_name, tgt_name, device)

        # 2. KAN Spline Activations (one selected target)
        if tgt_name == 'CICIDS2018' or RUNALL:
            plot_kan_spline_activations(model, model_state, after_state, feature_names, src_name, tgt_name, device)

        if (src_name == 'CICIDS2018' or RUNALL) and trajectories is not None:
            plot_adaptation_trajectory(trajectories, src_name)

    except Exception as e:
        print(f"Visualization skipped or failed: {e}")
    finally:
        model.load_state_dict(after_state)
