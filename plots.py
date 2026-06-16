"""
Genera las figuras del informe IEEE a partir de los CSV producidos por bench.py.

Uso:
    python plots.py

Lee:
    results/bench_totals.csv
    results/bench_levels.csv

Genera (en results/figures/):
    fig_scaling_time.png          tiempo total vs n_nodes, CPU y GPU, paneles por k
    fig_speedup.png                speedup (T_cpu/T_gpu) vs n_nodes
    fig_embeddings_explosion.png  embeddings por nivel, escala log
    fig_memory.png                  memoria pico (CPU RAM vs GPU VRAM) vs n_nodes
    fig_oom_threshold.png          tiempo/memoria GPU vs densidad, punto de OOM
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
FIG_DIR = os.path.join(RESULTS_DIR, 'figures')


def load_data():
    totals_path = os.path.join(RESULTS_DIR, 'bench_totals.csv')
    levels_path = os.path.join(RESULTS_DIR, 'bench_levels.csv')
    totals = pd.read_csv(totals_path)
    levels = pd.read_csv(levels_path) if os.path.exists(levels_path) else pd.DataFrame()
    return totals, levels


def fig_scaling_time(totals: pd.DataFrame):
    ok = totals[totals['status'] == 'ok']
    edge_probs = sorted(ok['edge_prob'].unique())
    edge_prob_ref = edge_probs[len(edge_probs) // 2]
    subset = ok[ok['edge_prob'] == edge_prob_ref]

    ks = sorted(subset['k'].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(6 * len(ks), 5), squeeze=False)
    axes = axes[0]

    for ax, k in zip(axes, ks):
        for backend, marker, color in [('cpu', 'o', 'steelblue'), ('gpu', 's', 'darkorange')]:
            d = subset[(subset['k'] == k) & (subset['backend'] == backend)].sort_values('n_nodes')
            if len(d) == 0:
                continue
            ax.plot(d['n_nodes'], d['total_time_s'], marker=marker, label=backend.upper(), color=color, linewidth=2)
        ax.set_xlabel('Número de nodos')
        ax.set_ylabel('Tiempo total (s)')
        ax.set_title(f'k={k}, edge_prob={edge_prob_ref}')
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend()

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_scaling_time.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  guardado: {out}")


def fig_speedup(totals: pd.DataFrame):
    ok = totals[totals['status'] == 'ok']
    edge_probs = sorted(ok['edge_prob'].unique())
    edge_prob_ref = edge_probs[len(edge_probs) // 2]
    subset = ok[ok['edge_prob'] == edge_prob_ref]

    fig, ax = plt.subplots(figsize=(7, 5))
    for k in sorted(subset['k'].unique()):
        cpu_d = subset[(subset['k'] == k) & (subset['backend'] == 'cpu')].set_index('n_nodes')['total_time_s']
        gpu_d = subset[(subset['k'] == k) & (subset['backend'] == 'gpu')].set_index('n_nodes')['total_time_s']
        common = sorted(set(cpu_d.index) & set(gpu_d.index))
        if not common:
            continue
        speedup = [cpu_d[n] / gpu_d[n] for n in common]
        ax.plot(common, speedup, marker='o', label=f'k={k}', linewidth=2)

    ax.axhline(1.0, color='red', linestyle='--', alpha=0.7, label='speedup = 1 (punto de cruce)')
    ax.set_xlabel('Número de nodos')
    ax.set_ylabel('Speedup (T_CPU / T_GPU)')
    ax.set_title(f'Speedup GPU sobre CPU (edge_prob={edge_prob_ref})')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_speedup.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  guardado: {out}")


def fig_embeddings_explosion(levels: pd.DataFrame, totals: pd.DataFrame):
    if levels.empty:
        print("  [omitido] no hay bench_levels.csv")
        return
    ok_runs = totals[totals['status'] == 'ok']
    n_nodes_ref = ok_runs['n_nodes'].max()
    run_ids = ok_runs[ok_runs['n_nodes'] == n_nodes_ref]['run_id'].unique()
    subset = levels[levels['run_id'].isin(run_ids)]

    fig, ax = plt.subplots(figsize=(7, 5))
    for backend, color, marker in [('cpu', 'steelblue', 'o'), ('gpu', 'darkorange', 's')]:
        d = subset[subset['backend'] == backend].groupby('level')['embeddings_count'].mean()
        if len(d) == 0:
            continue
        ax.plot(d.index, d.values, marker=marker, label=backend.upper(), color=color, linewidth=2)

    ax.set_xlabel('Nivel (número de aristas del patrón)')
    ax.set_ylabel('Embeddings (escala log)')
    ax.set_title(f'Explosión combinatoria de embeddings (n_nodes={n_nodes_ref})')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_embeddings_explosion.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  guardado: {out}")


def fig_memory(totals: pd.DataFrame):
    ok = totals[totals['status'] == 'ok']
    edge_probs = sorted(ok['edge_prob'].unique())
    edge_prob_ref = edge_probs[len(edge_probs) // 2]
    k_ref = sorted(ok['k'].unique())[0]
    subset = ok[(ok['edge_prob'] == edge_prob_ref) & (ok['k'] == k_ref)]

    fig, ax = plt.subplots(figsize=(7, 5))
    for backend, color, marker in [('cpu', 'steelblue', 'o'), ('gpu', 'darkorange', 's')]:
        d = subset[subset['backend'] == backend].sort_values('n_nodes')
        if len(d) == 0:
            continue
        ax.plot(d['n_nodes'], d['peak_mem_mb'], marker=marker, label=f'{backend.upper()} (pico)', color=color, linewidth=2)

    ax.set_xlabel('Número de nodos')
    ax.set_ylabel('Memoria pico (MB)')
    ax.set_title(f'Uso de memoria: RAM (CPU) vs VRAM (GPU), k={k_ref}, edge_prob={edge_prob_ref}')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_memory.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  guardado: {out}")


def fig_oom_threshold(totals: pd.DataFrame):
    gpu_rows = totals[totals['backend'] == 'gpu']
    if gpu_rows.empty:
        print("  [omitido] no hay corridas GPU")
        return

    n_nodes_ref = gpu_rows['n_nodes'].max()
    subset = gpu_rows[gpu_rows['n_nodes'] == n_nodes_ref].sort_values('edge_prob')
    if len(subset) < 2:
        print("  [omitido] muy pocos puntos de densidad para graficar umbral de OOM")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ok_subset = subset[subset['status'] == 'ok']
    oom_subset = subset[subset['status'] == 'oom']

    axes[0].plot(ok_subset['edge_prob'], ok_subset['total_time_s'], marker='o', color='darkorange', linewidth=2)
    if len(oom_subset) > 0 and len(ok_subset) > 0:
        axes[0].scatter(oom_subset['edge_prob'], [ok_subset['total_time_s'].max()] * len(oom_subset),
                         marker='x', color='red', s=120, label='OOM', zorder=5)
    axes[0].set_xlabel('Probabilidad de arista (densidad)')
    axes[0].set_ylabel('Tiempo GPU (s)')
    axes[0].set_title(f'Tiempo vs densidad (n_nodes={n_nodes_ref})')
    axes[0].grid(True, alpha=0.3)
    if len(oom_subset) > 0:
        axes[0].legend()

    axes[1].plot(ok_subset['edge_prob'], ok_subset['peak_mem_mb'], marker='s', color='crimson', linewidth=2)
    axes[1].set_xlabel('Probabilidad de arista (densidad)')
    axes[1].set_ylabel('VRAM pico (MB)')
    axes[1].set_title('Consumo de VRAM vs densidad')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_oom_threshold.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  guardado: {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    totals, levels = load_data()

    print("Generando figuras...")
    fig_scaling_time(totals)
    fig_speedup(totals)
    fig_embeddings_explosion(levels, totals)
    fig_memory(totals)
    fig_oom_threshold(totals)
    print(f"\n[OK] Figuras en {FIG_DIR}/")


if __name__ == "__main__":
    main()
