"""
Visualización de resultados de minería de subgrafos frecuentes.
"""
import matplotlib.pyplot as plt
import networkx as nx
from typing import List
from fsm_algorithm import SubgraphPattern


def visualize_pattern(pattern: SubgraphPattern, ax=None, title: str = ""):
    """
    Dibuja un único patrón como grafo.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    
    G = nx.Graph()
    for u, v, lu, lv in pattern.edges:
        G.add_node(u, label=lu)
        G.add_node(v, label=lv)
        G.add_edge(u, v)
    
    pos = nx.spring_layout(G, seed=42)
    labels = {n: G.nodes[n]['label'] for n in G.nodes()}
    
    # Colorear nodos según etiqueta
    unique_labels = sorted(set(labels.values()))
    color_map = plt.cm.Set3
    label_to_color = {
        lab: color_map(i / max(len(unique_labels), 1))
        for i, lab in enumerate(unique_labels)
    }
    node_colors = [label_to_color[labels[n]] for n in G.nodes()]
    
    nx.draw(
        G, pos,
        ax=ax,
        with_labels=True,
        labels=labels,
        node_color=node_colors,
        node_size=800,
        font_size=12,
        font_weight='bold',
        edge_color='gray',
        width=2
    )
    
    if title:
        ax.set_title(title, fontsize=11)
    ax.set_axis_off()


def visualize_top_patterns(patterns: List[SubgraphPattern], output_path: str = None):
    """
    Visualiza los top patrones frecuentes en una grilla.
    """
    n = len(patterns)
    if n == 0:
        print("[VIS] No hay patrones para visualizar")
        return
    
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    
    if n == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()
    
    for i, pattern in enumerate(patterns):
        title = f"#{i+1} | soporte={pattern.support} | {pattern.size} aristas"
        visualize_pattern(pattern, ax=axes[i], title=title)
    
    # Ocultar ejes sobrantes
    for j in range(len(patterns), len(axes)):
        axes[j].set_axis_off()
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches='tight')
        print(f"[VIS] Visualización guardada en {output_path}")
    
    plt.show()


def print_patterns_summary(patterns: List[SubgraphPattern]):
    """
    Imprime un resumen tabular de los patrones.
    """
    print("\n" + "=" * 70)
    print(f"{'Rank':<6}{'Soporte':<12}{'Aristas':<12}{'Etiquetas':<30}")
    print("=" * 70)
    
    for i, p in enumerate(patterns, 1):
        labels_str = " - ".join(
            sorted(set(
                lab for edge in p.edges for lab in (edge[2], edge[3])
            ))
        )
        print(f"{i:<6}{p.support:<12}{p.size:<12}{labels_str:<30}")
    
    print("=" * 70 + "\n")