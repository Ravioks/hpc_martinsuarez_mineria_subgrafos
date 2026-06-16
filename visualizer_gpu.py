"""
Visualización de resultados para la versión GPU.
Construye los grafos de los top patrones desde su forma canónica.
"""
import matplotlib.pyplot as plt
import networkx as nx
import cudf
from typing import List


def reconstruct_pattern_graph(canonical_form: str, label_map_inv: dict, embeddings_df: cudf.DataFrame, pattern_id: int):
    """
    Reconstruye el grafo de un patrón a partir de uno de sus embeddings.
    
    Estrategia: tomamos el primer embedding del patrón, vemos qué nodos tiene
    (con sus posiciones) y reconstruimos el subgrafo a partir de las aristas
    que existen entre esos nodos.
    """
    # Filtrar embeddings de este patrón
    pat_embs = embeddings_df[embeddings_df['pattern_id'] == pattern_id]
    
    if len(pat_embs) == 0:
        return None
    
    # Tomar el primer embedding
    first_emb_id = pat_embs['embedding_id'].iloc[0]
    first_emb = pat_embs[pat_embs['embedding_id'] == first_emb_id].to_pandas()
    
    return first_emb


def visualize_top_gpu_patterns(
    patterns_df: cudf.DataFrame,
    embeddings_df: cudf.DataFrame,
    edges_df: cudf.DataFrame,
    nodes_df: cudf.DataFrame,
    label_map: dict,
    output_path: str = 'top_patterns_gpu_full.png',
    top_n: int = 6
):
    """
    Visualiza los top patrones reconstruyéndolos desde sus embeddings.
    """
    inv_map = {v: k for k, v in label_map.items()}
    
    # Top patrones por soporte
    top_patterns = patterns_df.sort_values('support', ascending=False).head(top_n).to_pandas()
    
    if len(top_patterns) == 0:
        print("[VIS] No hay patrones para visualizar")
        return
    
    # Pasar a CPU para visualizar (matplotlib no es GPU-aware)
    embeddings_pd = embeddings_df.to_pandas()
    edges_pd = edges_df.to_pandas()
    nodes_pd = nodes_df.to_pandas()
    
    # Construir un set de aristas para lookup rápido
    edge_set = set()
    for _, row in edges_pd.iterrows():
        edge_set.add((min(row['source'], row['destination']), max(row['source'], row['destination'])))
    
    # Mapeo node_id → label original (string)
    node_label = dict(zip(nodes_pd['node_id'], nodes_pd['label']))
    
    n = len(top_patterns)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    if n == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()
    
    for i, pat in enumerate(top_patterns.itertuples()):
        # Tomar el primer embedding de este patrón
        emb_subset = embeddings_pd[embeddings_pd['pattern_id'] == pat.pattern_id]
        if len(emb_subset) == 0:
            continue
        
        first_emb_id = emb_subset['embedding_id'].iloc[0]
        emb = emb_subset[emb_subset['embedding_id'] == first_emb_id].sort_values('position')
        nodes_in_emb = emb['node_id'].tolist()
        
        # Construir el subgrafo: nodos del embedding + aristas que existen entre ellos
        G = nx.Graph()
        for nid in nodes_in_emb:
            G.add_node(nid, label=node_label[nid])
        
        for u in nodes_in_emb:
            for v in nodes_in_emb:
                if u >= v:
                    continue
                if (u, v) in edge_set:
                    G.add_edge(u, v)
        
        # Layout y dibujado
        pos = nx.spring_layout(G, seed=42)
        labels_dict = {n: G.nodes[n]['label'] for n in G.nodes()}
        
        unique_labels = sorted(set(labels_dict.values()))
        color_map = plt.cm.Set3
        label_to_color = {
            lab: color_map(i / max(len(unique_labels), 1))
            for i, lab in enumerate(unique_labels)
        }
        node_colors = [label_to_color[labels_dict[n]] for n in G.nodes()]
        
        nx.draw(
            G, pos, ax=axes[i],
            with_labels=True, labels=labels_dict,
            node_color=node_colors, node_size=900,
            font_size=12, font_weight='bold',
            edge_color='gray', width=2
        )
        
        # Decodificar canonical form para el título
        labels_str = '-'.join(inv_map[int(x)] for x in pat.canonical_form.split('-'))
        axes[i].set_title(
            f"#{i+1} | soporte={pat.support}\n{labels_str}",
            fontsize=10
        )
        axes[i].set_axis_off()
    
    for j in range(len(top_patterns), len(axes)):
        axes[j].set_axis_off()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    print(f"[VIS] Visualización guardada en {output_path}")
    plt.close()


def plot_level_metrics(level_metrics: List[dict], output_path: str = 'level_metrics.png'):
    """
    Genera un gráfico mostrando cómo evolucionan métricas por nivel:
      - Número de patrones frecuentes
      - Número de embeddings
      - Tiempo de ejecución
    """
    if not level_metrics:
        return
    
    levels = [m['level'] for m in level_metrics]
    n_patterns = [m['patterns_count'] for m in level_metrics]
    n_embeddings = [m['embeddings_count'] for m in level_metrics]
    times = [m['time_s'] for m in level_metrics]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Gráfico 1: patrones frecuentes
    axes[0].bar(levels, n_patterns, color='steelblue', edgecolor='black')
    axes[0].set_xlabel('Nivel (número de aristas)')
    axes[0].set_ylabel('Patrones frecuentes')
    axes[0].set_title('Patrones frecuentes por nivel')
    axes[0].set_xticks(levels)
    for i, v in enumerate(n_patterns):
        axes[0].text(levels[i], v, str(v), ha='center', va='bottom')
    
    # Gráfico 2: embeddings (escala log porque crecen exponencial)
    axes[1].bar(levels, n_embeddings, color='coral', edgecolor='black')
    axes[1].set_xlabel('Nivel (número de aristas)')
    axes[1].set_ylabel('Embeddings (escala log)')
    axes[1].set_title('Explosión combinatoria de embeddings')
    axes[1].set_yscale('log')
    axes[1].set_xticks(levels)
    for i, v in enumerate(n_embeddings):
        axes[1].text(levels[i], v, f'{v:,}', ha='center', va='bottom', fontsize=8)
    
    # Gráfico 3: tiempos
    axes[2].plot(levels, times, marker='o', linewidth=2, markersize=10, color='green')
    axes[2].set_xlabel('Nivel (número de aristas)')
    axes[2].set_ylabel('Tiempo (segundos)')
    axes[2].set_title('Tiempo de ejecución por nivel')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xticks(levels)
    for i, v in enumerate(times):
        axes[2].text(levels[i], v, f'{v:.3f}s', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    print(f"[VIS] Métricas por nivel guardadas en {output_path}")
    plt.close()


def plot_top_supports(patterns_df: cudf.DataFrame, label_map: dict, output_path: str = 'top_supports.png', top_n: int = 10):
    """
    Gráfico de barras horizontales con el soporte de los top patrones.
    """
    inv_map = {v: k for k, v in label_map.items()}
    top = patterns_df.sort_values('support', ascending=False).head(top_n).to_pandas()
    
    if len(top) == 0:
        return
    
    labels = [
        '-'.join(inv_map[int(x)] for x in cf.split('-'))
        for cf in top['canonical_form']
    ]
    supports = top['support'].tolist()
    
    fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))
    bars = ax.barh(range(len(labels)), supports, color='steelblue', edgecolor='black')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel('Soporte (ocurrencias)')
    ax.set_title(f'Top {len(labels)} subgrafos frecuentes')
    
    for i, (bar, val) in enumerate(zip(bars, supports)):
        ax.text(val, i, f' {val:,}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    print(f"[VIS] Top supports guardado en {output_path}")
    plt.close()