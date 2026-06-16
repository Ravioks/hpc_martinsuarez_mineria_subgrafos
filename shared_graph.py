"""
Generador de grafo compartido entre CPU y GPU.

PROBLEMA QUE RESUELVE:
  graph_loader.generate_synthetic_graph (CPU) usa nx.erdos_renyi_graph +
  random.choice. gpu_utils.generate_synthetic_graph_gpu (GPU) usa
  cp.random sobre triu_indices. Son generadores de números aleatorios
  distintos: con la misma seed=42 producen grafos DIFERENTES. Eso invalida
  cualquier comparación de tiempos (estarías comparando minería sobre
  problemas distintos) y de correctitud (no podrías verificar que CPU y
  GPU encuentran los mismos patrones).

SOLUCIÓN:
  Generar UNA SOLA VEZ, con numpy puro, la lista de aristas y las
  etiquetas de nodos. A partir de esa única fuente de verdad, derivar:
    - nodes_df / edges_df en pandas (para el baseline CPU / NetworkX)
    - nodes_df / edges_df en cuDF    (para la versión GPU)
  Así ambos algoritmos minan exactamente el mismo grafo.
"""
import numpy as np
import pandas as pd
import networkx as nx
from typing import List, Tuple


def generate_shared_graph(
    n_nodes: int,
    edge_probability: float,
    node_labels: List[str],
    seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fuente única de verdad del grafo. Usa numpy puro (CPU), sin
    dependencias de cudf/cupy, para que se pueda importar siempre,
    incluso en una máquina sin GPU.

    Returns:
        src: array de índices fuente de cada arista
        dst: array de índices destino de cada arista
        labels: array de strings, label de cada nodo (índice = node_id)
    """
    rng = np.random.default_rng(seed)

    # Mismo esquema que gpu_utils: triángulo superior + máscara de Bernoulli.
    # Usamos numpy en vez de cupy para que el mismo código sirva de
    # referencia tanto para construir el grafo NetworkX como el cuDF.
    i_idx, j_idx = np.triu_indices(n_nodes, k=1)
    rand_vals = rng.random(len(i_idx))
    mask = rand_vals < edge_probability

    src = i_idx[mask].astype(np.int64)
    dst = j_idx[mask].astype(np.int64)

    label_indices = rng.integers(0, len(node_labels), size=n_nodes)
    labels = np.array([node_labels[i] for i in label_indices], dtype=object)

    return src, dst, labels


def to_pandas(src: np.ndarray, dst: np.ndarray, labels: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construye nodes_df / edges_df en pandas (consumido por graph_loader / fsm_algorithm)."""
    nodes_df = pd.DataFrame({
        'node_id': np.arange(len(labels)),
        'label': labels
    })
    edges_df = pd.DataFrame({
        'source': src,
        'destination': dst
    })
    return nodes_df, edges_df


def to_networkx(src: np.ndarray, dst: np.ndarray, labels: np.ndarray) -> nx.Graph:
    """Construye el grafo NetworkX directamente (consumido por fsm_algorithm.mine_frequent_subgraphs)."""
    G = nx.Graph()
    for node_id, label in enumerate(labels):
        G.add_node(int(node_id), label=label)
    for u, v in zip(src, dst):
        G.add_edge(int(u), int(v))
    return G


def to_cudf(src: np.ndarray, dst: np.ndarray, labels: np.ndarray):
    """
    Construye nodes_df / edges_df en cuDF (consumido por fsm_algorithm_gpu).
    Import de cudf/cupy es local: este módulo debe poder importarse en
    una máquina sin GPU (por ejemplo para correr solo el baseline CPU).
    """
    import cudf
    import cupy as cp

    nodes_df = cudf.DataFrame({
        'node_id': cp.arange(len(labels)),
        'label': cudf.Series(labels.tolist())
    })
    edges_df = cudf.DataFrame({
        'source': cp.asarray(src),
        'destination': cp.asarray(dst)
    })
    return nodes_df, edges_df


def graph_stats(src: np.ndarray, labels: np.ndarray) -> dict:
    """Estadísticas básicas, independientes de pandas/cudf."""
    n_nodes = len(labels)
    n_edges = len(src)
    unique, counts = np.unique(labels, return_counts=True)
    return {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'unique_labels': len(unique),
        'label_distribution': dict(zip(unique.tolist(), counts.tolist())),
        'avg_degree': 2 * n_edges / n_nodes if n_nodes > 0 else 0
    }
