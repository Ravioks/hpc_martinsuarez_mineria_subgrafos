"""
Carga y generación de grafos para minería de subgrafos frecuentes.
Estructura de datos compatible con cuGraph (columnas 'source'/'destination').
"""
import pandas as pd
import networkx as nx
import random
from typing import Tuple


def generate_synthetic_graph(
    n_nodes: int = 200,
    edge_probability: float = 0.05,
    node_labels: list = None,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Genera un grafo sintético no dirigido con etiquetas en nodos.
    
    Returns:
        nodes_df: DataFrame con [node_id, label]
        edges_df: DataFrame con [source, destination] (convención cuGraph)
    """
    if node_labels is None:
        node_labels = ['A', 'B', 'C', 'D']
    
    random.seed(seed)
    G = nx.erdos_renyi_graph(n_nodes, edge_probability, seed=seed)
    
    nodes_df = pd.DataFrame({
        'node_id': list(G.nodes()),
        'label': [random.choice(node_labels) for _ in G.nodes()]
    })
    
    edges_df = pd.DataFrame(
        [(u, v) for u, v in G.edges()],
        columns=['source', 'destination']
    )
    
    return nodes_df, edges_df


def dataframes_to_networkx(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame
) -> nx.Graph:
    G = nx.Graph()
    for _, row in nodes_df.iterrows():
        G.add_node(row['node_id'], label=row['label'])
    for _, row in edges_df.iterrows():
        G.add_edge(row['source'], row['destination'])
    return G


def graph_stats(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> dict:
    return {
        'n_nodes': len(nodes_df),
        'n_edges': len(edges_df),
        'unique_labels': nodes_df['label'].nunique(),
        'label_distribution': nodes_df['label'].value_counts().to_dict(),
        'avg_degree': 2 * len(edges_df) / len(nodes_df) if len(nodes_df) > 0 else 0
    }