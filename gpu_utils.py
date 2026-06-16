"""
Utilidades GPU para generación de grafos y construcción de cuGraph.
Estructura compatible con cuGraph (columnas source/destination).
"""
import cudf
import cugraph
import cupy as cp
import networkx as nx


def generate_synthetic_graph_gpu(n_nodes, edge_probability, node_labels, seed):
    """Genera el grafo directamente en GPU usando cuDF + CuPy."""
    cp.random.seed(seed)
    
    i_idx, j_idx = cp.triu_indices(n_nodes, k=1)
    rand_vals = cp.random.random(len(i_idx))
    mask = rand_vals < edge_probability
    
    edges_df = cudf.DataFrame({
        'source': i_idx[mask],
        'destination': j_idx[mask]
    })
    
    label_indices = cp.random.randint(0, len(node_labels), size=n_nodes)
    nodes_df = cudf.DataFrame({
        'node_id': cp.arange(n_nodes),
        'label': cudf.Series(label_indices).map({
            i: lab for i, lab in enumerate(node_labels)
        })
    })
    
    return nodes_df, edges_df


def graph_stats_gpu(nodes_df, edges_df):
    n_nodes = len(nodes_df)
    n_edges = len(edges_df)
    label_dist = nodes_df['label'].value_counts().to_pandas().to_dict()
    return {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'unique_labels': nodes_df['label'].nunique(),
        'label_distribution': label_dist,
        'avg_degree': 2 * n_edges / n_nodes if n_nodes > 0 else 0
    }


def build_cugraph(edges_df):
    """Construye un cugraph.Graph desde DataFrame de aristas."""
    G = cugraph.Graph(directed=False)
    G.from_cudf_edgelist(edges_df, source='source', destination='destination')
    return G