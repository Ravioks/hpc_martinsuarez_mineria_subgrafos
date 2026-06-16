"""
Punto de entrada del prototipo GPU completo.
Algoritmo de minería de subgrafos frecuentes 100% en GPU (cuDF + CuPy).
"""
import time
import cudf
import cupy as cp

from gpu_utils import (
    graph_stats_gpu,
    build_cugraph
)
from shared_graph import generate_shared_graph, to_cudf, graph_stats
from fsm_algorithm_gpu import (
    encode_labels,
    find_initial_patterns_gpu,
    extend_embeddings_gpu
)


def ask_int(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return int(raw) if raw else default


def ask_float(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return float(raw) if raw else default


def ask_labels(default):
    raw = input(f"Etiquetas de nodos (separadas por coma) [{','.join(default)}]: ").strip()
    if not raw:
        return default
    return [x.strip() for x in raw.split(',') if x.strip()]


def get_experiment_params():
    print("=" * 70)
    print("CONFIGURACIÓN DEL EXPERIMENTO")
    print("=" * 70)
    print("Presiona Enter para usar el valor por defecto.\n")
    
    n_nodes = ask_int("Número de nodos del grafo", 400)
    edge_prob = ask_float("Probabilidad de arista (0-1)", 0.05)
    labels = ask_labels(['A', 'B', 'C', 'D'])
    k = ask_int("Tamaño objetivo del subgrafo (k aristas)", 3)
    min_support = ask_int("Soporte mínimo", 3)
    top_n = ask_int("Top-N patrones a mostrar", 10)
    seed = ask_int("Semilla aleatoria", 42)
    
    return {
        'n_nodes': n_nodes,
        'edge_prob': edge_prob,
        'labels': labels,
        'k': k,
        'min_support': min_support,
        'top_n': top_n,
        'seed': seed,
    }


def mine_frequent_subgraphs_gpu(
    nodes_df, edges_df,
    k: int = 3,
    min_support: int = 3,
    top_n: int = 10
):
    """
    Algoritmo principal de minería en GPU.
    
    Itera find_initial_patterns_gpu → extend_embeddings_gpu (k-1 veces).
    Cada nivel es 100% paralelo en GPU.
    """
    print(f"\n[FSM-GPU] Iniciando minería: k={k}, min_support={min_support}")
    total_start = time.time()
    
    level_metrics = [] # <-- NUEVO: Lista para guardar las métricas de cada nivel
    
    # Nivel 1: patrones de 1 arista
    t0 = time.time()
    patterns, embeddings = find_initial_patterns_gpu(
        nodes_df, edges_df, min_support=min_support
    )
    lvl1_time = time.time() - t0
    n_emb_1 = len(embeddings) // 2
    
    print(f"[FSM-GPU] Nivel 1: {len(patterns)} patrones | "
          f"{n_emb_1} embeddings | {lvl1_time:.4f}s")
    
    # <-- NUEVO: Guardar métricas del Nivel 1
    level_metrics.append({
        'level': 1,
        'patterns_count': len(patterns),
        'embeddings_count': n_emb_1,
        'time_s': lvl1_time
    })
    
    if k == 1 or len(patterns) == 0:
        top_patterns = patterns.sort_values('support', ascending=False).head(top_n).reset_index(drop=True)
        return top_patterns, embeddings, level_metrics # <-- MODIFICADO
    
    # Niveles 2..k: extensión iterativa
    for level in range(2, k + 1):
        t0 = time.time()
        patterns, embeddings = extend_embeddings_gpu(
            embeddings, edges_df, nodes_df,
            current_pattern_size=level - 1,
            min_support=min_support
        )
        lvl_time = time.time() - t0
        n_per_emb = level + 1  # nodos = aristas + 1
        n_emb = len(embeddings) // n_per_emb if len(embeddings) > 0 else 0
        
        print(f"[FSM-GPU] Nivel {level}: {len(patterns)} patrones | "
              f"{n_emb} embeddings | {lvl_time:.4f}s")
        
        # <-- NUEVO: Guardar métricas del nivel actual
        level_metrics.append({
            'level': level,
            'patterns_count': len(patterns),
            'embeddings_count': n_emb,
            'time_s': lvl_time
        })
        
        if len(patterns) == 0:
            print(f"[FSM-GPU] No hay más patrones frecuentes, deteniendo.")
            break
            
    print(f"[FSM-GPU] Tiempo total: {time.time() - total_start:.4f}s")
    
    # <-- MODIFICADO: Retornar la tupla con los 3 elementos que espera main()
    top_patterns = patterns.sort_values('support', ascending=False).head(top_n).reset_index(drop=True)
    return top_patterns, embeddings, level_metrics


def print_results(patterns, label_map):
    """Muestra los patrones decodificando las etiquetas."""
    if len(patterns) == 0:
        print("\nNo se encontraron patrones frecuentes.")
        return
    
    inv_map = {v: k for k, v in label_map.items()}
    
    df = patterns.to_pandas().copy()
    df['labels'] = df['canonical_form'].apply(
        lambda s: ' - '.join(inv_map[int(x)] for x in s.split('-'))
    )
    
    print("\n" + "=" * 70)
    print(f"{'Rank':<6}{'Soporte':<14}{'Etiquetas':<30}")
    print("=" * 70)
    for i, row in enumerate(df.itertuples(), 1):
        print(f"{i:<6}{row.support:<14}{row.labels:<30}")
    print("=" * 70 + "\n")


def main():
    print("=" * 70)
    print("MINERÍA DE SUBGRAFOS FRECUENTES — Versión GPU completa")
    print(f"cuDF {cudf.__version__}")
    device_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    device_mem = cp.cuda.runtime.getDeviceProperties(0)['totalGlobalMem'] / 1e9
    print(f"GPU: {device_name} ({device_mem:.2f} GB)")
    print("=" * 70)
    print()
    
    params = get_experiment_params()
    
    print("\n" + "=" * 70)
    print("EJECUCIÓN")
    print("=" * 70)
    
    print("\n[1/3] Generando grafo sintético (fuente compartida CPU/GPU)...")
    t0 = time.time()
    src, dst, labels = generate_shared_graph(
        n_nodes=params['n_nodes'],
        edge_probability=params['edge_prob'],
        node_labels=params['labels'],
        seed=params['seed']
    )
    nodes_df, edges_df = to_cudf(src, dst, labels)
    stats = graph_stats(src, labels)
    print(f"      Nodos: {stats['n_nodes']}")
    print(f"      Aristas: {stats['n_edges']}")
    print(f"      Distribución: {stats['label_distribution']}")
    print(f"      Tiempo: {time.time() - t0:.4f}s")
    
    print("\n[2/3] Codificando etiquetas (string → int)...")
    t0 = time.time()
    nodes_df, label_map = encode_labels(nodes_df)
    print(f"      Mapeo: {label_map}")
    print(f"      Tiempo: {time.time() - t0:.4f}s")
    
    print("\n[3/3] Ejecutando algoritmo de minería en GPU...")
    top_patterns, final_embeddings, level_metrics = mine_frequent_subgraphs_gpu(
        nodes_df, edges_df,
        k=params['k'],
        min_support=params['min_support'],
        top_n=params['top_n']
    )
    
    print(f"\n>>> Top {len(top_patterns)} subgrafos frecuentes de tamaño {params['k']}:")
    print_results(top_patterns, label_map)
    
    # Visualizaciones
    print("\nGenerando visualizaciones...")
    from visualizer_gpu import (
        visualize_top_gpu_patterns,
        plot_level_metrics,
        plot_top_supports
    )
    
    visualize_top_gpu_patterns(
        top_patterns, final_embeddings, edges_df, nodes_df, label_map,
        output_path='top_patterns_gpu_full.png',
        top_n=params['top_n']
    )
    plot_level_metrics(level_metrics, output_path='level_metrics.png')
    plot_top_supports(top_patterns, label_map, output_path='top_supports.png',
                      top_n=params['top_n'])
    
    print("\n[OK] Ejecución completada — todo en GPU.")
    print("\nArchivos generados:")
    print("  - top_patterns_gpu_full.png  (subgrafos top reconstruidos)")
    print("  - level_metrics.png          (métricas por nivel)")
    print("  - top_supports.png           (gráfico de barras de soportes)")


if __name__ == "__main__":
    main()