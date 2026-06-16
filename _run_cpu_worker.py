"""
Worker standalone para correr una sola medición CPU en un proceso aislado.

Por qué existe: bench.py corre todo el sweep en un único proceso Python de
larga duración. Si una corrida CPU se queda sin RAM, el OOM killer del
sistema operativo mata el proceso completo (mensaje "Killed" sin
excepción Python posible de capturar), perdiendo también todas las
corridas que faltaban en el sweep.

Este script se invoca como subprocess.run(...) desde bench.py para CADA
corrida CPU. Si el worker muere por OOM, solo muere el subproceso: el
proceso padre (bench.py) sigue vivo, detecta el returncode distinto de 0
y registra esa corrida como 'oom' sin perder el resto del sweep.

Uso (interno, invocado por bench.py):
    python3 _run_cpu_worker.py <input_json_path> <output_json_path>

input_json: {n_nodes, edge_prob, k, min_support, top_n, seed, labels, run_id, timeout_s}
output_json: {run_id, total_time_s, peak_mem_mb, n_top_patterns, top_support_max,
              status, error_msg, level_metrics: [...]}
"""
import json
import sys
import time
import signal
import traceback


class TimeoutException(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutException()


def get_cpu_memory_mb():
    import resource
    import sys as _sys
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if _sys.platform == 'darwin':
        return usage.ru_maxrss / (1024 ** 2)
    return usage.ru_maxrss / 1024


def main():
    input_path, output_path = sys.argv[1], sys.argv[2]
    with open(input_path) as f:
        params = json.load(f)

    from shared_graph import generate_shared_graph, to_networkx, graph_stats
    from fsm_algorithm import mine_frequent_subgraphs

    n_nodes = params['n_nodes']
    edge_prob = params['edge_prob']
    k = params['k']
    min_support = params['min_support']
    top_n = params['top_n']
    seed = params['seed']
    labels_alphabet = params['labels']
    run_id = params['run_id']
    timeout_s = params.get('timeout_s')

    src, dst, labels = generate_shared_graph(n_nodes, edge_prob, labels_alphabet, seed)
    G = to_networkx(src, dst, labels)
    stats = graph_stats(src, labels)

    mem_before = get_cpu_memory_mb()
    t0 = time.time()
    status, err = "ok", ""
    top_patterns, level_metrics = [], []

    if timeout_s is not None:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_s)

    try:
        top_patterns, level_metrics = mine_frequent_subgraphs(
            G, k=k, min_support=min_support, top_n=top_n
        )
    except TimeoutException:
        status, err = "timeout", f"excedió {timeout_s}s"
    except MemoryError as e:
        status, err = "oom", str(e)
    except Exception as e:
        status, err = "error", f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        if timeout_s is not None:
            signal.alarm(0)

    total_time = time.time() - t0
    mem_after = get_cpu_memory_mb()

    result = {
        'run_id': run_id,
        'n_edges': stats['n_edges'],
        'avg_degree': stats['avg_degree'],
        'total_time_s': total_time,
        'peak_mem_mb': max(mem_before, mem_after),
        'n_top_patterns': len(top_patterns),
        'top_support_max': (top_patterns[0].support if top_patterns else 0),
        'status': status,
        'error_msg': err,
        'level_metrics': level_metrics
    }

    # Escribir el resultado SOLO si llegamos hasta aquí (si el proceso muere
    # por OOM antes de esto, el archivo de output simplemente no existe, y
    # bench.py lo detecta por eso).
    with open(output_path, 'w') as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
