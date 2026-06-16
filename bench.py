"""
Harness de benchmarking CPU vs GPU para el informe de HPC.

Corre el mismo grafo (generado por shared_graph) a través del baseline
CPU (fsm_algorithm) y la versión GPU (fsm_algorithm_gpu), barriendo
distintos tamaños de problema, y vuelca resultados a CSV para que
plots.py genere las figuras del informe.

Uso:
    python bench.py                  # corre el sweep completo definido en main()
    python bench.py --quick          # sweep reducido, para probar rápido que todo funciona

Salidas (en ./results/):
    bench_totals.csv     una fila por corrida: n_nodes, edge_prob, k, backend, tiempo total, memoria, etc.
    bench_levels.csv     una fila por (corrida, nivel): tiempo y embeddings por nivel
    correctness.csv      verificación de que CPU y GPU encuentran los mismos patrones top
"""
import argparse
import csv
import gc
import os
import signal
import time
import traceback
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from shared_graph import generate_shared_graph, to_networkx, to_cudf, graph_stats

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


class TimeoutException(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutException()


class time_limit:
    """Context manager para limitar el tiempo de una corrida CPU (Unix only, usa SIGALRM)."""
    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        if self.seconds is not None:
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(self.seconds)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.seconds is not None:
            signal.alarm(0)


# --------------------------------------------------------------------------
# Medición de memoria
# --------------------------------------------------------------------------

def get_cpu_memory_mb() -> float:
    """RAM residente del proceso actual, en MB. Usa resource (stdlib, sin deps extra)."""
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    import sys
    if sys.platform == 'darwin':
        return usage.ru_maxrss / (1024 ** 2)
    return usage.ru_maxrss / 1024


def get_gpu_memory_mb() -> Optional[float]:
    """VRAM usada actualmente en el device 0, en MB. None si no hay GPU disponible."""
    try:
        import cupy as cp
        free, total = cp.cuda.runtime.memGetInfo()
        used = total - free
        return used / (1024 ** 2)
    except Exception:
        return None


def gpu_available() -> bool:
    try:
        import cudf  # noqa
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Estructuras de resultado
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    run_id: int
    backend: str            # 'cpu' o 'gpu'
    n_nodes: int
    edge_prob: float
    k: int
    min_support: int
    seed: int
    n_edges: int
    avg_degree: float
    total_time_s: float
    peak_mem_mb: Optional[float]
    n_top_patterns: int
    top_support_max: int
    status: str              # 'ok', 'oom', 'error'
    error_msg: str = ""


# --------------------------------------------------------------------------
# Corridas individuales
# --------------------------------------------------------------------------

def run_cpu(run_id, src, dst, labels, k, min_support, top_n, edge_prob, seed, timeout_s=None,
            n_nodes=None, labels_alphabet=None):
    """
    Corre la minería CPU en un SUBPROCESO aislado (ver _run_cpu_worker.py).

    Por qué: si el baseline NetworkX se queda sin RAM, el OOM killer del
    sistema mata el proceso. Si esto corriera en el mismo proceso que
    orquesta el sweep, se perdería el sweep completo (es lo que pasó:
    "Killed" cortó toda la ejecución). Aislando cada corrida CPU en su
    propio subproceso, un OOM solo termina ese subproceso: bench.py detecta
    el returncode y sigue con la siguiente corrida.
    """
    import subprocess
    import json
    import tempfile

    stats = graph_stats(src, labels)  # solo para fallback de n_edges/avg_degree si el worker no llega a reportar

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, 'input.json')
        output_path = os.path.join(tmpdir, 'output.json')

        with open(input_path, 'w') as f:
            json.dump({
                'n_nodes': n_nodes if n_nodes is not None else len(labels),
                'edge_prob': edge_prob,
                'k': k,
                'min_support': min_support,
                'top_n': top_n,
                'seed': seed,
                'labels': labels_alphabet if labels_alphabet is not None else sorted(set(labels.tolist())),
                'run_id': run_id,
                'timeout_s': timeout_s
            }, f)

        worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_run_cpu_worker.py')
        t0 = time.time()
        proc = subprocess.run(
            ['python3', worker_path, input_path, output_path],
            capture_output=True, text=True
        )
        wall_time = time.time() - t0

        if os.path.exists(output_path):
            with open(output_path) as f:
                worker_result = json.load(f)
            level_metrics = worker_result.pop('level_metrics')
            result = RunResult(
                run_id=run_id, backend='cpu', n_nodes=len(labels), edge_prob=edge_prob,
                k=k, min_support=min_support, seed=seed,
                n_edges=worker_result['n_edges'], avg_degree=worker_result['avg_degree'],
                total_time_s=worker_result['total_time_s'], peak_mem_mb=worker_result['peak_mem_mb'],
                n_top_patterns=worker_result['n_top_patterns'], top_support_max=worker_result['top_support_max'],
                status=worker_result['status'], error_msg=worker_result['error_msg']
            )
            levels_rows = [
                {**lm, 'run_id': run_id, 'backend': 'cpu', 'n_nodes': len(labels),
                 'edge_prob': edge_prob, 'k': k}
                for lm in level_metrics
            ]
            return result, levels_rows
        else:
            # El worker murió sin escribir output: casi siempre OOM killer
            # (returncode negativo en Unix == murió por señal, p.ej. SIGKILL=-9).
            if proc.returncode is not None and proc.returncode < 0:
                status, err = "oom", f"subproceso terminado por señal {-proc.returncode} (probable OOM killer)"
            else:
                status, err = "error", f"subproceso falló sin output (returncode={proc.returncode}): {proc.stderr[-500:]}"
            result = RunResult(
                run_id=run_id, backend='cpu', n_nodes=len(labels), edge_prob=edge_prob,
                k=k, min_support=min_support, seed=seed,
                n_edges=stats['n_edges'], avg_degree=stats['avg_degree'],
                total_time_s=wall_time, peak_mem_mb=None,
                n_top_patterns=0, top_support_max=0,
                status=status, error_msg=err
            )
            return result, []


def run_gpu(run_id, src, dst, labels, k, min_support, top_n, edge_prob, seed):
    import cupy as cp
    from fsm_algorithm_gpu import encode_labels, find_initial_patterns_gpu, extend_embeddings_gpu

    stats = graph_stats(src, labels)
    status, err = "ok", ""
    level_metrics = []
    n_top_patterns, top_support_max = 0, 0
    peak_mem_mb = None
    mem_before = None

    t0 = time.time()
    try:
        nodes_df, edges_df = to_cudf(src, dst, labels)
        nodes_df, label_map = encode_labels(nodes_df)

        cp.cuda.runtime.deviceSynchronize()
        mem_before = get_gpu_memory_mb()

        t_lvl = time.time()
        patterns, embeddings = find_initial_patterns_gpu(nodes_df, edges_df, min_support=min_support)
        cp.cuda.runtime.deviceSynchronize()
        lvl_time = time.time() - t_lvl
        n_emb = len(embeddings) // 2 if len(embeddings) > 0 else 0
        level_metrics.append({'level': 1, 'patterns_count': len(patterns),
                               'embeddings_count': n_emb, 'time_s': lvl_time})

        if k > 1 and len(patterns) > 0:
            for level in range(2, k + 1):
                t_lvl = time.time()
                patterns, embeddings = extend_embeddings_gpu(
                    embeddings, edges_df, nodes_df,
                    current_pattern_size=level - 1, min_support=min_support
                )
                cp.cuda.runtime.deviceSynchronize()
                lvl_time = time.time() - t_lvl
                n_per_emb = level + 1
                n_emb = len(embeddings) // n_per_emb if len(embeddings) > 0 else 0
                level_metrics.append({'level': level, 'patterns_count': len(patterns),
                                       'embeddings_count': n_emb, 'time_s': lvl_time})
                if len(patterns) == 0:
                    break

        peak_after = get_gpu_memory_mb()
        peak_mem_mb = max(mem_before or 0, peak_after or 0)

        if len(patterns) > 0:
            n_top_patterns = min(top_n, len(patterns))
            top_support_max = int(patterns['support'].max())

    except MemoryError as e:
        status, err = "oom", str(e)
    except Exception as e:
        if 'out of memory' in str(e).lower() or 'oom' in str(e).lower():
            status, err = "oom", str(e)
        else:
            status, err = "error", f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        gc.collect()

    total_time = time.time() - t0

    result = RunResult(
        run_id=run_id, backend='gpu', n_nodes=len(labels), edge_prob=edge_prob,
        k=k, min_support=min_support, seed=seed,
        n_edges=stats['n_edges'], avg_degree=stats['avg_degree'],
        total_time_s=total_time, peak_mem_mb=peak_mem_mb,
        n_top_patterns=n_top_patterns, top_support_max=top_support_max,
        status=status, error_msg=err
    )
    levels_rows = [
        {**lm, 'run_id': run_id, 'backend': 'gpu', 'n_nodes': len(labels),
         'edge_prob': edge_prob, 'k': k}
        for lm in level_metrics
    ]
    return result, levels_rows


# --------------------------------------------------------------------------
# Correctitud: ¿CPU y GPU encuentran el mismo top patrón?
# --------------------------------------------------------------------------

def check_correctness(src, dst, labels, k, min_support, seed):
    """
    Corre CPU y GPU sobre el MISMO grafo y compara los patrones encontrados.

    Tras alinear la representación canónica del CPU (canonical_from_labels,
    multiconjunto ordenado de etiquetas de nodos) con la del GPU, ambos
    deben producir el MISMO mapeo {canonical -> support}. La comparación se
    hace sobre ese diccionario completo, no solo sobre los top-5 soportes.
    """
    from fsm_algorithm import mine_frequent_subgraphs
    from fsm_algorithm_gpu import encode_labels, find_initial_patterns_gpu, extend_embeddings_gpu

    # --- CPU: dict {canonical 'A-B-C' -> support} ---
    G = to_networkx(src, dst, labels)
    cpu_top, _ = mine_frequent_subgraphs(G, k=k, min_support=min_support, top_n=10**9)
    cpu_map = {p.canonical: p.support for p in cpu_top}

    # --- GPU: dict {canonical decodificado -> support} ---
    nodes_df, edges_df = to_cudf(src, dst, labels)
    nodes_df, label_map = encode_labels(nodes_df)
    inv_map = {v: kk for kk, v in label_map.items()}

    patterns, embeddings = find_initial_patterns_gpu(nodes_df, edges_df, min_support=min_support)
    if k > 1:
        for level in range(2, k + 1):
            if len(patterns) == 0:
                break
            patterns, embeddings = extend_embeddings_gpu(
                embeddings, edges_df, nodes_df, current_pattern_size=level - 1, min_support=min_support
            )

    gpu_map = {}
    if len(patterns) > 0:
        pdf = patterns.to_pandas()
        for _, row in pdf.iterrows():
            # canonical_form GPU viene como 'id-id-...'; lo decodificamos a labels y reordenamos
            label_ids = [int(x) for x in str(row['canonical_form']).split('-')]
            decoded = '-'.join(sorted(inv_map[i] for i in label_ids))
            gpu_map[decoded] = gpu_map.get(decoded, 0) + int(row['support'])

    cpu_supports = sorted(cpu_map.values(), reverse=True)
    gpu_supports = sorted(gpu_map.values(), reverse=True)
    exact_match = cpu_map == gpu_map

    # Diagnóstico de diferencias (se imprime, no se guarda en CSV)
    if not exact_match:
        all_keys = sorted(set(cpu_map) | set(gpu_map))
        print(f"    [diff k={k}] canonicals que difieren (canonical: CPU vs GPU):")
        n_shown = 0
        for key in all_keys:
            cv = cpu_map.get(key, '—')
            gv = gpu_map.get(key, '—')
            if cv != gv:
                print(f"      {key}: CPU={cv}  GPU={gv}")
                n_shown += 1
        only_cpu = set(cpu_map) - set(gpu_map)
        only_gpu = set(gpu_map) - set(cpu_map)
        if only_cpu:
            print(f"    [diff k={k}] solo en CPU: {sorted(only_cpu)}")
        if only_gpu:
            print(f"    [diff k={k}] solo en GPU: {sorted(only_gpu)}")
        if n_shown == 0 and not only_cpu and not only_gpu:
            print(f"    [diff k={k}] claves iguales pero dicts distintos (revisar tipos)")

    return {
        'k': k, 'min_support': min_support, 'n_nodes': len(labels),
        'cpu_top5_supports': cpu_supports[:5],
        'gpu_top5_supports': gpu_supports[:5],
        'cpu_n_patterns': len(cpu_map),
        'gpu_n_patterns': len(gpu_map),
        'match': exact_match
    }


# --------------------------------------------------------------------------
# Sweep principal
# --------------------------------------------------------------------------

def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Benchmark CPU vs GPU para FSM")
    parser.add_argument('--quick', action='store_true', help='Sweep reducido para validar que todo corre (segundos)')
    parser.add_argument('--fast', action='store_true',
                         help='Sweep acotado pensado para terminar en ~20-30 min con CPU+GPU reales')
    parser.add_argument('--k2-final', action='store_true',
                         help='Tanda final solo k=2 (validado CPU==GPU), más puntos de n_nodes, '
                              'timeout de CPU largo para ilustrar bien el quiebre de escalado')
    parser.add_argument('--skip-cpu-large', action='store_true',
                         help='Salta corridas CPU en grafos grandes (el baseline NetworkX puede tardar mucho)')
    parser.add_argument('--cpu-timeout', type=int, default=120,
                         help='Segundos máximos por corrida CPU antes de marcarla como timeout (default 120)')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    totals_path = os.path.join(RESULTS_DIR, 'bench_totals.csv')
    levels_path = os.path.join(RESULTS_DIR, 'bench_levels.csv')
    correctness_path = os.path.join(RESULTS_DIR, 'correctness.csv')

    has_gpu = gpu_available()
    print(f"GPU disponible: {has_gpu}")
    if not has_gpu:
        print("[ADVERTENCIA] No se detectó GPU/cuDF. Solo se correrá el baseline CPU.")

    labels_alphabet = ['A', 'B', 'C', 'D']
    seed = 42

    print("\n=== Verificación de correctitud (CPU vs GPU, grafo chico) ===")
    src, dst, labels = generate_shared_graph(150, 0.08, labels_alphabet, seed)
    correctness_rows = []
    ks_to_check = [2] if args.k2_final else [2, 3]
    if has_gpu:
        for k_check in ks_to_check:
            try:
                res = check_correctness(src, dst, labels, k=k_check, min_support=3, seed=seed)
                print(f"  k={k_check} | match={res['match']} | "
                      f"CPU {res['cpu_n_patterns']} patrones, GPU {res['gpu_n_patterns']} patrones | "
                      f"CPU top5={res['cpu_top5_supports']} GPU top5={res['gpu_top5_supports']}")
                correctness_rows.append(res)
            except Exception as e:
                print(f"  [ERROR] verificación k={k_check} falló: {e}")
                traceback.print_exc()
    if correctness_rows:
        write_csv(correctness_path, correctness_rows)

    if args.quick:
        node_sizes = [50, 100, 200]
        edge_probs = [0.05]
        ks = [2]
    elif args.k2_final:
        # Tanda final: SOLO k=2 (CPU==GPU validado exacto). Más puntos de
        # n_nodes que --fast, para ilustrar bien la curva de escalado y el
        # punto de cruce CPU/GPU, con margen de tiempo generoso para CPU.
        node_sizes = [100, 200, 400, 800, 1600, 2400, 3200]
        edge_probs = [0.02, 0.05]
        ks = [2]
        if args.cpu_timeout == 120:  # no lo pisamos si el usuario lo seteó a mano
            args.cpu_timeout = 180
    elif args.fast:
        # Acotado a propósito para terminar en ~20-30 min:
        #   - CPU solo hasta donde es viable (deja de tener sentido seguir
        #     pagando timeouts de 114s que no aportan dato nuevo)
        #   - GPU cubre el rango completo, incluido el quiebre por OOM ya
        #     observado en n_nodes=1600/edge_prob=0.02/k=3
        #   - un solo k y un solo edge_prob de referencia para el sweep de
        #     tamaño, más un edge_prob extra para tener 2 curvas de speedup
        node_sizes = [100, 200, 400, 800, 1600]
        edge_probs = [0.02, 0.05]
        ks = [2]
        if args.cpu_timeout == 120:  # no lo pisamos si el usuario lo seteó a mano
            args.cpu_timeout = 60
    else:
        # NOTA: el baseline CPU (NetworkX puro) escala mal — en min_support=3,
        # k=2, edge_prob~0.05, ya ronda el orden de minutos a partir de ~800 nodos.
        # Usa --skip-cpu-large para no bloquear el sweep en tamaños grandes,
        # o --cpu-timeout para cortar corridas individuales que se cuelguen.
        node_sizes = [100, 200, 400, 800, 1600, 3200, 6400]
        edge_probs = [0.02, 0.05, 0.1]
        ks = [2, 3]

    min_support = 3
    top_n = 10
    run_id = 0

    print("\n=== Sweep principal: n_nodes x edge_prob x k ===")
    for edge_prob in edge_probs:
        for k in ks:
            for n_nodes in node_sizes:
                run_id += 1
                print(f"\n--- run {run_id}: n_nodes={n_nodes} edge_prob={edge_prob} k={k} ---")
                src, dst, labels = generate_shared_graph(n_nodes, edge_prob, labels_alphabet, seed)
                stats = graph_stats(src, labels)
                print(f"    aristas={stats['n_edges']} grado_prom={stats['avg_degree']:.2f}")

                skip_cpu = args.skip_cpu_large and n_nodes > 1600
                if not skip_cpu:
                    cpu_result, cpu_levels = run_cpu(run_id, src, dst, labels, k, min_support, top_n, edge_prob, seed,
                                                      timeout_s=args.cpu_timeout,
                                                      n_nodes=n_nodes, labels_alphabet=labels_alphabet)
                    mem_str = f"{cpu_result.peak_mem_mb:.1f}MB" if cpu_result.peak_mem_mb is not None else "N/A"
                    print(f"    CPU: {cpu_result.status} | {cpu_result.total_time_s:.4f}s | mem={mem_str}")
                    write_csv(totals_path, [asdict(cpu_result)])
                    write_csv(levels_path, cpu_levels)
                else:
                    print("    CPU: omitido (--skip-cpu-large)")

                if has_gpu:
                    gpu_result, gpu_levels = run_gpu(run_id, src, dst, labels, k, min_support, top_n, edge_prob, seed)
                    mem_str = f"{gpu_result.peak_mem_mb:.1f}MB" if gpu_result.peak_mem_mb is not None else "N/A"
                    print(f"    GPU: {gpu_result.status} | {gpu_result.total_time_s:.4f}s | mem={mem_str}")
                    write_csv(totals_path, [asdict(gpu_result)])
                    write_csv(levels_path, gpu_levels)

    if has_gpu and args.fast:
        # Tanda chica solo para ILUSTRAR explosión por nivel y el quiebre por
        # OOM con k=3 (no es parte del sweep de scaling principal, que se
        # queda en k=2 para no disparar el tiempo total).
        print("\n=== Tanda ilustrativa k=3 (explosión de niveles / OOM) ===")
        edge_prob_k3 = edge_probs[0]  # el más chico, para ver el quiebre con menos nodos
        for n_nodes in [200, 400, 800, 1600]:
            run_id += 1
            print(f"\n--- run {run_id}: n_nodes={n_nodes} edge_prob={edge_prob_k3} k=3 (ilustrativo) ---")
            src, dst, labels = generate_shared_graph(n_nodes, edge_prob_k3, labels_alphabet, seed)
            stats = graph_stats(src, labels)
            print(f"    aristas={stats['n_edges']} grado_prom={stats['avg_degree']:.2f}")

            if n_nodes <= 400:  # CPU con k=3 se vuelve muy caro rápido, lo acotamos
                cpu_result, cpu_levels = run_cpu(run_id, src, dst, labels, k=3, min_support=min_support,
                                                  top_n=top_n, edge_prob=edge_prob_k3, seed=seed,
                                                  timeout_s=args.cpu_timeout,
                                                  n_nodes=n_nodes, labels_alphabet=labels_alphabet)
                mem_str = f"{cpu_result.peak_mem_mb:.1f}MB" if cpu_result.peak_mem_mb is not None else "N/A"
                print(f"    CPU: {cpu_result.status} | {cpu_result.total_time_s:.4f}s | mem={mem_str}")
                write_csv(totals_path, [asdict(cpu_result)])
                write_csv(levels_path, cpu_levels)
            else:
                print("    CPU: omitido (k=3 a este tamaño es inviable en el tiempo disponible)")

            gpu_result, gpu_levels = run_gpu(run_id, src, dst, labels, k=3, min_support=min_support,
                                              top_n=top_n, edge_prob=edge_prob_k3, seed=seed)
            mem_str = f"{gpu_result.peak_mem_mb:.1f}MB" if gpu_result.peak_mem_mb is not None else "N/A"
            print(f"    GPU: {gpu_result.status} | {gpu_result.total_time_s:.4f}s | mem={mem_str}")
            write_csv(totals_path, [asdict(gpu_result)])
            write_csv(levels_path, gpu_levels)
            if gpu_result.status == 'oom':
                print(f"    >>> OOM alcanzado en n_nodes={n_nodes} (k=3). Deteniendo tanda ilustrativa.")
                break

    if has_gpu and not args.quick and not args.fast and not args.k2_final:
        print("\n=== Sweep de densidad (umbral de OOM, n_nodes fijo, grande) ===")
        n_nodes_oom = 3200
        k_oom = 3
        for edge_prob in [0.05, 0.1, 0.15, 0.2, 0.3]:
            run_id += 1
            print(f"\n--- run {run_id}: n_nodes={n_nodes_oom} edge_prob={edge_prob} k={k_oom} (oom sweep) ---")
            src, dst, labels = generate_shared_graph(n_nodes_oom, edge_prob, labels_alphabet, seed)
            gpu_result, gpu_levels = run_gpu(run_id, src, dst, labels, k_oom, min_support, top_n, edge_prob, seed)
            mem_str = f"{gpu_result.peak_mem_mb:.1f}MB" if gpu_result.peak_mem_mb is not None else "N/A"
            print(f"    GPU: {gpu_result.status} | {gpu_result.total_time_s:.4f}s | mem={mem_str}")
            write_csv(totals_path, [asdict(gpu_result)])
            write_csv(levels_path, gpu_levels)
            if gpu_result.status == 'oom':
                print(f"    >>> OOM alcanzado en edge_prob={edge_prob}. Deteniendo sweep de densidad.")
                break

    print(f"\n[OK] Resultados en {RESULTS_DIR}/")
    print(f"  - {totals_path}")
    print(f"  - {levels_path}")
    if os.path.exists(correctness_path):
        print(f"  - {correctness_path}")


if __name__ == "__main__":
    main()
