"""
Versión GPU del algoritmo de minería de subgrafos frecuentes.

Representación de datos (compatible con cuGraph):
  - nodes_df:       cuDF[node_id, label, label_id]
  - edges_df:       cuDF[source, destination]   (convención oficial cuGraph)
  - embeddings_df:  cuDF[embedding_id, position, node_id, pattern_id]
  - patterns_df:    cuDF[pattern_id, canonical_form, support]

NOTA DE DISEÑO: Las etiquetas string se codifican como enteros (label_id)
para permitir operaciones vectorizadas en CuPy. Esta es la representación
estándar en la literatura GPU (Kessl 2014).
"""
import cudf
import cupy as cp
from typing import Tuple


def encode_labels(nodes_df: cudf.DataFrame) -> Tuple[cudf.DataFrame, dict]:
    """
    Codifica las etiquetas string como enteros consecutivos.
    
    Returns:
        nodes_df con columna adicional 'label_id'
        label_map: dict {label_string: label_id}
    """
    unique_labels = sorted(nodes_df['label'].to_pandas().unique().tolist())
    label_map = {lab: i for i, lab in enumerate(unique_labels)}
    
    # Crear label_id usando map
    nodes_df = nodes_df.copy()
    nodes_df['label_id'] = nodes_df['label'].map(label_map).astype('int64')
    
    return nodes_df, label_map


def find_initial_patterns_gpu(
    nodes_df: cudf.DataFrame,
    edges_df: cudf.DataFrame,
    min_support: int = 1
) -> Tuple[cudf.DataFrame, cudf.DataFrame]:
    """
    HITO 1 — Encuentra patrones de 1 arista (frecuentes) en GPU.
    
    Estrategia 100% vectorizada en cuDF/CuPy:
      1. Join edges con nodes para anotar label_id en cada extremo
      2. Canonicalizar (label_a = min, label_b = max) usando CuPy
      3. Groupby por (label_a, label_b) → soporte
      4. Filtrar por min_support
    """
    # Asumimos que nodes_df ya tiene label_id (encode_labels fue llamado antes)
    # Anotar label_id en cada extremo
    annotated = edges_df.merge(
        nodes_df[['node_id', 'label_id']].rename(
            columns={'node_id': 'source', 'label_id': 'lid_src'}
        ),
        on='source', how='left'
    )
    annotated = annotated.merge(
        nodes_df[['node_id', 'label_id']].rename(
            columns={'node_id': 'destination', 'label_id': 'lid_dst'}
        ),
        on='destination', how='left'
    )
    
    # Canonicalizar usando CuPy (vectorizado en GPU)
    lid_src = annotated['lid_src'].values
    lid_dst = annotated['lid_dst'].values
    annotated['label_a'] = cudf.Series(cp.minimum(lid_src, lid_dst))
    annotated['label_b'] = cudf.Series(cp.maximum(lid_src, lid_dst))
    
    # Soporte por patrón
    pattern_counts = (
        annotated.groupby(['label_a', 'label_b'])
        .size()
        .reset_index()
        .rename(columns={0: 'support'})
    )
    
    # Filtrar
    frequent = pattern_counts[pattern_counts['support'] >= min_support].reset_index(drop=True)
    frequent['pattern_id'] = cp.arange(len(frequent), dtype='int64')
    # Canonical form como string para reportes humanos
    frequent['canonical_form'] = (
        frequent['label_a'].astype(str) + '-' + frequent['label_b'].astype(str)
    )
    
    # Asignar pattern_id a cada arista
    annotated_with_pid = annotated.merge(
        frequent[['label_a', 'label_b', 'pattern_id']],
        on=['label_a', 'label_b'], how='inner'
    ).reset_index(drop=True)
    
    annotated_with_pid['embedding_id'] = cp.arange(len(annotated_with_pid), dtype='int64')
    
    # Embeddings en formato largo
    src_rows = cudf.DataFrame({
        'embedding_id': annotated_with_pid['embedding_id'],
        'position': cp.zeros(len(annotated_with_pid), dtype='int64'),
        'node_id': annotated_with_pid['source'],
        'pattern_id': annotated_with_pid['pattern_id']
    })
    dst_rows = cudf.DataFrame({
        'embedding_id': annotated_with_pid['embedding_id'],
        'position': cp.ones(len(annotated_with_pid), dtype='int64'),
        'node_id': annotated_with_pid['destination'],
        'pattern_id': annotated_with_pid['pattern_id']
    })
    embeddings_df = cudf.concat([src_rows, dst_rows]).reset_index(drop=True)
    
    return frequent, embeddings_df


def extend_embeddings_gpu(
    embeddings_df: cudf.DataFrame,
    edges_df: cudf.DataFrame,
    nodes_df: cudf.DataFrame,
    current_pattern_size: int,
    min_support: int = 1
) -> Tuple[cudf.DataFrame, cudf.DataFrame]:
    """
    HITO 2 — Extiende embeddings en GPU añadiendo una arista más.
    
    Estrategia (núcleo paralelo del algoritmo):
      1. Join embeddings con edges (versión simétrica) → vecinos candidatos
      2. Anti-join para descartar nodos ya en el embedding
      3. Construir nuevos embeddings extendidos en formato largo
      4. Calcular forma canónica usando codificación numérica de etiquetas
      5. Groupby por forma canónica → soporte
      6. Filtrar por min_support
    """
    # Edges simétricas (no dirigido)
    edges_sym = cudf.concat([
        edges_df.rename(columns={'source': 'u', 'destination': 'v'}),
        edges_df.rename(columns={'source': 'v', 'destination': 'u'})
    ]).reset_index(drop=True)
    
    # Paso 1: encontrar vecinos candidatos
    join1 = embeddings_df.merge(
        edges_sym, left_on='node_id', right_on='u', how='inner'
    )
    
    # Paso 2: anti-join para descartar vecinos ya en el embedding
    existing = embeddings_df[['embedding_id', 'node_id']].rename(
        columns={'node_id': 'v'}
    )
    existing['_marker'] = cp.int8(1)
    
    join1 = join1.merge(existing, on=['embedding_id', 'v'], how='left')
    candidates = join1[join1['_marker'].isnull()].drop(columns=['_marker', 'u'])
    candidates = candidates.reset_index(drop=True)
    
    if len(candidates) == 0:
        return _empty_results()
    
    # Paso 3: deduplicar por (embedding_id, v) — un nodo nuevo, no importa cuál fue el "puente"
    new_emb_keys = (
        candidates[['embedding_id', 'v']]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    new_emb_keys['new_embedding_id'] = cp.arange(len(new_emb_keys), dtype='int64')
    
    # 4a. Filas viejas extendidas
    old_emb_extended = embeddings_df.merge(
        new_emb_keys[['embedding_id', 'new_embedding_id']],
        on='embedding_id', how='inner'
    )
    old_emb_extended = old_emb_extended[['new_embedding_id', 'position', 'node_id']].rename(
        columns={'new_embedding_id': 'embedding_id'}
    )
    
    # 4b. Nodo nuevo
    new_node_position = current_pattern_size + 1
    new_node_rows = cudf.DataFrame({
        'embedding_id': new_emb_keys['new_embedding_id'],
        'position': cp.full(len(new_emb_keys), new_node_position, dtype='int64'),
        'node_id': new_emb_keys['v']
    })
    
    extended_embeddings = cudf.concat([old_emb_extended, new_node_rows]).reset_index(drop=True)
    
    # Paso 4: forma canónica usando label_id (numérico, soporta operaciones GPU)
    labeled = extended_embeddings.merge(
        nodes_df[['node_id', 'label_id']], on='node_id', how='left'
    )
    
    # Para cada embedding: ordenar label_ids y construir un hash canónico
    # Estrategia: ordenar y luego concatenar usando groupby + agg
    # Como agg('collect') no funciona con strings, usamos otra vía:
    # ordenamos por (embedding_id, label_id) y luego concatenamos posiciones
    
    labeled = labeled.sort_values(['embedding_id', 'label_id']).reset_index(drop=True)
    
    # Construir forma canónica: para cada embedding generamos un id de patrón
    # basado en la secuencia ordenada de label_ids.
    # Truco: usamos rank dentro del grupo + pivot conceptual
    labeled['rank_in_emb'] = labeled.groupby('embedding_id').cumcount()
    
    # Pivot: una columna por posición ordenada (l0, l1, ..., lN)
    n_nodes_per_emb = current_pattern_size + 2  # nodos = aristas + 1
    
    # Crear columnas l0, l1, ..., l(n-1) con los label_ids ordenados
    pivot_data = labeled.pivot(
        index='embedding_id',
        columns='rank_in_emb',
        values='label_id'
    ).reset_index()
    
    # Las columnas pueden venir como ints o strings; las renombramos
    pivot_data.columns = ['embedding_id'] + [f'l{i}' for i in range(n_nodes_per_emb)]
    
    # Construir forma canónica como string concatenando l0-l1-...-lN
    label_cols = [f'l{i}' for i in range(n_nodes_per_emb)]
    canonical = pivot_data[label_cols[0]].astype(str)
    for col in label_cols[1:]:
        canonical = canonical + '-' + pivot_data[col].astype(str)
    pivot_data['canonical_form'] = canonical
    
    # Paso 5: contar soporte
    pattern_counts = (
        pivot_data.groupby('canonical_form')
        .size()
        .reset_index()
        .rename(columns={0: 'support'})
    )
    
    # Paso 6: filtrar por min_support
    frequent_patterns = pattern_counts[
        pattern_counts['support'] >= min_support
    ].reset_index(drop=True)
    frequent_patterns['pattern_id'] = cp.arange(len(frequent_patterns), dtype='int64')
    
    # Asignar pattern_id a cada embedding
    pivot_with_pid = pivot_data.merge(
        frequent_patterns[['canonical_form', 'pattern_id']],
        on='canonical_form', how='inner'
    )
    
    final_embeddings = extended_embeddings.merge(
        pivot_with_pid[['embedding_id', 'pattern_id']],
        on='embedding_id', how='inner'
    ).reset_index(drop=True)
    
    return frequent_patterns, final_embeddings


def _empty_results():
    """Resultado vacío con el schema correcto."""
    empty_pat = cudf.DataFrame({
        'canonical_form': cudf.Series([], dtype='object'),
        'support': cudf.Series([], dtype='int64'),
        'pattern_id': cudf.Series([], dtype='int64')
    })
    empty_emb = cudf.DataFrame({
        'embedding_id': cudf.Series([], dtype='int64'),
        'position': cudf.Series([], dtype='int64'),
        'node_id': cudf.Series([], dtype='int64'),
        'pattern_id': cudf.Series([], dtype='int64')
    })
    return empty_pat, empty_emb