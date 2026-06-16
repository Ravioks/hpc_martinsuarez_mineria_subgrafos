"""
Algoritmo de minería de subgrafos frecuentes (FSM) basado en gSpan.
Adaptado para single-graph mining con etiquetas en nodos.

Referencia: Yan & Han (2002), "gSpan: Graph-Based Substructure Pattern Mining"
Adaptación a paralelismo: Kessl et al. (2014), "Parallel Graph Mining with GPUs"

NOTA DE DISEÑO: Las operaciones críticas (búsqueda de embeddings, conteo de
soporte, extensión de patrones) están expresadas como operaciones que en la
versión final se traducirán a operaciones cuDF/cuGraph en GPU:
  - find_embeddings  → join paralelo en cuDF
  - count_support    → groupby+count en cuDF
  - extend_pattern   → operaciones vectorizadas en cuDF
"""
import networkx as nx
from collections import defaultdict
from typing import List, Tuple, Dict, FrozenSet
from dataclasses import dataclass, field
import time


@dataclass
class SubgraphPattern:
    """
    Representa un patrón (subgrafo) descubierto.

    - edges: representación de aristas con índices locales, solo para
      reporte/visualización.
    - embeddings: lista de identidades de ocurrencia (con multiplicidad,
      alineada con la semántica de conteo de la versión GPU).
    - canonical: forma canónica del patrón (multiconjunto ordenado de
      etiquetas de nodos, p.ej. 'A-C-D'), idéntica a la del GPU. Es la
      clave de identidad del patrón.
    """
    edges: Tuple[Tuple[int, int, str, str], ...]
    embeddings: List = field(default_factory=list)
    canonical: str = ""

    @property
    def support(self) -> int:
        """Número de ocurrencias (embeddings) del patrón, con multiplicidad."""
        return len(self.embeddings)

    @property
    def size(self) -> int:
        """Número de aristas del patrón."""
        return len(self.edges)

    @property
    def n_nodes(self) -> int:
        """Número de nodos únicos del patrón."""
        nodes = set()
        for u, v, _, _ in self.edges:
            nodes.add(u)
            nodes.add(v)
        return len(nodes)


def canonical_form(edges: List[Tuple[int, int, str, str]]) -> Tuple:
    """
    Forma canónica simplificada de un patrón, a partir de su lista de aristas.

    NOTA: esta versión (basada en aristas) se mantiene por compatibilidad,
    pero el algoritmo principal usa canonical_from_labels (basada en el
    multiconjunto ordenado de etiquetas de los NODOS del embedding), que es
    la representación equivalente a la de la versión GPU
    (fsm_algorithm_gpu.extend_embeddings_gpu, que ordena los label_id de cada
    embedding y los concatena). Igualar ambas definiciones es lo que permite
    comparar soportes CPU vs GPU 1 a 1.
    """
    nodes = {}
    for u, v, lu, lv in edges:
        nodes[u] = lu
        nodes[v] = lv
    return tuple(sorted(nodes.values()))


def canonical_from_labels(node_labels: List[str]) -> str:
    """
    Forma canónica de un embedding a partir de las etiquetas de sus nodos.

    Idéntica a la usada en GPU: se ordenan las etiquetas y se concatenan.
    Devuelve un string (p.ej. 'A-C-D') para que coincida con el
    canonical_form string de la versión GPU una vez decodificado.
    """
    return '-'.join(sorted(node_labels))


def find_initial_patterns(G: nx.Graph) -> Dict[str, SubgraphPattern]:
    """
    Encuentra todos los patrones de 1 arista (frecuentes o no).
    
    Esta es la fase de inicialización. En la versión GPU, esto es un
    groupby sobre las aristas del grafo:
        edges_df.groupby(['label_src', 'label_dst']).size()

    Cada embedding se guarda como (identity, node_set), donde para nivel 1
    identity == node_set (un frozenset de 2 nodos es su propia identidad,
    no hay multiplicidad posible todavía).
    """
    patterns: Dict[str, SubgraphPattern] = {}

    for u, v in G.edges():
        lu = G.nodes[u]['label']
        lv = G.nodes[v]['label']
        canonical = canonical_from_labels([lu, lv])

        if lu <= lv:
            edge_pattern = ((0, 1, lu, lv),)
        else:
            edge_pattern = ((0, 1, lv, lu),)

        if canonical not in patterns:
            patterns[canonical] = SubgraphPattern(edges=edge_pattern, embeddings=[], canonical=canonical)

        node_set = frozenset([u, v])
        patterns[canonical].embeddings.append((node_set, node_set))

    return patterns


def extend_pattern(
    pattern: SubgraphPattern,
    G: nx.Graph,
    target_size: int
) -> List[SubgraphPattern]:
    """
    Extiende un patrón añadiendo una arista más.

    REPRESENTACIÓN DE EMBEDDING: cada elemento de pattern.embeddings es una
    tupla (identity, node_set) donde:
      - identity: identificador único de esta ocurrencia (permite multiplicidad,
        ver más abajo). No se usa para calcular vecinos.
      - node_set: frozenset de nodos REALES del grafo que conforman este
        embedding. Se usa para buscar vecinos al seguir extendiendo.
    Para nivel 1, find_initial_patterns ya debe producir embeddings con esta
    forma (identity=el propio frozenset, node_set=el mismo frozenset).

    SEMÁNTICA DE CONTEO (alineada con la versión GPU):
    Para cada embedding base, se consideran los vecinos candidatos
    (vecinos de cualquier nodo del embedding que no estén ya en él),
    deduplicados por nodo vecino. Cada par (embedding_base, vecino) produce
    UN embedding extendido nuevo, con multiplicidad: un mismo conjunto de
    nodos alcanzable desde distintos embeddings base se cuenta más de una
    vez, igual que extend_embeddings_gpu al deduplicar por (embedding_id, v)
    sin deduplicar luego por conjunto de nodos.

    Los embeddings extendidos se agrupan por su forma canónica basada en las
    ETIQUETAS de sus nodos (canonical_from_labels), idéntica a la del GPU.

    En cuGraph: join entre embeddings y aristas + groupby por el
    multiconjunto ordenado de label_id.
    """
    if pattern.size >= target_size:
        return []

    extensions: Dict[str, SubgraphPattern] = {}

    for emb_idx, (identity, node_set) in enumerate(pattern.embeddings):
        # Vecinos candidatos, deduplicados por nodo (igual que la
        # deduplicación por (embedding_id, v) de la versión GPU).
        candidate_neighbors = set()
        for node in node_set:
            for neighbor in G.neighbors(node):
                if neighbor not in node_set:
                    candidate_neighbors.add(neighbor)

        for neighbor in candidate_neighbors:
            new_node_set = frozenset(node_set | {neighbor})
            # Nueva identidad: combina la identidad del embedding base con
            # el vecino agregado. Garantiza multiplicidad correcta sin
            # perder los nodos reales.
            new_identity = (identity, neighbor)

            node_labels = [G.nodes[n]['label'] for n in new_node_set]
            canonical = canonical_from_labels(node_labels)

            if canonical not in extensions:
                sub_nodes = sorted(new_node_set)
                idx = {n: i for i, n in enumerate(sub_nodes)}
                rep_edges = []
                for a in sub_nodes:
                    for b in sub_nodes:
                        if a < b and G.has_edge(a, b):
                            la, lb = G.nodes[a]['label'], G.nodes[b]['label']
                            rep_edges.append((idx[a], idx[b], la, lb))
                extensions[canonical] = SubgraphPattern(edges=tuple(rep_edges), embeddings=[], canonical=canonical)

            extensions[canonical].embeddings.append((new_identity, new_node_set))

    return list(extensions.values())


def mine_frequent_subgraphs(
    G: nx.Graph,
    k: int = 3,
    min_support: int = 2,
    top_n: int = 10
) -> Tuple[List[SubgraphPattern], List[Dict]]:
    """
    Algoritmo principal de minería de subgrafos frecuentes.
    
    Args:
        G: grafo de entrada (NetworkX)
        k: tamaño objetivo del subgrafo (número de aristas)
        min_support: soporte mínimo (frecuencia mínima)
        top_n: retorna los top_n patrones más frecuentes
    
    Returns:
        (top_patterns, level_metrics)
        top_patterns: lista de los top_n patrones frecuentes, ordenados por soporte descendente.
        level_metrics: lista de dicts {level, patterns_count, embeddings_count, time_s},
                        mismo esquema que la versión GPU (main_gpu_full.mine_frequent_subgraphs_gpu)
                        para poder graficarlos lado a lado.
    
    Estrategia (DFS-style growth, como gSpan):
        1. Encontrar patrones de 1 arista
        2. Filtrar por soporte mínimo
        3. Para cada patrón frecuente, extenderlo a tamaño k+1
        4. Repetir hasta alcanzar tamaño k
    """
    print(f"[FSM] Iniciando minería: k={k}, min_support={min_support}")
    start = time.time()
    level_metrics: List[Dict] = []
    
    # Fase 1: patrones de 1 arista
    t0 = time.time()
    current_level = find_initial_patterns(G)
    current_patterns = [
        p for p in current_level.values() 
        if p.support >= min_support
    ]
    lvl1_time = time.time() - t0
    n_emb_1 = sum(p.support for p in current_patterns)
    print(f"[FSM] Nivel 1: {len(current_patterns)} patrones frecuentes encontrados")
    level_metrics.append({
        'level': 1,
        'patterns_count': len(current_patterns),
        'embeddings_count': n_emb_1,
        'time_s': lvl1_time
    })
    
    if k == 1:
        return sorted(current_patterns, key=lambda p: -p.support)[:top_n], level_metrics
    
    # Fases 2..k: extensión iterativa
    for level in range(2, k + 1):
        t0 = time.time()
        next_level: Dict[str, SubgraphPattern] = {}

        for pattern in current_patterns:
            extensions = extend_pattern(pattern, G, target_size=level)

            for ext in extensions:
                canonical = ext.canonical
                if canonical in next_level:
                    # Concatenar (multiplicidad, sin deduplicar)
                    next_level[canonical].embeddings.extend(ext.embeddings)
                else:
                    next_level[canonical] = ext
        
        current_patterns = [
            p for p in next_level.values()
            if p.support >= min_support
        ]
        lvl_time = time.time() - t0
        n_emb = sum(p.support for p in current_patterns)
        print(f"[FSM] Nivel {level}: {len(current_patterns)} patrones frecuentes")
        level_metrics.append({
            'level': level,
            'patterns_count': len(current_patterns),
            'embeddings_count': n_emb,
            'time_s': lvl_time
        })
        
        if not current_patterns:
            break
    
    elapsed = time.time() - start
    print(f"[FSM] Tiempo total: {elapsed:.3f}s")
    
    # Top-N ordenados por soporte
    return sorted(current_patterns, key=lambda p: -p.support)[:top_n], level_metrics