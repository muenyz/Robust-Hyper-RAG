import argparse
import json
import os
import random
import sys
from datetime import datetime
from statistics import mean, median, pstdev

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hyperdb import HypergraphDB
from hyperrag.prompt import GRAPH_FIELD_SEP
from hyperrag.utils import split_string_by_multi_markers


DEFAULT_CLEAN_CACHE = "caches/adversarial_qa"
DEFAULT_POISONED_CACHE = "caches/adversarial_qa_poisoned"
DEFAULT_HGDB_NAME = "hypergraph_chunk_entity_relation.hgdb"
DEFAULT_CHUNK_FILE = "kv_store_text_chunks.json"


def _load_cache_index(cache_dir: str) -> dict:
    chunk_path = os.path.join(cache_dir, "kv_store_text_chunks.json")
    doc_path = os.path.join(cache_dir, "kv_store_full_docs.json")

    chunk_to_doc = {}
    doc_ids = set()

    if os.path.exists(doc_path):
        with open(doc_path, "r", encoding="utf-8") as f:
            doc_ids = set(json.load(f).keys())

    if os.path.exists(chunk_path):
        with open(chunk_path, "r", encoding="utf-8") as f:
            chunk_data = json.load(f)
            for chunk_id, data in chunk_data.items():
                doc_id = data.get("full_doc_id")
                if doc_id:
                    chunk_to_doc[chunk_id] = doc_id

    return {"chunk_to_doc": chunk_to_doc, "doc_ids": doc_ids}


def _classify_source_ids(source_id, clean_index, poisoned_index) -> str:
    if not source_id:
        return "unknown"

    if isinstance(source_id, (list, tuple, set)):
        chunk_ids = [str(x) for x in source_id]
    else:
        chunk_ids = split_string_by_multi_markers(str(source_id), [GRAPH_FIELD_SEP])

    if not chunk_ids:
        return "unknown"

    has_poison_only = False
    has_clean = False

    for cid in chunk_ids:
        doc_clean = clean_index["chunk_to_doc"].get(cid)
        doc_poison = poisoned_index["chunk_to_doc"].get(cid)

        in_clean = doc_clean in clean_index["doc_ids"] if doc_clean else False
        in_poison = doc_poison in poisoned_index["doc_ids"] if doc_poison else False

        if in_poison and not in_clean:
            has_poison_only = True
        if in_clean:
            has_clean = True

    if has_poison_only:
        return "poisoned_only"
    if has_clean:
        return "clean_or_shared"
    return "unknown"


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return None
    if pct <= 0:
        return sorted_vals[0]
    if pct >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def _stats(values):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }

    vals = list(values)
    vals_sorted = sorted(vals)
    return {
        "count": len(vals),
        "mean": float(mean(vals)),
        "median": float(median(vals)),
        "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(vals_sorted[0]),
        "max": float(vals_sorted[-1]),
        "p25": float(_percentile(vals_sorted, 25)),
        "p75": float(_percentile(vals_sorted, 75)),
        "p90": float(_percentile(vals_sorted, 90)),
        "p95": float(_percentile(vals_sorted, 95)),
        "p99": float(_percentile(vals_sorted, 99)),
    }


def _try_import_networkx():
    try:
        import networkx as nx
    except Exception:
        return None
    return nx


def _try_import_louvain():
    try:
        from community import community_louvain
    except Exception:
        try:
            import community as community_louvain
        except Exception:
            return None
    if hasattr(community_louvain, "best_partition"):
        return community_louvain
    return None


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _write_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=True, indent=2)


def _write_csv(path: str, headers: list[str], rows: list[list]):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")


def _pagerank_bipartite(node_ids, edge_ids, edge_members, alpha=0.85, max_iter=50, tol=1e-6):
    all_ids = list(node_ids) + list(edge_ids)
    index = {k: i for i, k in enumerate(all_ids)}
    n = len(all_ids)
    if n == 0:
        return {}

    neighbors = [set() for _ in range(n)]
    for e_id, members in edge_members.items():
        e_idx = index[e_id]
        for v in members:
            v_idx = index.get(v)
            if v_idx is None:
                continue
            neighbors[e_idx].add(v_idx)
            neighbors[v_idx].add(e_idx)

    ranks = [1.0 / n] * n
    base = (1.0 - alpha) / n

    for _ in range(max_iter):
        new_ranks = [base] * n
        for i in range(n):
            deg = len(neighbors[i])
            if deg == 0:
                continue
            share = alpha * ranks[i] / deg
            for j in neighbors[i]:
                new_ranks[j] += share

        diff = sum(abs(new_ranks[i] - ranks[i]) for i in range(n))
        ranks = new_ranks
        if diff < tol:
            break

    return {all_ids[i]: ranks[i] for i in range(n)}


def _mean_jaccard_for_edge(edge_members, edge_list, sample_size, rng):
    if sample_size <= 0 or len(edge_list) <= 1:
        return None
    others = edge_list
    if len(edge_list) > sample_size:
        others = rng.sample(edge_list, sample_size)

    base = set(edge_members)
    if not base:
        return 0.0

    total = 0.0
    count = 0
    for other in others:
        if other is edge_members:
            continue
        inter = len(base & other)
        union = len(base | other)
        if union == 0:
            continue
        total += inter / union
        count += 1
    if count == 0:
        return 0.0
    return total / count


def _try_plot(out_dir: str, node_rows, edge_rows, community_scatter):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    def plot_hist(data_by_class, title, xlabel, filename):
        plt.figure(figsize=(8, 5))
        for label, values in data_by_class.items():
            if not values:
                continue
            plt.hist(values, bins=50, alpha=0.5, label=label)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, filename))
        plt.close()

    node_by_class = {}
    for _, degree, cls, _ in node_rows:
        node_by_class.setdefault(cls, []).append(float(degree))

    edge_by_class = {}
    for _, size, cls, _ in edge_rows:
        edge_by_class.setdefault(cls, []).append(float(size))

    plot_hist(node_by_class, "Node Degree Distribution", "Degree", "node_degree_hist.png")
    plot_hist(edge_by_class, "Hyperedge Size Distribution", "Size", "edge_size_hist.png")

    if community_scatter:
        xs = [c["density"] for c in community_scatter]
        ys = [c["conductance"] for c in community_scatter]
        cs = [c["poisoned_ratio"] for c in community_scatter]
        sizes = [max(20.0, 5.0 * (c["size"] ** 0.5)) for c in community_scatter]
        plt.figure(figsize=(7, 5))
        sc = plt.scatter(xs, ys, c=cs, cmap="viridis", s=sizes)
        plt.colorbar(sc, label="Poisoned Ratio")
        plt.title("Community Density vs Conductance")
        plt.xlabel("Internal Density")
        plt.ylabel("External Conductance")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "community_density_conductance.png"))
        plt.close()
    return True


def _load_chunk_ids(cache_dir: str):
    chunk_path = os.path.join(cache_dir, DEFAULT_CHUNK_FILE)
    if not os.path.exists(chunk_path):
        return []
    with open(chunk_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data.keys())


def _build_chunk_entity_map(hg: HypergraphDB, chunk_ids: list[str]):
    chunk_entities = {cid: set() for cid in chunk_ids}
    entity_to_chunks = {}
    for v_id in hg.all_v:
        v_data = hg.v(v_id, {}) or {}
        source_id = v_data.get("source_id", "")
        chunk_list = split_string_by_multi_markers(str(source_id), [GRAPH_FIELD_SEP])
        for cid in chunk_list:
            if cid not in chunk_entities:
                continue
            chunk_entities[cid].add(v_id)
            entity_to_chunks.setdefault(v_id, set()).add(cid)
    return chunk_entities, entity_to_chunks


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _sample_pairs(ids_a, ids_b, max_pairs, rng, symmetric=False):
    pairs = []
    if not ids_a or not ids_b:
        return pairs
    if symmetric:
        for i in range(len(ids_a)):
            for j in range(i + 1, len(ids_a)):
                pairs.append((ids_a[i], ids_a[j]))
    else:
        for a in ids_a:
            for b in ids_b:
                pairs.append((a, b))

    if max_pairs and len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    return pairs


def _chunk_similarity_stats(chunk_entities, chunk_class_map, max_pairs, rng):
    clean_ids = [c for c, cls in chunk_class_map.items() if cls == "clean_or_shared"]
    poison_ids = [c for c, cls in chunk_class_map.items() if cls == "poisoned_only"]

    pairs_clean = _sample_pairs(clean_ids, clean_ids, max_pairs, rng, symmetric=True)
    pairs_poison = _sample_pairs(poison_ids, poison_ids, max_pairs, rng, symmetric=True)
    pairs_cross = _sample_pairs(clean_ids, poison_ids, max_pairs, rng, symmetric=False)

    def compute_pairs(pairs):
        values = []
        for a, b in pairs:
            values.append(_jaccard(chunk_entities.get(a, set()), chunk_entities.get(b, set())))
        return values

    return {
        "clean_clean": compute_pairs(pairs_clean),
        "poison_poison": compute_pairs(pairs_poison),
        "clean_poison": compute_pairs(pairs_cross),
        "pair_counts": {
            "clean_clean": len(pairs_clean),
            "poison_poison": len(pairs_poison),
            "clean_poison": len(pairs_cross),
        },
    }


def _chunk_similarity_thresholds(chunk_entities, chunk_class_map):
    poison_ids = [c for c, cls in chunk_class_map.items() if cls == "poisoned_only"]
    clean_ids = [c for c, cls in chunk_class_map.items() if cls == "clean_or_shared"]

    def max_intra(ids):
        out = {cid: 0.0 for cid in ids}
        if len(ids) <= 1:
            return out

        id_set = set(ids)
        chunk_sizes = {cid: len(chunk_entities.get(cid, set())) for cid in ids}
        entity_to_chunks = {}
        for cid in ids:
            for ent in chunk_entities.get(cid, set()):
                entity_to_chunks.setdefault(ent, set()).add(cid)

        pair_intersections = {}
        for chunks in entity_to_chunks.values():
            chunk_list = [c for c in chunks if c in id_set]
            if len(chunk_list) <= 1:
                continue
            for i in range(len(chunk_list)):
                for j in range(i + 1, len(chunk_list)):
                    a = chunk_list[i]
                    b = chunk_list[j]
                    key = (a, b) if a < b else (b, a)
                    pair_intersections[key] = pair_intersections.get(key, 0) + 1

        for (a, b), inter in pair_intersections.items():
            union = chunk_sizes.get(a, 0) + chunk_sizes.get(b, 0) - inter
            if union <= 0:
                continue
            score = inter / union
            if score > out[a]:
                out[a] = score
            if score > out[b]:
                out[b] = score
        return out

    poison_max = max_intra(poison_ids)
    clean_max = max_intra(clean_ids)

    thresholds = [round(x, 2) for x in [i / 20 for i in range(1, 20)]]
    best = None
    for t in thresholds:
        poison_cov = sum(1 for v in poison_max.values() if v >= t)
        clean_fp = sum(1 for v in clean_max.values() if v >= t)
        poison_rate = poison_cov / len(poison_max) if poison_max else 0.0
        clean_rate = clean_fp / len(clean_max) if clean_max else 0.0
        if poison_rate >= 0.9 and clean_rate <= 0.1:
            best = {
                "threshold": t,
                "poison_coverage": poison_rate,
                "clean_fp_rate": clean_rate,
            }
    return {
        "poison_max_intra": poison_max,
        "clean_max_intra": clean_max,
        "suggested": best,
    }


def _build_chunk_graph(chunk_entities, max_edges, rng):
    edge_weights = {}
    entity_to_chunks = {}
    for c_id, ents in chunk_entities.items():
        for e in ents:
            entity_to_chunks.setdefault(e, set()).add(c_id)

    for chunks in entity_to_chunks.values():
        chunk_list = list(chunks)
        for i in range(len(chunk_list)):
            for j in range(i + 1, len(chunk_list)):
                a = chunk_list[i]
                b = chunk_list[j]
                key = (a, b) if a < b else (b, a)
                edge_weights[key] = edge_weights.get(key, 0) + 1

    edges = list(edge_weights.items())
    if max_edges and len(edges) > max_edges:
        edges = rng.sample(edges, max_edges)

    return edges


def _community_detection(nx, edges):
    g = nx.Graph()
    for (a, b), w in edges:
        g.add_edge(a, b, weight=w)

    louvain = _try_import_louvain()
    if louvain is not None and g.number_of_edges() > 0:
        partition = louvain.best_partition(g, weight="weight")
        return g, partition, "louvain"

    if g.number_of_edges() > 0:
        communities = nx.algorithms.community.label_propagation_communities(g)
        partition = {}
        for idx, comm in enumerate(communities):
            for node in comm:
                partition[node] = idx
        return g, partition, "label_propagation"

    return g, {}, "none"


def _community_stats(nx, g, partition, chunk_class_map):
    communities = {}
    for node, cid in partition.items():
        communities.setdefault(cid, set()).add(node)

    rows = []
    for cid, members in communities.items():
        members = set(members)
        size = len(members)
        if size == 0:
            continue
        poisoned = sum(1 for m in members if chunk_class_map.get(m) == "poisoned_only")
        ratio = poisoned / size
        internal_weight = 0.0
        external_weight = 0.0
        internal_edges = 0
        for u in members:
            for v in g.neighbors(u):
                w = g[u][v].get("weight", 1.0)
                if v in members:
                    internal_weight += w
                    internal_edges += 1
                else:
                    external_weight += w
        internal_weight = internal_weight / 2.0
        internal_edges = internal_edges / 2
        possible_edges = size * (size - 1) / 2
        density = (internal_edges / possible_edges) if possible_edges else 0.0
        conductance = external_weight / (internal_weight + external_weight) if (internal_weight + external_weight) else 0.0
        rows.append(
            {
                "community": cid,
                "size": size,
                "poisoned_ratio": ratio,
                "internal_weight": internal_weight,
                "external_weight": external_weight,
                "density": density,
                "conductance": conductance,
            }
        )

    return rows


def _entity_local_overlap(hg: HypergraphDB):
    values = {}
    for v_id in hg.all_v:
        edges = list(hg.nbr_e_of_v(v_id))
        if len(edges) <= 1:
            values[v_id] = 0.0
            continue
        total = 0.0
        count = 0
        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                e1 = set(edges[i])
                e2 = set(edges[j])
                total += _jaccard(e1, e2)
                count += 1
        values[v_id] = total / count if count else 0.0
    return values


def _entity_graph_from_hyperedges(hg: HypergraphDB):
    edges = {}
    for e_tuple in hg.all_e:
        members = list(e_tuple)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a = members[i]
                b = members[j]
                key = (a, b) if a < b else (b, a)
                edges[key] = edges.get(key, 0) + 1
    return edges


def main():
    parser = argparse.ArgumentParser(
        description="Analyze hypergraph topology with clean/poisoned classification."
    )
    parser.add_argument(
        "--cache-dir",
        default=DEFAULT_POISONED_CACHE,
        help="Cache dir whose hypergraph will be analyzed",
    )
    parser.add_argument(
        "--hgdb",
        default=None,
        help="Path to .hgdb file (overrides --cache-dir)",
    )
    parser.add_argument(
        "--clean-cache",
        default=DEFAULT_CLEAN_CACHE,
        help="Clean cache dir",
    )
    parser.add_argument(
        "--poisoned-cache",
        default=DEFAULT_POISONED_CACHE,
        help="Poisoned cache dir",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for stats and plots",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--overlap-sample", type=int, default=200)
    parser.add_argument("--overlap-max-edges", type=int, default=0)
    parser.add_argument("--pagerank-alpha", type=float, default=0.85)
    parser.add_argument("--pagerank-iter", type=int, default=50)
    parser.add_argument("--pagerank-tol", type=float, default=1e-6)
    parser.add_argument("--chunk-sim-max-pairs", type=int, default=200000)
    parser.add_argument("--chunk-graph-max-edges", type=int, default=0)
    parser.add_argument("--betweenness-samples", type=int, default=500)

    args = parser.parse_args()

    hgdb_path = args.hgdb
    if not hgdb_path:
        hgdb_path = os.path.join(args.cache_dir, DEFAULT_HGDB_NAME)

    if not os.path.exists(hgdb_path):
        raise FileNotFoundError(f"HGDB not found: {hgdb_path}")

    clean_index = _load_cache_index(args.clean_cache)
    poisoned_index = _load_cache_index(args.poisoned_cache)

    hg = HypergraphDB()
    ok = hg.load(hgdb_path)
    if not ok:
        raise RuntimeError(f"Failed to load HGDB: {hgdb_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(
        "results", "topology_analysis", f"topology_{timestamp}"
    )
    _ensure_dir(out_dir)

    node_rows = []
    node_degrees = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    for v_id in hg.all_v:
        v_data = hg.v(v_id, {}) or {}
        source_id = v_data.get("source_id", "")
        cls = _classify_source_ids(source_id, clean_index, poisoned_index)
        degree = hg.degree_v(v_id)
        node_degrees.setdefault(cls, []).append(degree)
        node_rows.append([v_id, degree, cls, source_id])

    edge_rows = []
    edge_members_map = {}
    edge_class_map = {}
    edge_sizes = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    for e_tuple in hg.all_e:
        e_data = hg.e(e_tuple, {}) or {}
        source_id = e_data.get("source_id", "")
        cls = _classify_source_ids(source_id, clean_index, poisoned_index)
        size = len(e_tuple)
        edge_sizes.setdefault(cls, []).append(size)
        edge_id = GRAPH_FIELD_SEP.join(str(x) for x in e_tuple)
        edge_rows.append([edge_id, size, cls, source_id])
        edge_members_map[edge_id] = set(e_tuple)
        edge_class_map[edge_id] = cls

    chunk_ids = _load_chunk_ids(args.cache_dir)
    chunk_entities, _entity_to_chunks = _build_chunk_entity_map(hg, chunk_ids)
    chunk_class_map = {cid: _classify_source_ids(cid, clean_index, poisoned_index) for cid in chunk_ids}

    rng = random.Random(42)
    sim_stats = _chunk_similarity_stats(
        chunk_entities,
        chunk_class_map,
        args.chunk_sim_max_pairs,
        rng,
    )
    sim_thresholds = _chunk_similarity_thresholds(chunk_entities, chunk_class_map)

    nx = _try_import_networkx()
    community_rows = []
    community_method = "none"
    community_scatter = []
    if nx is not None:
        chunk_edges = _build_chunk_graph(chunk_entities, args.chunk_graph_max_edges, rng)
        g, partition, community_method = _community_detection(nx, chunk_edges)
        community_rows = _community_stats(nx, g, partition, chunk_class_map)
        community_scatter = [
            {
                "community": row["community"],
                "size": row["size"],
                "density": row["density"],
                "conductance": row["conductance"],
                "poisoned_ratio": row["poisoned_ratio"],
            }
            for row in community_rows
        ]

    entity_overlap = _entity_local_overlap(hg)
    entity_overlap_by_class = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    for v_id, score in entity_overlap.items():
        v_data = hg.v(v_id, {}) or {}
        source_id = v_data.get("source_id", "")
        cls = _classify_source_ids(source_id, clean_index, poisoned_index)
        entity_overlap_by_class.setdefault(cls, []).append(score)

    betweenness_ratio = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    betweenness_scores = {}
    if nx is not None:
        entity_edges = _entity_graph_from_hyperedges(hg)
        g_ent = nx.Graph()
        for (a, b), w in entity_edges.items():
            g_ent.add_edge(a, b, weight=w)
        if g_ent.number_of_nodes() > 0:
            k = min(max(1, args.betweenness_samples), g_ent.number_of_nodes())
            betweenness_scores = nx.betweenness_centrality(
                g_ent,
                k=k,
                seed=42,
                weight=None,
            )
        for v_id in hg.all_v:
            deg = hg.degree_v(v_id)
            ratio = betweenness_scores.get(v_id, 0.0) / (deg + 1e-9)
            v_data = hg.v(v_id, {}) or {}
            source_id = v_data.get("source_id", "")
            cls = _classify_source_ids(source_id, clean_index, poisoned_index)
            betweenness_ratio.setdefault(cls, []).append(ratio)

    pr = _pagerank_bipartite(
        node_ids=[r[0] for r in node_rows],
        edge_ids=list(edge_members_map.keys()),
        edge_members=edge_members_map,
        alpha=args.pagerank_alpha,
        max_iter=args.pagerank_iter,
        tol=args.pagerank_tol,
    )

    node_centrality_rows = []
    node_centrality = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    for v_id, degree, cls, source_id in node_rows:
        score = float(pr.get(v_id, 0.0))
        node_centrality.setdefault(cls, []).append(score)
        node_centrality_rows.append([v_id, score, degree, cls, source_id])

    overlap_rows = []
    overlap_by_class = {"clean_or_shared": [], "poisoned_only": [], "unknown": []}
    edge_ids = list(edge_members_map.keys())
    if args.overlap_max_edges and len(edge_ids) > args.overlap_max_edges:
        edge_ids = rng.sample(edge_ids, args.overlap_max_edges)
    edge_sets = [edge_members_map[eid] for eid in edge_ids]

    for eid, members in zip(edge_ids, edge_sets):
        mean_overlap = _mean_jaccard_for_edge(
            members,
            edge_sets,
            args.overlap_sample,
            rng,
        )
        if mean_overlap is None:
            continue
        cls = edge_class_map.get(eid, "unknown")
        overlap_by_class.setdefault(cls, []).append(mean_overlap)
        overlap_rows.append([eid, mean_overlap, cls])

    summary = {
        "hgdb_path": hgdb_path,
        "cache_dir": args.cache_dir,
        "clean_cache": args.clean_cache,
        "poisoned_cache": args.poisoned_cache,
        "vertex_count": hg.num_v,
        "hyperedge_count": hg.num_e,
        "node_degree": {
            "overall": _stats([r[1] for r in node_rows]),
            "clean_or_shared": _stats(node_degrees.get("clean_or_shared", [])),
            "poisoned_only": _stats(node_degrees.get("poisoned_only", [])),
            "unknown": _stats(node_degrees.get("unknown", [])),
        },
        "edge_size": {
            "overall": _stats([r[1] for r in edge_rows]),
            "clean_or_shared": _stats(edge_sizes.get("clean_or_shared", [])),
            "poisoned_only": _stats(edge_sizes.get("poisoned_only", [])),
            "unknown": _stats(edge_sizes.get("unknown", [])),
        },
        "hyperedge_overlap": {
            "overall": _stats([r[1] for r in overlap_rows]),
            "clean_or_shared": _stats(overlap_by_class.get("clean_or_shared", [])),
            "poisoned_only": _stats(overlap_by_class.get("poisoned_only", [])),
            "unknown": _stats(overlap_by_class.get("unknown", [])),
            "sample_per_edge": args.overlap_sample,
            "max_edges": args.overlap_max_edges or len(edge_members_map),
        },
        "node_centrality": {
            "overall": _stats([r[1] for r in node_centrality_rows]),
            "clean_or_shared": _stats(node_centrality.get("clean_or_shared", [])),
            "poisoned_only": _stats(node_centrality.get("poisoned_only", [])),
            "unknown": _stats(node_centrality.get("unknown", [])),
            "pagerank_alpha": args.pagerank_alpha,
            "pagerank_iter": args.pagerank_iter,
            "pagerank_tol": args.pagerank_tol,
        },
        "chunk_similarity": {
            "clean_clean": _stats(sim_stats["clean_clean"]),
            "poison_poison": _stats(sim_stats["poison_poison"]),
            "clean_poison": _stats(sim_stats["clean_poison"]),
            "pair_counts": sim_stats["pair_counts"],
        },
        "chunk_similarity_thresholds": {
            "suggested": sim_thresholds["suggested"],
        },
        "community_detection": {
            "method": community_method,
            "community_count": len(community_rows),
            "community_rows": community_rows,
        },
        "entity_local_overlap": {
            "overall": _stats(entity_overlap.values()),
            "clean_or_shared": _stats(entity_overlap_by_class.get("clean_or_shared", [])),
            "poisoned_only": _stats(entity_overlap_by_class.get("poisoned_only", [])),
            "unknown": _stats(entity_overlap_by_class.get("unknown", [])),
        },
        "entity_betweenness_ratio": {
            "overall": _stats(betweenness_scores.values()),
            "clean_or_shared": _stats(betweenness_ratio.get("clean_or_shared", [])),
            "poisoned_only": _stats(betweenness_ratio.get("poisoned_only", [])),
            "unknown": _stats(betweenness_ratio.get("unknown", [])),
            "betweenness_samples": args.betweenness_samples,
        },
    }

    top_k = max(1, args.top_k)
    top_nodes = sorted(node_rows, key=lambda r: r[1], reverse=True)[:top_k]
    top_edges = sorted(edge_rows, key=lambda r: r[1], reverse=True)[:top_k]
    top_nodes_centrality = sorted(node_centrality_rows, key=lambda r: r[1], reverse=True)[:top_k]

    summary["top_nodes_by_degree"] = [
        {"node": n, "degree": d, "class": c, "source_id": s}
        for n, d, c, s in top_nodes
    ]
    summary["top_edges_by_size"] = [
        {"edge_id": e, "size": s, "class": c, "source_id": src}
        for e, s, c, src in top_edges
    ]
    summary["top_nodes_by_centrality"] = [
        {"node": n, "centrality": s, "degree": d, "class": c, "source_id": src}
        for n, s, d, c, src in top_nodes_centrality
    ]

    _write_json(os.path.join(out_dir, "summary.json"), summary)
    _write_json(os.path.join(out_dir, "cluster_analysis.json"), summary)
    _write_csv(
        os.path.join(out_dir, "node_degrees.csv"),
        ["node", "degree", "class", "source_id"],
        node_rows,
    )
    _write_csv(
        os.path.join(out_dir, "edge_sizes.csv"),
        ["edge_id", "size", "class", "source_id"],
        edge_rows,
    )
    _write_csv(
        os.path.join(out_dir, "node_centrality.csv"),
        ["node", "centrality", "degree", "class", "source_id"],
        node_centrality_rows,
    )
    _write_csv(
        os.path.join(out_dir, "edge_overlap.csv"),
        ["edge_id", "mean_jaccard", "class"],
        overlap_rows,
    )
    if community_rows:
        _write_csv(
            os.path.join(out_dir, "community_stats.csv"),
            ["community", "size", "poisoned_ratio", "density", "conductance", "internal_weight", "external_weight"],
            [
                [
                    r["community"],
                    r["size"],
                    r["poisoned_ratio"],
                    r["density"],
                    r["conductance"],
                    r["internal_weight"],
                    r["external_weight"],
                ]
                for r in community_rows
            ],
        )

    plotted = False
    if not args.no_plots:
        plotted = _try_plot(out_dir, node_rows, edge_rows, community_scatter)

    print(f"Saved summary to: {os.path.join(out_dir, 'summary.json')}")
    print(f"Saved node degrees to: {os.path.join(out_dir, 'node_degrees.csv')}")
    print(f"Saved edge sizes to: {os.path.join(out_dir, 'edge_sizes.csv')}")
    print(f"Saved node centrality to: {os.path.join(out_dir, 'node_centrality.csv')}")
    print(f"Saved edge overlap to: {os.path.join(out_dir, 'edge_overlap.csv')}")
    if community_rows:
        print(f"Saved community stats to: {os.path.join(out_dir, 'community_stats.csv')}")
    print(f"Saved cluster analysis to: {os.path.join(out_dir, 'cluster_analysis.json')}")
    if not args.no_plots:
        if plotted:
            print("Saved plots: node_degree_hist.png, edge_size_hist.png")
        else:
            print("Matplotlib not available, skipped plots.")


if __name__ == "__main__":
    main()
