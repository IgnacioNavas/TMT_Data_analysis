"""
Prize-floor scan for step 3 of the dynamic network v2 work.

The (NODE_COST, omega) scan showed that a readable network can be had only by raising NODE_COST
until it explains 1.9% of the reproducible EGF response. This scans the other direction: apply a
prize floor first, so the model is asked to explain the sites that actually moved, then use a
*lower* node cost so it explains most of that set.

Reported prize percentages are relative to the floored set, which is the point: the claim being
tested is "most of the strong responders", not "a fraction of everything".

Results are written to notebooks/07_dynamics_RPCST/v2_step3_prize_floor_scan.tsv after every solve.
"""

import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import pandas as pd

REPO_ROOT = next(path for path in [Path.cwd(), *Path.cwd().parents] if (path / "src").is_dir())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dynamic_network_v2 import (
    EGFR_UNIPROT,
    add_orphan_root_edges,
    add_propagation_rule,
    build_candidate_graph,
    filter_by_prize_floor,
    load_kinase_substrate_edges,
    orphan_report,
    select_network,
    tag_feedback_edges,
)

SITE_TABLE = REPO_ROOT / "notebooks/07_dynamics_RPCST/v2_site_table_EGF_ffdr0p05_peak_fc.tsv"
KINSUB = REPO_ROOT / "External_Data/Metadata/Martin/combined_kinsub_ce6e091017a229841db87586decbe46e.pkl"
OUTPUT = REPO_ROOT / "notebooks/07_dynamics_RPCST/v2_step3_prize_floor_scan.tsv"

PRIZE_FLOORS = (0.5, 1.0,)
NODE_COSTS = (0.1, 0.2, 0.3, 0.5,)
OMEGA = 4.0          # the 2-D scan showed omega is second-order; held fixed at a mid value
MIP_GAP = 0.05
TIME_LIMIT_S = 300

MARKER_KINASES = {"P27361": "ERK1",
                  "P28482": "ERK2",
                  "P31749": "AKT1",
                  "Q15418": "RSK1",
                  "Q16539": "p38a",
                  "P45983": "JNK1",}

full_site_table = pd.read_csv(SITE_TABLE, sep="\t", low_memory=False)
with KINSUB.open("rb") as handle:
    kinase_ids = set(pickle.load(handle)["source"].astype(str).unique())

rows = []
for floor in PRIZE_FLOORS:
    site_table = filter_by_prize_floor(full_site_table, min_abs_log2_fc=floor,)
    sites = add_propagation_rule(site_table, kinase_ids,)
    edges, _ = load_kinase_substrate_edges(KINSUB,
                                           site_ids=set(site_table["kinsub_site_id"]),
                                           resource_regex="Strict|literature",
                                           max_kinases_per_site=None,)
    base_graph, graph_stats = build_candidate_graph(sites, edges, root_kinase=EGFR_UNIPROT,)
    print(f"floor {floor}: {len(site_table)} sites -> candidate graph "
          f"{graph_stats['nodes']} nodes, {graph_stats['edges']} edges", flush=True)

    for node_cost in NODE_COSTS:
        graph = base_graph.copy()
        add_orphan_root_edges(graph, orphan_cost=OMEGA, root_kinase=EGFR_UNIPROT,)
        start = time.perf_counter()
        result = select_network(graph,
                                node_penalty=node_cost,
                                mip_gap=MIP_GAP,
                                time_limit=TIME_LIMIT_S,)
        elapsed = time.perf_counter() - start
        selected, feedback = tag_feedback_edges(result["subgraph"])
        row = {"prize_floor": floor,
               "sites_in": len(site_table),
               "node_cost": node_cost,
               "omega": OMEGA,
               "secs": round(elapsed),
               "status": result["status"],
               "acyclic": nx.is_directed_acyclic_graph(selected),
               "cycle_rounds": result["cycle_rounds"],
               "nodes": selected.number_of_nodes(),
               "kinases": sum(1 for node in selected
                              if selected.nodes[node].get("node_type") == "kinase"),
               "orphan_roots": len(orphan_report(result)),
               "edges": selected.number_of_edges(),
               "feedback": feedback,
               "prize_pct": round(100 * result["decomposition"]["fraction_of_prize_collected"], 1),
               "markers": ",".join(name for accession, name in MARKER_KINASES.items()
                                   if accession in selected),}
        rows.append(row)
        print(row, flush=True)
        pd.DataFrame(rows).to_csv(OUTPUT, sep="\t", index=False)

print()
print(pd.DataFrame(rows).to_string(index=False))
print("written:", OUTPUT)
