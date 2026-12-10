"""
Two-dimensional (NODE_COST, omega) scan for step 3 of the dynamic network v2 work.

The one-dimensional omega scan showed that omega is the second-order parameter once orphan roots
make every site reachable: omega is charged once per orphan root (~50-110 of them) while NODE_COST
is charged once per selected node (~3000), so the node cost dominates. This scans the pair and
targets a network small enough to read.

Results are written to notebooks/07_dynamics_RPCST/v2_step3_2d_scan.tsv so they survive the session.
"""

import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import pandas as pd

# The script lives in the scratchpad, so Python puts *that* directory on sys.path rather than the
# working directory. The repo root has to be added explicitly for `from src.xxx import yyy` to work.
REPO_ROOT = next(path for path in [Path.cwd(), *Path.cwd().parents] if (path / "src").is_dir())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dynamic_network_v2 import (
    EGFR_UNIPROT,
    add_orphan_root_edges,
    add_propagation_rule,
    build_candidate_graph,
    load_kinase_substrate_edges,
    orphan_report,
    select_network,
    tag_feedback_edges,
)

SITE_TABLE = Path("notebooks/07_dynamics_RPCST/v2_site_table_EGF_ffdr0p05_peak_fc.tsv")
KINSUB = Path("External_Data/Metadata/Martin/combined_kinsub_ce6e091017a229841db87586decbe46e.pkl")
OUTPUT = Path("notebooks/07_dynamics_RPCST/v2_step3_2d_scan.tsv")

NODE_COSTS = (0.5, 1.0, 2.0,)
OMEGAS = (1.0, 4.0, 16.0,)
MIP_GAP = 0.05
TIME_LIMIT_S = 300

MARKER_KINASES = {"P27361": "ERK1",
                  "P28482": "ERK2",
                  "P31749": "AKT1",
                  "Q15418": "RSK1",
                  "Q16539": "p38a",
                  "P45983": "JNK1",}

site_table = pd.read_csv(SITE_TABLE, sep="\t", low_memory=False)
with KINSUB.open("rb") as handle:
    kinase_ids = set(pickle.load(handle)["source"].astype(str).unique())

sites = add_propagation_rule(site_table, kinase_ids)
edges, _ = load_kinase_substrate_edges(KINSUB,
                                       site_ids=set(site_table["kinsub_site_id"]),
                                       resource_regex="Strict|literature",
                                       max_kinases_per_site=None,)
base_graph, _ = build_candidate_graph(sites, edges, root_kinase=EGFR_UNIPROT,)
print("candidate graph:", base_graph.number_of_nodes(), "nodes,",
      base_graph.number_of_edges(), "edges", flush=True)

rows = []
for node_cost in NODE_COSTS:
    for omega in OMEGAS:
        graph = base_graph.copy()
        add_orphan_root_edges(graph, orphan_cost=omega, root_kinase=EGFR_UNIPROT,)
        start = time.perf_counter()
        result = select_network(graph,
                                node_penalty=node_cost,
                                mip_gap=MIP_GAP,
                                time_limit=TIME_LIMIT_S,)
        elapsed = time.perf_counter() - start
        selected, feedback = tag_feedback_edges(result["subgraph"])
        row = {"node_cost": node_cost,
               "omega": omega,
               "secs": round(elapsed),
               "status": result["status"],
               "acyclic": nx.is_directed_acyclic_graph(selected),
               "cycle_rounds": result["cycle_rounds"],
               "cycles_removed": result["cycles_removed"],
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
