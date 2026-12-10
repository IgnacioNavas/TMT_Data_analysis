"""
Dynamic EGF kinase-phosphosite network optimisation (dynamic RPCST).

Helper functions for `notebooks/07_dynamics_RPCST/dynamic_network_optimization_tutorial.ipynb`.
The notebook keeps the narrative, the parameters and the calls; everything it defines lives here.

The pipeline is:

  prepare_peak_fc_table   per-peptide EGF table  -> one row per phosphosite + its peak response
  load_kinsub             pickled kinase-substrate edges (optionally filtered by resource)
  load_tf_protein_ids     the transcription factors that define the allowed output terminals
  build_candidate_graph   ROOT -> EGFR -> (kinase -> site -> kinase)* -> TF site -> SINK
  prepare_solver_inputs   prizes, measured times, receptors, TF terminals, latent-time kinases
  dynamic_rpcst_selection the ILP: a temporally ordered, rooted, prize-collecting subnetwork
  temporal_violations     post-hoc check that no selected edge runs backwards in time
  write_selected_outputs  pickle + node/edge CSVs + summary JSON
  write_graphviz_dot      DOT rendering of the selected network

⚠️ Moved verbatim from the notebook: behaviour is unchanged, including the sharp edges recorded
in the docstrings below. The only deliberate differences are that values which used to be read
from notebook globals (TOP_FRACTION, NODE_COST, SOLVER, MIP_GAP, TIME_LIMIT_S, SOURCE_PARQUET,
TIME_COLORS) are now explicit arguments with module-level defaults, so a sourced module never
depends on variables defined by whoever imported it.

Requires: pandas, numpy, networkx, cvxpy, and a MILP solver (GUROBI preferred; SCIPY/HiGHS works
for small graphs). Graphviz `dot` is needed only for rendering.
"""

from __future__ import annotations

import html
import json
import math
import pickle
import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Set

import cvxpy as cp
import networkx as nx
import numpy as np
import pandas as pd

from src.column_spec import ColumnSpec

# ── Defaults, formerly notebook globals ──────────────────────────────────────────────────
ROOT = "ROOT"
SINK = "SINK"
EGFR_UNIPROT = "P00533"

# The experimental EGF time grid a latent kinase activation time may be drawn from. 0 is included
# so a kinase may sit upstream of the earliest measured site; the measured grid itself is
# {2, 5, 10, 15, 90}.
ALLOWED_ACTIVATION_TIMES = (0, 2, 5, 10, 15, 90)

DEFAULT_TOP_FRACTION = 0.10
DEFAULT_NODE_COST = 1.2
DEFAULT_MIP_GAP = 0.05
DEFAULT_TIME_LIMIT_S = 180

# Fill colour of a phosphosite node, keyed by its measured peak timepoint in minutes.
TIME_COLORS = {
    2: "#2563eb",
    5: "#16a34a",
    10: "#f59e0b",
    15: "#dc2626",
    90: "#7c3aed",
}


def default_solver() -> str:
    """
    Pick the best mixed-integer solver CVXPY can actually see in this environment.

    GUROBI is strongly preferred for the full top-10% graph; GLPK_MI and SCIPY (HiGHS) solve
    small examples but are usually too slow for it.

    Args:
      None.

    Returns:
      Name of the first available solver among GUROBI, GLPK_MI and SCIPY, falling back to the
      string "SCIPY" when none of them is installed.
    """
    return next((s for s in ("GUROBI", "GLPK_MI", "SCIPY") if s in cp.installed_solvers()), "SCIPY")


# ── Paths ────────────────────────────────────────────────────────────────────────────────


def find_project_root(start: Path | None = None) -> Path:
    """
    Locate the project root by walking upwards until a directory containing a data/ folder is found.

    Args:
      start: Directory to start the upward search from. Defaults to the current working
        directory when None.

    Returns:
      Path of the first directory, searching from start upwards, that contains a data/
      subdirectory. Raises RuntimeError if no such directory exists on the path to the
      filesystem root.
    """
    start = (start or Path.cwd()).resolve()
    for path in [start, *start.parents]:
        if (path / "data").exists():
            return path
    raise RuntimeError("Could not find a project root containing data/")


# ── 1. The dynamic phosphosite table ─────────────────────────────────────────────────────


def make_protein_site_id(df: pd.DataFrame) -> pd.Series:
    """
    Build the human-readable phosphosite identifier used to label nodes in the network.

    The identifier is {protein_name}_{PhosSites}, with the ';' separating multiple sites on the
    same peptide replaced by '_', so a two-site peptide becomes e.g. 'EGFR_T1191_Y1197'.

    Args:
      df: DataFrame carrying the FragPipe columns protein_name, protein_Id and PhosSites.
        protein_Id is used as a fallback wherever protein_name is missing.

    Returns:
      Series of string identifiers aligned to the index of df.
    """
    protein = df["protein_name"].fillna(df["protein_Id"]).astype(str)
    phosphosite = df["PhosSites"].astype(str).str.replace(";", "_", regex=False)
    return protein + "_" + phosphosite


def prepare_peak_fc_table(source_parquet: Path) -> pd.DataFrame:
    """
    Collapse the per-peptide EGF table into one row per phosphosite carrying its peak response.

    Keeps only localized rows (PhosSites not null), reads the pre-computed peak timepoint from
    WT_peak:FC_EGF, and picks the log2 fold change at that timepoint. Where several peptide rows
    map to the same phosphosite the row with the largest absolute peak fold change is kept, with
    n:reps and then ReferenceIntensity as tie-breakers.

    Args:
      source_parquet: Path to the processed hme1_2 EGF parquet file, which must contain
        protein_name, protein_Id, PhosSites, WT_peak:FC_EGF, n:reps, ReferenceIntensity and the
        WT_log2:FC_EGF_{2,5,10,15,90} columns.

    Returns:
      DataFrame with one row per protein_site_id, sorted by descending
      peak_abs_log2_fc_vs_starve, holding the identifier columns (protein_site_id,
      kinsub_site_id, protein_name, protein_Id, PhosSites), the response columns
      (peak_fc_time_min, peak_log2_fc_vs_starve, peak_abs_log2_fc_vs_starve,
      peak_linear_fc_vs_starve) and the provenance columns (n_source_rows, n:reps, site,
      peptide_seq, SequenceWindow).
    """
    df = pd.read_parquet(source_parquet)
    localized = df[df["PhosSites"].notna()].copy()
    localized["protein_site_id"] = make_protein_site_id(localized)
    localized["kinsub_site_id"] = localized["protein_Id"].astype(str) + "_" + localized["PhosSites"].astype(str)

    peak_time = localized["WT_peak:FC_EGF"].astype(str)
    localized["peak_fc_time_min"] = peak_time.astype("Int64")
    localized["peak_log2_fc_vs_starve"] = [
        row[f"WT_log2:FC_EGF_{time}"] for time, (_, row) in zip(peak_time, localized.iterrows())
    ]
    localized["peak_abs_log2_fc_vs_starve"] = localized["peak_log2_fc_vs_starve"].abs()
    localized["peak_linear_fc_vs_starve"] = 2.0 ** localized["peak_log2_fc_vs_starve"]

    source_counts = localized.groupby("protein_site_id").size().rename("n_source_rows")
    localized = localized.join(source_counts, on="protein_site_id")
    localized = localized.sort_values(
        ["protein_site_id", "peak_abs_log2_fc_vs_starve", "n:reps", "ReferenceIntensity"],
        ascending=[True, False, False, False],
        na_position="last",
    )
    site_level = localized.drop_duplicates("protein_site_id", keep="first")

    keep = [
        "protein_site_id", "kinsub_site_id", "protein_name", "protein_Id", "PhosSites",
        "peak_fc_time_min", "peak_log2_fc_vs_starve", "peak_abs_log2_fc_vs_starve",
        "peak_linear_fc_vs_starve", "n_source_rows", "n:reps", "site", "peptide_seq",
        "SequenceWindow",
    ]
    return site_level[keep].sort_values("peak_abs_log2_fc_vs_starve", ascending=False)


# ── 2. Kinase-substrate edges and transcription-factor terminals ─────────────────────────


def load_kinsub(path: Path, resource_regex: str | None = None) -> pd.DataFrame:
    """
    Load the kinase-substrate interaction table from a pickled DataFrame and optionally filter it.

    Args:
      path: Path to a pickle file containing a pandas DataFrame with the columns source (kinase
        UniProt accession), target (phosphosite in UniProt_site format), score (interaction
        confidence) and resource (the database or predictor the edge came from).
      resource_regex: Optional regular expression matched against the resource column; only
        matching rows are kept. None keeps every row.

    Returns:
      DataFrame restricted to the four required columns, filtered by resource_regex when given.
      Raises TypeError if the pickle does not hold a DataFrame and ValueError if any required
      column is absent.
    """
    with path.open("rb") as fh:
        kinsub = pickle.load(fh)
    if not isinstance(kinsub, pd.DataFrame):
        raise TypeError(f"Expected {path} to contain a pandas DataFrame, got {type(kinsub)!r}")
    required = {"source", "target", "score", "resource"}
    missing = required.difference(kinsub.columns)
    if missing:
        raise ValueError(f"Kinase-substrate dataframe missing columns: {sorted(missing)}")
    kinsub = kinsub[["source", "target", "score", "resource"]].copy()
    if resource_regex:
        keep = kinsub["resource"].astype(str).str.contains(resource_regex, regex=True, na=False)
        kinsub = kinsub.loc[keep].copy()
    return kinsub


def load_curated_tf_protein_ids(path: Path) -> Set[str]:
    """
    Read a user-supplied list of transcription-factor UniProt accessions.

    Args:
      path: Path to the curated list. A .csv or .tsv file is read as a table and must contain a
        protein_Id column; any other extension is read as a plain text file with one accession
        per line, ignoring blank lines and lines starting with '#'.

    Returns:
      Set of transcription-factor UniProt accessions as strings. Raises ValueError if a
      csv/tsv file lacks the protein_Id column.
    """
    if path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        table = pd.read_csv(path, sep=sep)
        if "protein_Id" not in table.columns:
            raise ValueError(f"{path} must contain a protein_Id column")
        return set(table["protein_Id"].dropna().astype(str))
    return {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}


def infer_tf_protein_ids(metadata_path: Path) -> tuple[Set[str], pd.DataFrame]:
    """
    Infer transcription factors from the UniProt protein descriptions carried in the dataset.

    Matches the description text against the case-insensitive pattern 'transcription factor',
    'transcription regulator', 'DNA-binding protein' or 'DNA binding protein'. This is a text
    heuristic, not a curated annotation, and it determines every terminal the optimisation is
    allowed to end on.

    Args:
      metadata_path: Path to the parquet file holding the protein_Id, protein_name and
        description columns.

    Returns:
      Tuple of (set of transcription-factor UniProt accessions, DataFrame of the matched rows
      with their protein_Id, protein_name and description for inspection).
    """
    metadata = pd.read_parquet(metadata_path, columns=["protein_Id", "protein_name", "description"]).drop_duplicates("protein_Id")
    description = metadata["description"].fillna("").astype(str)
    tf_pattern = re.compile(
        r"\b(?:transcription factor|transcription regulator|DNA-binding protein|DNA binding protein)\b",
        flags=re.IGNORECASE,
    )
    tf_table = metadata.loc[description.str.contains(tf_pattern, regex=True), ["protein_Id", "protein_name", "description"]].copy()
    return set(tf_table["protein_Id"].astype(str)), tf_table


def load_tf_protein_ids(metadata_path: Path, curated_path: Path | None = None) -> tuple[Set[str], pd.DataFrame, str]:
    """
    Return the transcription-factor set, preferring a curated list over description inference.

    Args:
      metadata_path: Path to the parquet file used when the TF set has to be inferred from
        protein descriptions.
      curated_path: Optional path to a curated TF list. When given, inference is skipped.

    Returns:
      Tuple of (set of TF UniProt accessions, DataFrame describing them, source label). The
      source label is 'curated' when curated_path was used and 'description_regex' otherwise;
      for the curated route the DataFrame holds only the protein_Id column.
    """
    if curated_path is not None:
        tf_ids = load_curated_tf_protein_ids(Path(curated_path))
        return tf_ids, pd.DataFrame({"protein_Id": sorted(tf_ids)}), "curated"
    tf_ids, tf_table = infer_tf_protein_ids(metadata_path)
    return tf_ids, tf_table, "description_regex"


# ── 3. The candidate graph ───────────────────────────────────────────────────────────────


def add_kinase_node(graph: nx.DiGraph, kinase_id: str, root_kinase: str) -> None:
    """
    Add a kinase node to the graph, marking whether its activation time is a free variable.

    Every kinase except the root receives latent_time=True, meaning the optimiser chooses its
    activation time from ALLOWED_ACTIVATION_TIMES. The root kinase is given latent_time=False
    because its time is pinned externally (to 0 in prepare_solver_inputs).

    Args:
      graph: Directed graph to add the node to; modified in place.
      kinase_id: UniProt accession of the kinase, used as the node key.
      root_kinase: UniProt accession of the receptor kinase that seeds the network.

    Returns:
      None. The graph is modified in place.
    """
    graph.add_node(
        kinase_id,
        node_type="kinase",
        latent_time=kinase_id != root_kinase,
        dynamic_exempt=False,
    )


def build_candidate_graph(
    kinsub: pd.DataFrame,
    dynamic_sites: pd.DataFrame,
    tf_protein_ids: Set[str],
    top_fraction: float = DEFAULT_TOP_FRACTION,
    root_kinase: str = EGFR_UNIPROT,
    root_name: str = ROOT,
    sink_name: str = SINK,
    extra_site_ids: Optional[Set[str]] = None,
    multisite_mode: str = "exclude",
    multisite_rule: str = "any",
    prune: bool = True,
) -> tuple[nx.DiGraph, dict]:
    """
    Build the candidate kinase-phosphosite graph the optimisation will select a subnetwork from.

    Keeps the top fraction of phosphosites by absolute peak fold change, restricts the
    kinase-substrate table to edges pointing at them, and assembles four kinds of edge:
    ROOT to the root kinase, kinase to phosphosite (weighted by the interaction score),
    phosphosite to kinase where the modified protein is itself a kinase, and phosphosite to SINK
    where the modified protein is a transcription factor. The graph is finally pruned to the
    nodes reachable from ROOT.

    Args:
      kinsub: Kinase-substrate DataFrame as returned by load_kinsub.
      dynamic_sites: Per-site table as returned by prepare_peak_fc_table.
      tf_protein_ids: Set of transcription-factor UniProt accessions defining the sink terminals.
      top_fraction: Fraction of phosphosites retained, ranked by peak_abs_log2_fc_vs_starve.
      root_kinase: UniProt accession of the receptor kinase the network is rooted at.
      root_name: Key used for the artificial root node.
      sink_name: Key used for the artificial sink node.
      extra_site_ids: Optional set of kinsub_site_id values (UniProt_site) added to the
        candidate set whatever their rank, e.g. the measured sites of forced core-pathway
        proteins (section 12). Ids absent from dynamic_sites are ignored. None (the default)
        reproduces the original top-fraction-only behaviour exactly.
      multisite_mode: How multiply phosphorylated peptide forms (kinsub_site_id such as
        'P27361_T202;Y204') get kinase edges. The kinase-substrate table only has single-residue
        targets, so:
          'exclude' (default, original behaviour) — such a node never matches, gets no incoming
            edge and is pruned; it still occupies a top-fraction slot.
          'expand' — the node is matched residue by residue: a kinase gets an edge into it when
            it targets its residues according to multisite_rule. The node keeps its own prize and
            peak time, so the doubly phosphorylated form stays distinct from the singly
            phosphorylated ones. The edge carries via_residues (the residues the kinase hit).
      multisite_rule: Only for multisite_mode='expand'.
          'any' — the kinase targets at least one residue; score = max over the hit residues.
          'all' — the kinase targets every residue; score = min over the residues.
      prune: True (default, original behaviour) keeps only the nodes reachable from ROOT. False
        returns the full graph, so that edges added afterwards — the core prior-knowledge
        edges of add_core_pathway_nodes — can make nodes reachable before pruning; call
        prune_to_root() after them. The post_prune_* statistics then equal the pre_prune ones.

    Returns:
      Tuple of (pruned directed graph, statistics dict). Phosphosite nodes carry
      protein_site_id, protein_name, protein_id, phosphosite, activation_time (the measured peak
      timepoint) and peak_log2_fc_vs_starve; kinase nodes carry latent_time. The statistics dict
      reports the site and edge counts before and after pruning and whether SINK stayed reachable
      from ROOT.
    """
    n_top = math.ceil(len(dynamic_sites) * top_fraction)
    top_sites = dynamic_sites.nlargest(n_top, "peak_abs_log2_fc_vs_starve").copy()
    if "kinsub_site_id" not in top_sites.columns:
        top_sites["kinsub_site_id"] = top_sites["protein_Id"].astype(str) + "_" + top_sites["PhosSites"].astype(str)
    n_extra_added = 0
    if extra_site_ids:
        all_sites = dynamic_sites
        if "kinsub_site_id" not in all_sites.columns:
            all_sites = all_sites.assign(kinsub_site_id=all_sites["protein_Id"].astype(str) + "_" + all_sites["PhosSites"].astype(str))
        extra = all_sites.loc[all_sites["kinsub_site_id"].isin(set(extra_site_ids))
                              & ~all_sites["kinsub_site_id"].isin(set(top_sites["kinsub_site_id"]))]
        n_extra_added = int(extra["kinsub_site_id"].nunique())
        top_sites = pd.concat([top_sites, extra], ignore_index=True)
    top_sites = top_sites.drop_duplicates("kinsub_site_id", keep="first")

    top_site_ids = set(top_sites["kinsub_site_id"])
    kinase_ids = set(kinsub["source"].astype(str).unique())
    filtered = kinsub.loc[kinsub["target"].isin(top_site_ids)].copy()
    filtered = (
        filtered.groupby(["source", "target"], as_index=False)
        .agg(score=("score", "max"), resources=("resource", lambda x: ";".join(sorted(set(map(str, x))))))
    )

    if multisite_mode not in {"exclude", "expand"}:
        raise ValueError("multisite_mode must be 'exclude' or 'expand'")
    if multisite_rule not in {"any", "all"}:
        raise ValueError("multisite_rule must be 'any' or 'all'")
    multi = top_sites.loc[top_sites["PhosSites"].astype(str).str.contains(";", regex=False),
                          ["kinsub_site_id", "protein_Id", "PhosSites"]]
    n_multisite_edges = 0
    if multisite_mode == "expand" and len(multi):
        # One row per (multi-site node, constituent residue in kinase-substrate format).
        residue_map = multi.assign(residue=multi["PhosSites"].astype(str).str.split(";")).explode("residue")
        residue_map["residue_target"] = residue_map["protein_Id"].astype(str) + "_" + residue_map["residue"]
        residue_map["n_residues"] = residue_map.groupby("kinsub_site_id")["residue"].transform("nunique")
        per_residue = kinsub.loc[kinsub["target"].isin(set(residue_map["residue_target"]))]
        per_residue = (
            per_residue.groupby(["source", "target"], as_index=False)
            .agg(score=("score", "max"), resources=("resource", lambda x: ";".join(sorted(set(map(str, x))))))
        )
        hits = per_residue.merge(residue_map[["kinsub_site_id", "residue_target", "residue", "n_residues"]],
                                 left_on="target",
                                 right_on="residue_target",)
        expanded = (
            hits.groupby(["source", "kinsub_site_id"], as_index=False)
            .agg(score_max=("score", "max"),
                 score_min=("score", "min"),
                 n_hit=("residue", "nunique"),
                 n_residues=("n_residues", "first"),
                 resources=("resources", lambda x: ";".join(sorted(set(";".join(x).split(";"))))),
                 via_residues=("residue", lambda x: ";".join(sorted(set(x)))))
        )
        if multisite_rule == "all":
            expanded = expanded.loc[expanded["n_hit"] == expanded["n_residues"]].assign(score=lambda t: t["score_min"])
        else:
            expanded = expanded.assign(score=lambda t: t["score_max"])
        expanded = expanded.rename(columns={"kinsub_site_id": "target"})[["source", "target", "score", "resources", "via_residues"]]
        n_multisite_edges = len(expanded)
        filtered = pd.concat([filtered, expanded], ignore_index=True)

    graph = nx.DiGraph()
    graph.add_node(root_name, node_type="root", dynamic_exempt=True)
    graph.add_node(sink_name, node_type="sink", dynamic_exempt=True)
    add_kinase_node(graph, root_kinase, root_kinase)
    graph.add_edge(root_name, root_kinase, edge_type="root_to_kinase", weight=1.0)

    site_metadata = top_sites.set_index("kinsub_site_id").to_dict("index")
    for site_id, row in site_metadata.items():
        graph.add_node(
            site_id,
            node_type="phosphosite",
            protein_site_id=row["protein_site_id"],
            protein_name=row["protein_name"],
            protein_id=row["protein_Id"],
            phosphosite=row["PhosSites"],
            activation_time=int(row["peak_fc_time_min"]),
            peak_log2_fc_vs_starve=float(row["peak_log2_fc_vs_starve"]),
            peak_abs_log2_fc_vs_starve=float(row["peak_abs_log2_fc_vs_starve"]),
            dynamic_exempt=False,
        )

    for kinase_id in filtered["source"].astype(str).unique():
        add_kinase_node(graph, kinase_id, root_kinase)

    for row in filtered.itertuples(index=False):
        edge_attrs = {"edge_type": "kinase_to_phosphosite",
                      "weight": float(row.score),
                      "resources": row.resources,}
        via = getattr(row, "via_residues", None)
        if isinstance(via, str):
            edge_attrs["via_residues"] = via
        graph.add_edge(row.source, row.target, **edge_attrs)

    kinase_site_count = 0
    tf_site_count = 0
    for site_id, row in site_metadata.items():
        protein_id = str(row["protein_Id"])
        if protein_id in kinase_ids:
            add_kinase_node(graph, protein_id, root_kinase)
            graph.add_edge(site_id, protein_id, edge_type="phosphosite_to_kinase", weight=1.0)
            kinase_site_count += 1
        if protein_id in tf_protein_ids:
            graph.add_edge(site_id, sink_name, edge_type="tf_phosphosite_to_sink", weight=1.0)
            tf_site_count += 1

    reachable = (nx.descendants(graph, root_name) | {root_name}) if prune else set(graph.nodes)
    pruned = graph.subgraph(reachable).copy()
    stats = {
        "n_top_dynamic_sites": len(top_sites),
        "n_extra_sites_added": n_extra_added,
        "multisite_mode": multisite_mode,
        "n_multisite_sites_in_top": len(multi),
        "n_multisite_kinase_edges": n_multisite_edges,
        "n_multisite_sites_kept_after_prune": sum(1 for n in reachable if ";" in str(n)),
        "n_kinsub_rows_targeting_top_sites": int(kinsub["target"].isin(top_site_ids).sum()),
        "n_unique_kinase_site_edges_targeting_top_sites": len(filtered),
        "n_top_sites_on_kinase_proteins": kinase_site_count,
        "n_top_sites_on_tf_proteins": tf_site_count,
        "pre_prune_nodes": graph.number_of_nodes(),
        "pre_prune_edges": graph.number_of_edges(),
        "post_prune_nodes": pruned.number_of_nodes(),
        "post_prune_edges": pruned.number_of_edges(),
        "sink_reachable_from_root": sink_name in pruned,
    }
    return pruned, stats


def prune_to_root(graph: nx.DiGraph,
                  root_name: str = ROOT,
                  sink_name: str = SINK,) -> tuple[nx.DiGraph, dict]:
    """
    Keep only the nodes reachable from ROOT — the pruning step of build_candidate_graph, run
    separately so that it can come after add_core_pathway_nodes.

    Why it matters: build_candidate_graph prunes before the core prior-knowledge edges exist, so
    a kinase reachable only through them (MEK via EGFR -> GRB2 -> SOS1 -> RAS -> RAF -> MEK) is
    removed together with every site it writes. With KINASE_PRIORITY = "literature_first" this
    can empty the graph: the predicted EGFR writes onto MAPK1 Y187, SRC Y419, SHC1 Y427 ... are
    replaced by their curated writers, which are then unreachable (hme1_diaPASEF WT/EGF:
    2,190 -> 18 nodes, infeasible ILP). Call build_candidate_graph(prune=False), then
    add_core_pathway_nodes, then this function.

    Args:
      graph: Candidate graph, typically from add_core_pathway_nodes on an unpruned graph.
      root_name: Key of the artificial root node.
      sink_name: Key of the artificial sink node.

    Returns:
      Tuple of (pruned copy of graph, statistics dict: pre_prune_nodes, pre_prune_edges,
      post_prune_nodes, post_prune_edges, n_multisite_sites_kept_after_prune,
      sink_reachable_from_root).
    """
    reachable = nx.descendants(graph, root_name) | {root_name}
    pruned = graph.subgraph(reachable).copy()
    stats = {"pre_prune_nodes": graph.number_of_nodes(),
             "pre_prune_edges": graph.number_of_edges(),
             "post_prune_nodes": pruned.number_of_nodes(),
             "post_prune_edges": pruned.number_of_edges(),
             "n_multisite_sites_kept_after_prune": sum(1 for n, d in pruned.nodes(data=True)
                                                       if d.get("node_type") == "phosphosite" and ";" in str(n)),
             "sink_reachable_from_root": sink_name in pruned,}
    return pruned, stats


# ── 4. The ILP ───────────────────────────────────────────────────────────────────────────


def dynamic_rpcst_selection(
    network: nx.DiGraph,
    prizes: Dict[str, float],
    activation_times: Optional[Dict[str, float]] = None,
    receptors: Optional[Sequence[str]] = None,
    tfs: Optional[Sequence[str]] = None,
    root_name: str = ROOT,
    sink_name: str = SINK,
    n_edges: Optional[int] = None,
    node_penalty: float = DEFAULT_NODE_COST,
    edge_weight_attr: str = "weight",
    time_attr: str = "activation_time",
    allow_equal_time: bool = True,
    drop_missing_times: bool = False,
    dynamic_exempt_nodes: Optional[Sequence[str]] = None,
    latent_time_nodes: Optional[Sequence[str]] = None,
    latent_time_allowed_values: Optional[Sequence[float]] = ALLOWED_ACTIVATION_TIMES,
    latent_time_penalty: float = 1e-6,
    solver: Optional[str] = None,
    verbose: int = 0,
    mip: float = DEFAULT_MIP_GAP,
    time_limit: int = DEFAULT_TIME_LIMIT_S,
    include_artificial_terminals: bool = False,
    return_problem: bool = False,
    receptor_kinase: str = EGFR_UNIPROT,
    required_node_groups: Optional[Dict[str, Sequence[str]]] = None,
    leaf_nodes: Optional[Sequence[str]] = None,
    strict_sink_reach: bool = False,
    feedback_node_penalty: float = 0.0,
    feedback_writer_rule: str = "downstream",
    feedback_allow_autophosphorylation: bool = True,
    min_sink_in_edges: int = 1,
    sites_feed_own_protein: bool = False,
) -> object:
    """
    Select a temporally coherent rooted subnetwork by solving a prize-collecting ILP.

    Formulates and solves a mixed-integer program over binary node and edge variables. The
    objective trades unrealised phosphosite prize against edge cost and a per-node penalty, so a
    larger node_penalty yields a smaller network. Selection is constrained so that every chosen
    node has both incoming and outgoing selected support, the result is acyclic and rooted, and
    no selected edge runs backwards in time. Kinases listed as latent have their activation time
    chosen by the solver from a discrete set; phosphosites keep their measured peak time.

    Edges that already violate the temporal order between two known times are removed before the
    ILP is built, rather than being left for the solver to reject.

    Args:
      network: Candidate directed graph. Any existing root or sink node is stripped and replaced
        by artificial terminals created inside this function.
      prizes: Mapping of node key to prize collected when that node is selected. Negative values
        are clamped to zero.
      activation_times: Mapping of node key to fixed activation time in minutes. When None, the
        times are read from the time_attr node attribute.
      receptors: Nodes the artificial root connects to. When None, the root kinase is detected
        from the node attributes.
      tfs: Nodes that connect to the artificial sink. When None, they are detected from the
        existing tf_phosphosite_to_sink edges.
      root_name: Key used for the artificial root node.
      sink_name: Key used for the artificial sink node.
      n_edges: Exact number of biological edges to select. None lets the objective choose the
        network size.
      node_penalty: Cost charged for every selected biological node.
      edge_weight_attr: Edge attribute holding the interaction confidence. Edge cost is
        1 - weight, or zero when every weight equals 1.
      time_attr: Node attribute holding the measured activation time.
      allow_equal_time: When True, an edge may connect two nodes with the same activation time;
        when False, the source must be strictly earlier.
      drop_missing_times: When True, edges whose endpoints have no activation time are dropped;
        when False, a missing time on a latent-adjacent edge raises ValueError.
      dynamic_exempt_nodes: Nodes exempt from the temporal constraints, in addition to any node
        already carrying dynamic_exempt=True.
      latent_time_nodes: Nodes whose activation time the solver chooses, in addition to any node
        already carrying latent_time=True.
      latent_time_allowed_values: Discrete set of activation times a latent node may take.
      latent_time_penalty: Small weight on the sum of latent times, breaking ties towards earlier
        activation.
      solver: CVXPY solver name. None resolves to default_solver().
      verbose: Passed to the solver as its verbosity flag.
      mip: Relative MIP optimality gap at which the solver may stop.
      time_limit: Solver time limit in seconds.
      include_artificial_terminals: When True, the artificial root and sink are kept in the
        returned subgraph; when False they are removed.
      return_problem: Selects the return type, see below.
      receptor_kinase: UniProt accession used to detect the root kinase when receptors is None.
      required_node_groups: Optional mapping of group name to candidate node keys. For every
        group the constraint C7, sum of x_i over its members >= 1, forces at least one member
        into the selected network (e.g. {'RAF': ['P15056', 'P04049', 'P10398']}). Members
        absent from the graph are ignored; a group with no member left raises ValueError. Hard
        constraints can make the ILP infeasible, which shows up as result['status'] ==
        'infeasible' and an empty subgraph. None (the default) adds nothing.
      leaf_nodes: Optional nodes allowed to END a path, i.e. exempt from C3 (they need no
        selected outgoing edge). Passing every phosphosite reproduces version 2's "any site may be
        a leaf" (dynamic_network_v2.ipynb §4.1): a responding site no longer has to lie on a path
        to a transcription factor, so its prize can actually be collected. SINK still needs at
        least one incoming edge (C4), so one TF path is still required. None (the default) keeps
        the original rule that every path ends at a TF.
      strict_sink_reach: When True, adds constraint C9: every selected node must lie on a
        selected path that ends at SINK. Plain C3 only asks for *some* selected outgoing edge,
        so a node can end in a dead-end branch (e.g. a kinase selected only to phosphorylate a
        feedback site). C9 uses a reach indicator z per node (z_SINK = 1; z_u = 1 only through
        a selected edge into a node with z = 1; C4 keeps this well founded). Exempt: SINK,
        feedback-state nodes, nodes in leaf_nodes, and a site whose selected feedback edge
        closes a loop (x_site <= z_site + selected feedback out-edges). Without feedback nodes
        or leaf_nodes it is implied by C3 + C4 and changes nothing. Default False.
      feedback_node_penalty: Cost per selected feedback-state node (section 13). Default 0.0,
        because P* is a state of protein P, whose node is already charged node_penalty; the
        cost of a feedback loop is then that of its site and its kinase edge, like a leaf.
      feedback_writer_rule: [feedback] Which writer may close a loop (constraint C10).
        "downstream" (default): a site -> P* edge is allowed only when the site is written, in
        the selected network, by P itself (autophosphorylation) or by a kinase W that lies
        deeper than P (C4 distance d_W >= d_P + 1) and is not active before P (t_W >= t_P).
        A site written by a kinase upstream of P (MEK -> ERK T185) must then feed P itself
        (site -> P, so t_P >= t_site) or stay out. "any" is the original rule: every site on a
        selected P may close onto P*, whoever writes it. That let the solver route P's own
        activating sites to P*, leave P without a lower time bound and pin it at t = 0 through
        the latent-time tie-break, and those writes were then reported as feedback. "deeper"
        is necessary for downstream, not sufficient: W on a deeper parallel branch still passes
        (feedback_loop_report labels it 'parallel').
      feedback_allow_autophosphorylation: [feedback] With feedback_writer_rule="downstream", whether
        P writing its own site counts as a writer that may close onto P*. Default True. The
        loop-only network (section 16) sets False, so autophosphorylation cannot justify a node.
      min_sink_in_edges: Minimum number of selected edges into SINK (C4). Default 1, the original
        "at least one TF path". The loop-only network (section 16), where SINK is reached through
        P* nodes, uses it as the minimum number of closed loops; 0 allows a network with none.
      sites_feed_own_protein: Constraint C11. When True, a selected site whose graph has an edge
        into its own protein node (site -> P) must use it or close a loop (site -> P*). Without it
        a site exempted as a leaf (e.g. a core site in the loop-only network) can be selected
        while dangling, and P loses the lower time bound t_P >= t_site that its own site would
        give. Sites with no such edge (e.g. EGFR's, the root being fixed at 0) are not affected.
        Default False.

    Feedback-state nodes (node_type 'feedback_state', attribute feedback_of = P, built by
    add_feedback_state_nodes) are detected from the node attributes. For each, constraint C8
    x_P* <= x_P allows P* only when its protein P is selected, and P* is exempt from C3 (it is
    the end of the loop). Graphs without such nodes run exactly as before.

    Returns:
      When return_problem is False, the selected subgraph as a DiGraph whose nodes carry
      assigned_activation_time. When True, a dict holding that subgraph under 'subgraph' plus the
      solver status, objective value, the selected edges, the full candidate node and edge lists,
      the raw variable values, the chosen latent times and the CVXPY problem object. Note that
      'nodes' and 'edges' are the candidate lists, not the selected ones. Raises ValueError if no
      receptor or no TF terminal survives in the graph.
    """
    if solver is None:
        solver = default_solver()
    if receptors is None:
        receptors = [n for n, d in network.nodes(data=True)
                     if d.get("node_type") == "kinase" and n == receptor_kinase]
    if tfs is None:
        tfs = [u for u, v, d in network.edges(data=True) if v == sink_name and d.get("edge_type") == "tf_phosphosite_to_sink"]
    receptors = [n for n in receptors if n in network]
    tfs = [n for n in tfs if n in network]
    if not receptors:
        raise ValueError("dynamic_rpcst_selection requires at least one receptor/root kinase node")
    if not tfs:
        raise ValueError("dynamic_rpcst_selection requires at least one TF phosphosite output node")

    if activation_times is None:
        activation_times = {n: data[time_attr] for n, data in network.nodes(data=True) if time_attr in data}

    dynamic_exempt_nodes = set(dynamic_exempt_nodes or [])
    dynamic_exempt_nodes.update(n for n, d in network.nodes(data=True) if d.get("dynamic_exempt", False))
    latent_time_nodes = set(latent_time_nodes or [])
    latent_time_nodes.update(n for n, d in network.nodes(data=True) if d.get("latent_time", False))
    dynamic_exempt_nodes -= latent_time_nodes

    ph_net = nx.DiGraph()
    for node, data in network.nodes(data=True):
        if node not in {root_name, sink_name}:
            ph_net.add_node(node, **data)
    ph_net.add_node(root_name, node_type="artificial_root")
    ph_net.add_node(sink_name, node_type="artificial_sink")

    original_edges: list[tuple[str, str]] = []
    for u, v, data in network.edges(data=True):
        if u in {root_name, sink_name} or v in {root_name, sink_name}:
            continue
        is_dynamic_exempt_edge = u in dynamic_exempt_nodes or v in dynamic_exempt_nodes
        has_latent_time_endpoint = u in latent_time_nodes or v in latent_time_nodes
        if not is_dynamic_exempt_edge and has_latent_time_endpoint:
            for node in (u, v):
                if node not in latent_time_nodes and node not in activation_times:
                    if drop_missing_times:
                        break
                    raise ValueError(
                        f"Edge {(u, v)!r} is incident to a latent-time node, "
                        f"but non-latent endpoint {node!r} has no activation time"
                    )
            else:
                ph_net.add_edge(u, v, **data, artificial=False)
                original_edges.append((u, v))
            continue
        if not is_dynamic_exempt_edge:
            u_time = activation_times.get(u)
            v_time = activation_times.get(v)
            if u_time is None or v_time is None:
                if drop_missing_times:
                    continue
            elif allow_equal_time:
                if u_time > v_time:
                    continue
            elif u_time >= v_time:
                continue
        ph_net.add_edge(u, v, **data, artificial=False)
        original_edges.append((u, v))

    for receptor in receptors:
        ph_net.add_edge(root_name, receptor, weight=1.0, edge_type="root_to_kinase", artificial=True)
    for tf in tfs:
        ph_net.add_edge(tf, sink_name, weight=1.0, edge_type="tf_phosphosite_to_sink", artificial=True)

    nodes = list(ph_net.nodes())
    edges = list(ph_net.edges())
    node_indices = {node: i for i, node in enumerate(nodes)}
    edge_indices = {edge: i for i, edge in enumerate(edges)}
    source_indices = [node_indices[u] for u, _ in edges]
    target_indices = [node_indices[v] for _, v in edges]
    original_edge_indices = [edge_indices[e] for e in original_edges]
    prize_indices = [node_indices[n] for n in prizes if n in node_indices]
    prize_values = np.array([max(float(prizes[n]), 0.0) for n in prizes if n in node_indices])

    edge_weights = np.array([float(ph_net[u][v].get(edge_weight_attr, 1.0)) for u, v in edges])
    edge_costs = 1 - edge_weights if not np.all(edge_weights == 1) else np.zeros(len(edges))

    node_vars = cp.Variable(len(nodes), boolean=True)
    edge_vars = cp.Variable(len(edges), boolean=True)
    distance_vars = cp.Variable(len(nodes), integer=True)

    latent_nodes = [node for node in nodes if node in latent_time_nodes]
    latent_time_indices = {node: i for i, node in enumerate(latent_nodes)}
    latent_time_vars = cp.Variable(len(latent_nodes), integer=True) if latent_nodes else None

    M = len(nodes) + 1
    constraints = []

    # C1. Edge-to-node coupling.
    constraints += [
        edge_vars <= node_vars[source_indices],
        edge_vars <= node_vars[target_indices],
    ]

    in_edges: Dict[str, list[int]] = {node: [] for node in nodes}
    out_edges: Dict[str, list[int]] = {node: [] for node in nodes}
    for edge_i, (u, v) in enumerate(edges):
        out_edges[u].append(edge_i)
        in_edges[v].append(edge_i)

    # C2. Every selected non-root node has incoming selected support.
    for node in nodes:
        if node == root_name:
            continue
        incoming = in_edges[node]
        constraints.append(node_vars[node_indices[node]] <= cp.sum(edge_vars[incoming]) if incoming else node_vars[node_indices[node]] <= 0)

    # Feedback-state nodes P* (section 13): node -> its protein P.
    feedback_of = {node: str(ph_net.nodes[node]["feedback_of"]) for node in nodes
                   if ph_net.nodes[node].get("node_type") == "feedback_state"}

    # C3. Every selected non-sink node has outgoing selected continuation.
    # [leaf option] nodes in leaf_nodes are exempt and may end a path.
    # [feedback] feedback-state nodes are exempt: they close a loop and have no out-edges.
    leaf_set = set(leaf_nodes or [])
    for node in nodes:
        if node == sink_name or node in leaf_set or node in feedback_of:
            continue
        outgoing = out_edges[node]
        constraints.append(node_vars[node_indices[node]] <= cp.sum(edge_vars[outgoing]) if outgoing else node_vars[node_indices[node]] <= 0)

    # C4. Rooted acyclic ordering.
    constraints += [
        node_vars[node_indices[root_name]] == 1,
        node_vars[node_indices[sink_name]] == 1,
        distance_vars >= 0,
        distance_vars <= M * node_vars,
        distance_vars[node_indices[root_name]] == 0,
    ]
    constraints.append(cp.sum(edge_vars[out_edges[root_name]]) >= 1)
    # constraints.append(cp.sum(edge_vars[in_edges[sink_name]]) >= 1)   # before min_sink_in_edges
    if min_sink_in_edges > 0:
        constraints.append(cp.sum(edge_vars[in_edges[sink_name]]) >= int(min_sink_in_edges))
    constraints.append(distance_vars[target_indices] >= distance_vars[source_indices] + 1 - M * (1 - edge_vars))

    # C5. Temporal ordering with latent kinase activation times.
    if latent_nodes:
        allowed_times = np.array(sorted(set(map(float, latent_time_allowed_values))))
        if len(allowed_times) == 0:
            raise ValueError("latent_time_allowed_values cannot be empty")
        min_time, max_time = float(allowed_times.min()), float(allowed_times.max())
        time_M = (max_time - min_time) + 1
        choice_vars = cp.Variable((len(latent_nodes), len(allowed_times)), boolean=True)
        constraints += [
            cp.sum(choice_vars, axis=1) == 1,
            latent_time_vars == choice_vars @ allowed_times,
            latent_time_vars >= min_time,
            latent_time_vars <= max_time,
        ]

        def time_expr(node: str):
            """
            Return the activation time of a node as either a CVXPY expression or a constant.

            Args:
              node: Node key to resolve.

            Returns:
              The node's CVXPY time variable when its time is latent, a float when its time is fixed, or
              None when the node has no activation time at all, in which case the caller skips the
              temporal constraint for any edge touching it.
            """
            if node in latent_time_indices:
                return latent_time_vars[latent_time_indices[node]]
            if node in activation_times:
                return float(activation_times[node])
            return None

        for edge_i, (u, v) in enumerate(edges):
            if ph_net[u][v].get("artificial", False):
                continue
            u_time = time_expr(u)
            v_time = time_expr(v)
            if u_time is None or v_time is None:
                continue
            if allow_equal_time:
                constraints.append(u_time <= v_time + time_M * (1 - edge_vars[edge_i]))
            else:
                constraints.append(u_time + 1 <= v_time + time_M * (1 - edge_vars[edge_i]))

    # C7. Optional forced node groups: at least one member of every group is selected.
    for group_name, members in (required_node_groups or {}).items():
        member_indices = [node_indices[n] for n in members if n in node_indices and n not in {root_name, sink_name}]
        if not member_indices:
            raise ValueError(f"Required node group {group_name!r} has no member in the candidate graph")
        constraints.append(cp.sum(node_vars[member_indices]) >= 1)

    # C8. [feedback] P* may be selected only when its protein P is selected in the network.
    for fb_node, protein in feedback_of.items():
        if protein in node_indices:
            constraints.append(node_vars[node_indices[fb_node]] <= node_vars[node_indices[protein]])
        else:
            constraints.append(node_vars[node_indices[fb_node]] <= 0)

    # C9. [strict reach] every selected node lies on a selected path to SINK, except the end of a
    # feedback loop. reach_vars z: z_SINK = 1, z_u <= sum of w_e over u's out-edges, where
    # w_e <= y_e and w_e <= z_target. The selected edges are acyclic (C4), so z = 1 certifies a
    # real path to SINK. w can stay continuous: with z binary, w_e > 0 needs z_target = 1.
    reach_vars = None
    if strict_sink_reach:
        reach_vars = cp.Variable(len(nodes), boolean=True)
        reach_flow = cp.Variable(len(edges), nonneg=True)
        constraints += [
            reach_flow <= edge_vars,
            reach_flow <= reach_vars[target_indices],
            reach_vars <= node_vars,
            reach_vars[node_indices[sink_name]] == 1,
        ]
        for node in nodes:
            if node == sink_name:
                continue
            outgoing = out_edges[node]
            constraints.append(reach_vars[node_indices[node]] <= cp.sum(reach_flow[outgoing]) if outgoing else reach_vars[node_indices[node]] <= 0)
            if node in feedback_of or node in leaf_set:
                continue
            feedback_out = [e for e in outgoing if edges[e][1] in feedback_of]
            closes_loop = cp.sum(edge_vars[feedback_out]) if feedback_out else 0
            constraints.append(node_vars[node_indices[node]] <= reach_vars[node_indices[node]] + closes_loop)

    # C10. [feedback] who may close a loop (feedback_writer_rule="downstream"). A site -> P* edge
    # needs a selected writer edge W -> site with W = P (autophosphorylation) or W deeper than P
    # and not earlier: y_k <= x(W -> site), d_W >= d_P + 1 - M(1 - y_k), t_W >= t_P - T(1 - y_k),
    # and x(site -> P*) <= sum of the allowed writers' indicators.
    if feedback_writer_rule not in {"downstream", "any"}:
        raise ValueError(f"feedback_writer_rule must be 'downstream' or 'any', got {feedback_writer_rule!r}")
    if feedback_of and feedback_writer_rule == "downstream":
        def node_time(node: str):
            """
            Return a node's activation time as a CVXPY expression or a constant.

            Args:
              node: Node key.

            Returns:
              The latent time variable, the fixed time as a float, or None when the node has none.
            """
            if latent_time_vars is not None and node in latent_time_indices:
                return latent_time_vars[latent_time_indices[node]]
            if node in activation_times:
                return float(activation_times[node])
            return None

        all_times = [float(t) for t in activation_times.values()] + [float(t) for t in (latent_time_allowed_values or [])]
        time_big_m = (max(all_times) - min(all_times) + 1) if all_times else 1.0
        writer_pairs = []   # (feedback edge index, writer edge index, writer, protein)
        self_writers: Dict[int, list] = {}
        for edge_i, (site, fb_node) in enumerate(edges):
            if fb_node not in feedback_of:
                continue
            protein = feedback_of[fb_node]
            self_writers.setdefault(edge_i, [])
            if protein not in node_indices:
                continue   # C8 already forbids this P*
            for in_i in in_edges[site]:
                writer = edges[in_i][0]
                if ph_net[writer][site].get("edge_type") != "kinase_to_phosphosite":
                    continue
                if writer == protein:
                    if feedback_allow_autophosphorylation:
                        self_writers[edge_i].append(in_i)
                else:
                    writer_pairs.append((edge_i, in_i, writer, protein))
        writer_ok = cp.Variable(len(writer_pairs), boolean=True) if writer_pairs else None
        allowed: Dict[int, list] = {edge_i: [edge_vars[i] for i in ins] for edge_i, ins in self_writers.items()}
        for k, (edge_i, in_i, writer, protein) in enumerate(writer_pairs):
            constraints += [
                writer_ok[k] <= edge_vars[in_i],
                distance_vars[node_indices[writer]] >= distance_vars[node_indices[protein]] + 1 - M * (1 - writer_ok[k]),
            ]
            t_writer, t_protein = node_time(writer), node_time(protein)
            if t_writer is not None and t_protein is not None:
                constraints.append(t_writer >= t_protein - time_big_m * (1 - writer_ok[k]))
            allowed[edge_i].append(writer_ok[k])
        for edge_i, terms in allowed.items():
            constraints.append(edge_vars[edge_i] <= (sum(terms) if terms else 0))

    # C11. [own protein] a selected site with an edge into its own protein P uses it, or closes a
    # loop onto P*: x_site <= x(site -> P) + x(site -> P*).
    if sites_feed_own_protein:
        for node in nodes:
            data = ph_net.nodes[node]
            if data.get("node_type") != "phosphosite":
                continue
            protein = str(data.get("protein_id"))
            own = [e for e in out_edges[node]
                   if edges[e][1] == protein
                   or (edges[e][1] in feedback_of and feedback_of[edges[e][1]] == protein)]
            if any(edges[e][1] == protein for e in own):
                constraints.append(node_vars[node_indices[node]] <= cp.sum(edge_vars[own]))

    # C6. Optional exact biological edge count.
    if n_edges is not None:
        selected_original_edges = cp.sum(edge_vars[original_edge_indices]) if original_edge_indices else 0
        constraints.append(selected_original_edges == n_edges)

    missed_prize = cp.sum(cp.multiply(prize_values, 1 - node_vars[prize_indices])) if len(prize_indices) else 0
    biological_node_indices = [node_indices[n] for n in nodes if n not in {root_name, sink_name} and n not in feedback_of]
    selected_node_cost = node_penalty * cp.sum(node_vars[biological_node_indices])
    if feedback_of and feedback_node_penalty:
        selected_node_cost = selected_node_cost + feedback_node_penalty * cp.sum(node_vars[[node_indices[n] for n in feedback_of]])
    latent_time_cost = latent_time_penalty * cp.sum(latent_time_vars) if latent_time_vars is not None else 0
    objective = cp.Minimize(missed_prize + cp.sum(cp.multiply(edge_costs, edge_vars)) + selected_node_cost + latent_time_cost)

    problem = cp.Problem(objective, constraints)
    solve_kwargs = {"solver": solver, "verbose": bool(verbose)}
    if solver == "GUROBI":
        solve_kwargs.update({"time_limit": time_limit, "mipGap": mip})
    elif solver == "SCIPY":
        solve_kwargs["scipy_options"] = {"time_limit": float(time_limit), "mip_rel_gap": float(mip)}
    problem.solve(**solve_kwargs)

    selected_edges = [] if edge_vars.value is None else [edge for edge, value in zip(edges, edge_vars.value) if value > 0.5]
    subgraph = nx.edge_subgraph(ph_net, selected_edges).copy()
    if not include_artificial_terminals:
        subgraph.remove_nodes_from([root_name, sink_name])

    latent_time_values = {}
    if latent_time_vars is not None and latent_time_vars.value is not None:
        latent_time_values = {node: float(value) for node, value in zip(latent_nodes, latent_time_vars.value)}
    for node in subgraph.nodes():
        if node in activation_times:
            subgraph.nodes[node]["assigned_activation_time"] = float(activation_times[node])
        elif node in latent_time_values:
            subgraph.nodes[node]["assigned_activation_time"] = latent_time_values[node]

    result = {
        "subgraph": subgraph,
        "status": problem.status,
        "objective_value": problem.value,
        "selected_edges": selected_edges,
        "candidate_original_edges": original_edges,
        "nodes": nodes,
        "edges": edges,
        "node_values": node_vars.value,
        "edge_values": edge_vars.value,
        "distance_values": distance_vars.value,
        "latent_time_values": latent_time_values,
        "reach_values": None if reach_vars is None else reach_vars.value,
        "problem": problem,
    }
    return result if return_problem else subgraph


def prepare_solver_inputs(candidate_graph: nx.DiGraph,
                          root_kinase: str = EGFR_UNIPROT,
                          root_name: str = ROOT,
                          sink_name: str = SINK,):
    """
    Derive the arguments dynamic_rpcst_selection needs from the candidate graph.

    Strips the explicit ROOT and SINK so the optimiser can add its own artificial terminals,
    collects the phosphosite prizes and measured activation times, pins the root kinase at time
    zero, and lists the kinases whose activation time is left to the solver.

    Args:
      candidate_graph: Candidate graph as returned by build_candidate_graph, still carrying its
        ROOT and SINK nodes.
      root_kinase: UniProt accession of the receptor kinase the network is rooted at.
      root_name: Key of the artificial root node to strip.
      sink_name: Key of the artificial sink node to strip.

    Returns:
      Tuple of (solver_graph, prizes, receptors, tf_sites, latent_time_nodes, activation_times).
      solver_graph is the candidate graph without ROOT and SINK; prizes maps each phosphosite to
      its absolute peak log2 fold change; receptors is the single-element root kinase list;
      tf_sites are the phosphosites that fed the sink; latent_time_nodes are all kinases except
      the root; activation_times holds the measured site times plus the root kinase at 0.
    """
    solver_graph = candidate_graph.copy()
    tf_sites = sorted({
        source for source, target, data in solver_graph.edges(data=True)
        if target == sink_name and data.get("edge_type") == "tf_phosphosite_to_sink"
    })
    solver_graph.remove_nodes_from([root_name, sink_name])

    prizes = {
        node: float(data["peak_abs_log2_fc_vs_starve"])
        for node, data in solver_graph.nodes(data=True)
        if data.get("node_type") == "phosphosite" and "peak_abs_log2_fc_vs_starve" in data
    }
    activation_times = {
        node: int(data["activation_time"])
        for node, data in solver_graph.nodes(data=True)
        if data.get("node_type") == "phosphosite" and "activation_time" in data
    }
    activation_times[root_kinase] = 0
    latent_time_nodes = [
        node for node, data in solver_graph.nodes(data=True)
        if data.get("node_type") == "kinase" and node != root_kinase
    ]
    return solver_graph, prizes, [root_kinase], tf_sites, latent_time_nodes, activation_times


# ── 5. Validation ────────────────────────────────────────────────────────────────────────


def selected_with_artificial_terminals(result: dict) -> nx.DiGraph:
    """
    Rebuild the selected network with its artificial root and sink edges retained.

    Used only for the connectivity check, since the returned subgraph of the optimiser has the
    artificial terminals removed and therefore no longer shows a ROOT to SINK path.

    Args:
      result: Result dict from dynamic_rpcst_selection called with return_problem=True.

    Returns:
      DiGraph containing the selected edges. Note that the nodes are taken from result['nodes'],
      which is the full candidate node list, so the graph also holds unselected isolated nodes;
      only its edges describe the selection.
    """
    full = nx.DiGraph()
    full.add_nodes_from(result["nodes"])
    full.add_edges_from(result["selected_edges"])
    return full


def temporal_violations(graph: nx.DiGraph) -> list[tuple[str, str, float, float]]:
    """
    List selected edges that run backwards in time, which the constraints should make impossible.

    Args:
      graph: Selected network whose nodes carry assigned_activation_time. Edges flagged
        artificial and edges with a missing time at either end are skipped.

    Returns:
      List of (source, target, source_time, target_time) tuples for every edge whose source
      activates later than its target, using a 1e-6 minute tolerance. An empty list means the
      temporal ordering holds throughout.
    """
    violations = []
    for source, target, data in graph.edges(data=True):
        if data.get("artificial", False):
            continue
        source_time = graph.nodes[source].get("assigned_activation_time")
        target_time = graph.nodes[target].get("assigned_activation_time")
        if source_time is None or target_time is None:
            continue
        if float(source_time) > float(target_time) + 1e-6:
            violations.append((source, target, float(source_time), float(target_time)))
    return violations


# ── 6. Outputs ───────────────────────────────────────────────────────────────────────────


def write_selected_outputs(graph: nx.DiGraph, summary: dict, prefix: Path) -> dict:
    """
    Write the selected network to disk as a pickle, two CSV tables and a JSON summary.

    Args:
      graph: Selected network to serialise.
      summary: Validation and solver summary dict, written verbatim as JSON.
      prefix: Path prefix the four output paths are derived from by appending
        .selected_graph.pkl, .selected_nodes.csv, .selected_edges.csv and .summary.json. Parent
        directories are created if missing, and existing files at these paths are overwritten.

    Returns:
      Dict mapping the keys 'pickle', 'nodes_csv', 'edges_csv' and 'summary_json' to the written
      paths as strings.
    """
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "pickle": prefix.with_suffix(".selected_graph.pkl"),
        "nodes_csv": prefix.with_suffix(".selected_nodes.csv"),
        "edges_csv": prefix.with_suffix(".selected_edges.csv"),
        "summary_json": prefix.with_suffix(".summary.json"),
    }
    with paths["pickle"].open("wb") as fh:
        pickle.dump(graph, fh)

    node_rows = []
    for node, data in graph.nodes(data=True):
        row = {"node": node}
        row.update(data)
        node_rows.append(row)
    edge_rows = []
    for source, target, data in graph.edges(data=True):
        row = {"source": source, "target": target}
        row.update(data)
        edge_rows.append(row)

    pd.DataFrame(node_rows).to_csv(paths["nodes_csv"], index=False)
    pd.DataFrame(edge_rows).to_csv(paths["edges_csv"], index=False)
    with paths["summary_json"].open("w") as fh:
        json.dump(summary, fh, indent=2)
    return {key: str(value) for key, value in paths.items()}


# ── 7. Graphviz rendering ────────────────────────────────────────────────────────────────


def quote_dot(value: object) -> str:
    """
    Render a value as a quoted DOT string literal, escaping backslashes and double quotes.

    Args:
      value: Any object; converted with str() before escaping.

    Returns:
      The string surrounded by double quotes and safe to paste into a DOT attribute.
    """
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"') + '"'


def html_escape(text: object) -> str:
    """
    Escape a value for use inside a Graphviz HTML-like label.

    Args:
      text: Any object; converted with str() before escaping.

    Returns:
      The string with the HTML special characters replaced by entities.
    """
    return html.escape(str(text))


def html_label(lines: list[str]) -> str:
    """
    Join several lines into a single Graphviz HTML-like label.

    Args:
      lines: Sequence of strings to stack, each escaped and separated by an HTML line break.

    Returns:
      The label wrapped in angle brackets, which is how DOT distinguishes an HTML-like label
      from a plain quoted string.
    """
    return "<" + "<BR/>".join(html_escape(line) for line in lines) + ">"


def uniprot_to_gene_map(metadata_path: Path) -> dict[str, str]:
    """
    Build the UniProt accession to gene-name lookup used to label kinase nodes.

    Args:
      metadata_path: Path to the parquet file holding the protein_Id and protein_name columns.
        Rows missing either value are dropped and the first row per accession is kept.

    Returns:
      Dict mapping UniProt accession to gene name. Kinases absent from the measured dataset will
      not appear, and are then drawn with their accession only.
    """
    metadata = pd.read_parquet(metadata_path, columns=["protein_Id", "protein_name"])
    metadata = metadata.dropna(subset=["protein_Id", "protein_name"]).drop_duplicates("protein_Id")
    return dict(zip(metadata["protein_Id"].astype(str), metadata["protein_name"].astype(str)))


def dot_node(node: str,
             data: dict,
             uniprot_to_gene: dict[str, str],
             time_colors: dict | None = None,) -> str:
    """
    Render one node as a DOT statement, styled by whether it is a kinase or a phosphosite.

    Kinases are drawn as rounded blue boxes labelled with gene name, accession and the
    activation time the solver assigned. Phosphosites are drawn as filled ellipses labelled with
    the site identifier, its measured peak time and its absolute log2 fold change, coloured by
    peak time through TIME_COLORS.

    Args:
      node: Node key, a UniProt accession for kinases and a UniProt_site string for phosphosites.
      data: Node attribute dict, read for node_type, assigned_activation_time, protein_site_id,
        activation_time and peak_abs_log2_fc_vs_starve. Optional overrides (set by
        write_union_graphviz_dot): draw_label (list of label lines), draw_fillcolor,
        draw_border and draw_node_penwidth.
      uniprot_to_gene: Accession to gene-name lookup as returned by uniprot_to_gene_map.
      time_colors: Peak-time to fill-colour map. None uses the module default TIME_COLORS.

    Returns:
      A single indented DOT node statement, terminated by a semicolon.
    """
    time_colors = TIME_COLORS if time_colors is None else time_colors
    if data.get("node_type") == "feedback_state":
        # Feedback-state node P* added by add_feedback_state_nodes (section 13).
        protein = data.get("feedback_of", node)
        gene = uniprot_to_gene.get(protein) or data.get("gene") or protein
        assigned_time = data.get("assigned_activation_time")
        label = [f"{gene}*", "feedback state", f"t={assigned_time:g}" if assigned_time is not None else "latent time"]
        attrs = {
            "label": html_label(label),
            "shape": "box",
            "style": "rounded,dashed,filled",
            "fillcolor": "#fce7f3",
            "color": "#be185d",
            "penwidth": "1.6",
        }
    elif data.get("node_type") == "adaptor":
        # Non-kinase protein node added by add_core_pathway_nodes (section 12).
        assigned_time = data.get("assigned_activation_time")
        label = [data.get("gene", node), node, f"assigned t={assigned_time:g}" if assigned_time is not None else "latent time"]
        attrs = {
            "label": html_label(label),
            "shape": "box",
            "style": "rounded,filled",
            "fillcolor": "#dcfce7",
            "color": "#166534",
            "penwidth": "1.6",
        }
    elif data.get("node_type") == "kinase":
        gene = uniprot_to_gene.get(node) or data.get("gene")
        assigned_time = data.get("assigned_activation_time")
        label = [gene, node, f"assigned t={assigned_time:g}" if assigned_time is not None else "latent time"] if gene else [node, "latent time"]
        attrs = {
            "label": html_label(label),
            "shape": "box",
            "style": "rounded,filled",
            "fillcolor": "#dbeafe",
            "color": "#1e3a8a",
            "penwidth": "1.6",
        }
    else:
        time = data.get("activation_time")
        label = [
            data.get("protein_site_id", node),
            f"t={time} min",
            f"|log2FC|={data.get('peak_abs_log2_fc_vs_starve', float('nan')):.2f}",
        ]
        attrs = {
            "label": html_label(label),
            "shape": "ellipse",
            "style": "filled",
            "fillcolor": time_colors.get(time, "#6b7280"),
            "fontcolor": "white",
            "color": "white",
        }
    # [union] overrides set by write_union_graphviz_dot (label lines, fill, border); absent on a
    # single selected network, so its drawing is unchanged.
    if data.get("draw_label"):
        attrs["label"] = html_label(data["draw_label"])
    if data.get("draw_fillcolor"):
        attrs["fillcolor"] = data["draw_fillcolor"]
    if data.get("draw_border"):
        attrs["color"] = data["draw_border"]
    if data.get("draw_node_penwidth"):
        attrs["penwidth"] = str(data["draw_node_penwidth"])
    attr_text = ", ".join(f"{k}={v}" if k == "label" else f"{k}={quote_dot(v)}" for k, v in attrs.items())
    return f"  {quote_dot(node)} [{attr_text}];"


def dot_edge(source: str, target: str, data: dict) -> str:
    """
    Render one edge as a DOT statement, styled by edge type.

    Phosphosite to kinase (and phosphosite to adaptor-protein) edges are drawn as orange dashed
    arrows, curated prior_knowledge edges as bold green arrows; all others are grey solid arrows, and kinase to phosphosite edges additionally carry their interaction score as a
    label.

    Args:
      source: Key of the edge's source node.
      target: Key of the edge's target node.
      data: Edge attribute dict, read for edge_type and weight. draw_constraint=False (set by
        write_graphviz_dot for edges that run against the top-down order) adds constraint=false.
        Optional overrides (set by write_union_graphviz_dot): draw_label replaces the label,
        draw_alpha (0-1) makes the colour transparent.

    Returns:
      A single indented DOT edge statement, terminated by a semicolon.
    """
    if data.get("edge_type") in {"phosphosite_to_kinase", "phosphosite_to_protein"}:
        attrs = {"color": "#f59e0b", "style": "dashed", "penwidth": "1.5"}
    elif data.get("edge_type") == "prior_knowledge":
        # Curated pathway edge added by add_core_pathway_nodes (section 12), not a data edge.
        attrs = {"color": "#16a34a", "style": "bold", "penwidth": "2.2"}
    elif data.get("edge_type") == "feedback":
        # Site -> P* edge closing a feedback loop (section 13). constraint=false keeps the
        # top-down layout when the loop is drawn back onto P itself. Labelled with its loop_type
        # (set by write_graphviz_dot); autophosphorylation is drawn in purple.
        loop_type = data.get("loop_type", "feedback")
        color, fontcolor = ("#7c3aed", "#6d28d9") if loop_type == "autophosphorylation" else ("#db2777", "#be185d")
        attrs = {"color": color, "style": "dashed", "penwidth": "1.8", "constraint": "false",
                 "label": loop_type, "fontsize": "8", "fontcolor": fontcolor}
    else:
        attrs = {"color": "#64748b", "style": "solid", "penwidth": "1.5"}
        if data.get("edge_type") == "kinase_to_phosphosite" and "weight" in data:
            attrs["label"] = f"{float(data['weight']):.2f}"
            attrs["fontsize"] = "8"
            attrs["fontcolor"] = "#475569"
    # [section 17] colour / width set by annotate_edge_effects (SIGNOR sign: green up, red down).
    # Absent on graphs that were not annotated, so the default styling is unchanged.
    if data.get("draw_color"):
        attrs["color"] = data["draw_color"]
        if "fontcolor" in attrs:
            attrs["fontcolor"] = data["draw_color"]
    if data.get("draw_penwidth"):
        attrs["penwidth"] = str(data["draw_penwidth"])
    if data.get("draw_constraint") is False:
        # [ordering] drawn, but ignored when Graphviz ranks the nodes (see vertical_order_edges).
        attrs["constraint"] = "false"
    # [union] label and transparency set by write_union_graphviz_dot (k/N networks).
    if data.get("draw_label") is not None:
        attrs["label"] = data["draw_label"]
        attrs.setdefault("fontsize", "8")
        attrs.setdefault("fontcolor", "#475569")
    if data.get("draw_alpha") is not None and attrs["color"].startswith("#") and len(attrs["color"]) == 7:
        attrs["color"] += f"{int(round(255 * float(data['draw_alpha']))):02x}"
    attr_text = ", ".join(f"{k}={quote_dot(v)}" for k, v in attrs.items())
    return f"  {quote_dot(source)} -> {quote_dot(target)} [{attr_text}];"


def write_graphviz_dot(graph: nx.DiGraph,
                       path: Path,
                       title: str,
                       metadata_path: Optional[Path] = None,
                       time_colors: dict | None = None,
                       merge_feedback_states: bool = False,
                       group_sites_by_protein: bool = True,
                       min_sites_without_protein_node: int = 2,
                       order_top_down: bool = True,
                       root_node: Optional[str] = EGFR_UNIPROT,
                       core_layers: Optional[Sequence[Sequence[str]]] = None,
                       gene_map: Optional[Dict[str, str]] = None,
                       legend_notes: Optional[Sequence[str]] = None,) -> list:
    """
    Write the selected network to a DOT file, including a legend subgraph.

    Emits the graph-level layout attributes, one statement per node and per edge, and a legend
    cluster showing the two node shapes, the two edge styles and the peak-time colour key. The
    file is written but not rendered; rendering to SVG or PNG is done separately by the Graphviz
    dot command.

    Args:
      graph: Selected network to draw.
      path: Destination path for the DOT file. An existing file is overwritten.
      title: Caption placed at the top of the figure.
      metadata_path: Parquet file holding protein_Id and protein_name, used to label kinase
        nodes with their gene name. In the notebook this is SOURCE_PARQUET. May be None when
        gene_map is given.
      time_colors: Peak-time to fill-colour map used for the phosphosite nodes and the legend.
        None uses the module default TIME_COLORS.
      merge_feedback_states: [feedback] When True, feedback-state nodes P* (section 13) are not
        drawn and each feedback edge is redrawn from its site back onto P itself, so the loop
        appears as a loop. When False (default) P* is drawn as its own dashed pink box.
      group_sites_by_protein: When True (default), every protein is drawn as a light grey box
        (a Graphviz cluster) holding its protein node, its P* (if drawn) and all of its selected
        phosphosites, labelled with the gene name. Sites are matched to their protein through
        the protein_id node attribute. False reproduces the ungrouped layout.
      min_sites_without_protein_node: A protein with no protein node in the network (e.g. a
        transcription factor) gets a box only when it has at least this many selected sites;
        a single orphan site is drawn on its own. Default 2.
      order_top_down: When True (default), the vertical order is decided explicitly instead of
        by Graphviz's own cycle breaking: the root protein on top, then the core layers in
        order, then everything else below its writer (see vertical_order_edges). Edges that
        would pull a protein above its place are still drawn, as upward arrows that do not
        affect the layout. False reproduces Graphviz's default ranking.
      root_node: Node drawn at the top (default EGFR). Ignored when absent from the graph.
      core_layers: Optional list of layers, each a list of protein node keys (UniProt), drawn in
        this top-to-bottom order where the selected edges allow it, e.g. from core_layer_order().
        None = only the root is pinned to the top.
      gene_map: Optional accession -> gene lookup used instead of metadata_path (e.g. from
        uniprot_gene_symbols); used by write_union_graphviz_dot.
      legend_notes: Optional extra lines shown as a text box in the legend.

    Returns:
      List of (source, target) edges drawn against the top-down order (empty when
      order_top_down is False). The DOT file is written as a side effect.
    """
    time_colors = TIME_COLORS if time_colors is None else time_colors
    if gene_map is None and metadata_path is None:
        raise ValueError("Pass metadata_path or gene_map.")
    uniprot_to_gene = dict(gene_map) if gene_map is not None else uniprot_to_gene_map(metadata_path)
    # [feedback] label each site -> P* edge with its loop type (autophosphorylation / feedback /
    # parallel) before any merging, while P* still tells which protein the loop closes onto.
    if any(d.get("edge_type") == "feedback" for _, _, d in graph.edges(data=True)):
        graph = graph.copy()
        for site, fb_node, data in graph.edges(data=True):
            if data.get("edge_type") == "feedback" and not data.get("loop_type"):
                # [union] a loop_type set beforehand (write_union_graphviz_dot) is kept.
                data["loop_type"] = feedback_loop_type(graph,
                                                       site,
                                                       fb_node,)
    original_graph = graph
    if merge_feedback_states:
        merged = nx.DiGraph()
        merged.add_nodes_from((n, d) for n, d in graph.nodes(data=True) if d.get("node_type") != "feedback_state")
        for source, target, data in graph.edges(data=True):
            target_data = graph.nodes[target]
            if target_data.get("node_type") == "feedback_state":
                target = target_data.get("feedback_of", target)
            if source in merged and target in merged:
                merged.add_edge(source, target, **data)
        graph = merged
    lines = [
        "digraph G {",
        "  graph [rankdir=TB, overlap=false, splines=true, nodesep=0.35, ranksep=0.60, bgcolor=\"white\"];",
        # [ordering] the default ranker places clusters as rigid units and then reverses edges
        # between them, undoing the explicit order; newrank ranks every node globally.
        "  newrank=true;" if order_top_down else "",
        "  node [fontname=\"Helvetica\", fontsize=10, margin=0.08];",
        "  edge [fontname=\"Helvetica\", arrowsize=0.7];",
        '  labelloc="t";',
        f"  label={quote_dot(title)};",
        "",
    ]
    # [grouping] protein accession -> the nodes drawn inside that protein's box.
    members: Dict[str, list] = {}
    if group_sites_by_protein:
        for node, data in graph.nodes(data=True):
            node_type = data.get("node_type")
            if node_type == "phosphosite":
                members.setdefault(str(data.get("protein_id")), []).append(node)
            elif node_type == "feedback_state":
                members.setdefault(str(data.get("feedback_of")), []).append(node)
        protein_nodes = {str(n) for n, d in graph.nodes(data=True) if d.get("node_type") in {"kinase", "adaptor"}}
        for protein in list(members):
            if protein in protein_nodes:
                members[protein].insert(0, protein)
            elif len(members[protein]) < min_sites_without_protein_node:
                del members[protein]
    grouped = {n for nodes in members.values() for n in nodes}
    for protein, nodes in members.items():
        first_site = next((graph.nodes[n] for n in nodes if graph.nodes[n].get("node_type") == "phosphosite"), {})
        gene = (uniprot_to_gene.get(protein)
                or (graph.nodes[protein].get("gene") if protein in graph else None)
                or first_site.get("protein_name")
                or protein)
        lines.extend([
            f"  subgraph {quote_dot('cluster_protein_' + protein)} {{",
            f"    label={quote_dot(gene)};",
            '    labeljust="l"; fontsize=11; fontcolor="#334155";',
            '    style="rounded,filled"; fillcolor="#f1f5f9"; color="#94a3b8"; penwidth="1.2";',
        ])
        for node in nodes:
            lines.append("  " + dot_node(node, graph.nodes[node], uniprot_to_gene, time_colors))
        lines.append("  }")
    for node, data in graph.nodes(data=True):
        if node not in grouped:
            lines.append(dot_node(node, data, uniprot_to_gene, time_colors))
    lines.append("")
    upward, invisible = set(), set()
    if order_top_down:
        upward, invisible = vertical_order_edges(graph,
                                                 members,
                                                 root_node=root_node,
                                                 core_layers=core_layers,
                                                 order_graph=original_graph,)
    for source, target, data in graph.edges(data=True):
        if (source, target) in upward:
            data = {**data, "draw_constraint": False}
        lines.append(dot_edge(source, target, data))
    if invisible:
        lines.append("  // [ordering] invisible edges: each box below the protein node of the box above it")
        for source, target in sorted(invisible):
            lines.append(f"  {quote_dot(source)} -> {quote_dot(target)} [style=\"invis\"];")

    lines.extend([
        "",
        "  subgraph cluster_legend {",
        '    label="Legend";',
        '    color="#cbd5e1";',
        '    style="rounded";',
        '    "legend_kinase" [label=<Kinase<BR/>gene / UniProt<BR/>assigned t>, shape="box", style="rounded,filled", fillcolor="#dbeafe", color="#1e3a8a"];',
        '    "legend_site" [label=<Phosphosite<BR/>peak time color>, shape="ellipse", style="filled", fillcolor="#6b7280", fontcolor="white", color="white"];',
        '    "legend_kinase" -> "legend_site" [label=" kinase -> site", color="#64748b", penwidth="1.5", fontsize="9"];',
        '    "legend_site" -> "legend_kinase" [label=" site -> kinase", color="#f59e0b", style="dashed", penwidth="1.5", fontsize="9"];',
    ])
    if any(d.get("node_type") == "adaptor" for _, d in graph.nodes(data=True)) or any(
            d.get("edge_type") == "prior_knowledge" for _, _, d in graph.edges(data=True)):
        # [section 17] prior edges may be recoloured by annotate_edge_effects.
        prior_color = next((d["draw_color"] for _, _, d in graph.edges(data=True)
                            if d.get("edge_type") == "prior_knowledge" and d.get("draw_color")), "#16a34a")
        lines.extend([
            '    "legend_adaptor" [label=<Non-kinase protein<BR/>gene / UniProt<BR/>assigned t>, shape="box", style="rounded,filled", fillcolor="#dcfce7", color="#166534"];',
            f'    "legend_kinase" -> "legend_adaptor" [label=" prior knowledge", color={quote_dot(prior_color)}, style="bold", penwidth="2.2", fontsize="9"];',
        ])
    signs = {d.get("effect_sign") for _, _, d in graph.edges(data=True)}
    if signs & {"positive", "negative"}:
        # [section 17] SIGNOR effect of the phosphorylation (annotate_edge_effects).
        lines.extend([
            '    "legend_effect_src" [label="SIGNOR effect", shape="plaintext"];',
            '    "legend_effect_up" [label="activating", shape="plaintext", fontcolor="#16a34a"];',
            '    "legend_effect_down" [label="inhibiting", shape="plaintext", fontcolor="#dc2626"];',
            f'    "legend_effect_src" -> "legend_effect_up" [label=" up-regulates", color={quote_dot(SIGNOR_POSITIVE_COLOR)}, penwidth="2.0", fontsize="9"];',
            f'    "legend_effect_src" -> "legend_effect_down" [label=" down-regulates", color={quote_dot(SIGNOR_NEGATIVE_COLOR)}, penwidth="2.0", fontsize="9"];',
        ])
    if any(d.get("draw_penwidth") for _, _, d in graph.edges(data=True)):
        lines.append('    "legend_kinase" -> "legend_site" [label=" thick: curated kinase (literature / SIGNOR)", color="#64748b", penwidth="2.6", fontsize="9"];')
    if members:
        lines.append('    "legend_protein_box" [label=<Grey box: one protein,<BR/>its node and its sites>, shape="box", style="rounded,filled", fillcolor="#f1f5f9", color="#94a3b8"];')
    if any(d.get("edge_type") == "feedback" and d.get("loop_type") != "autophosphorylation" for _, _, d in graph.edges(data=True)):
        lines.append('    "legend_site" -> "legend_kinase" [label=" feedback (site -> P*)", color="#db2777", style="dashed", penwidth="1.8", fontsize="9", constraint="false"];')
    if any(d.get("loop_type") == "autophosphorylation" for _, _, d in graph.edges(data=True)):
        lines.append('    "legend_site" -> "legend_kinase" [label=" autophosphorylation (P writes its own site)", color="#7c3aed", style="dashed", penwidth="1.8", fontsize="9", constraint="false"];')
    if legend_notes:
        lines.append(f'    "legend_notes" [label={html_label(list(legend_notes))}, shape="box", style="rounded", color="#cbd5e1", fontsize="9"];')
    previous = None
    for time, color in time_colors.items():
        node = f"legend_time_{time}"
        lines.append(f'    {quote_dot(node)} [label={quote_dot(str(time) + " min")}, shape="box", style="filled", fillcolor={quote_dot(color)}, fontcolor="white", color="white"];')
        if previous:
            lines.append(f"    {quote_dot(previous)} -> {quote_dot(node)} [style=\"invis\"];")
        previous = node
    lines.extend(["  }", "}"])
    path.write_text("\n".join(lines) + "\n")
    return sorted(upward)


def vertical_order_edges(graph: nx.DiGraph,
                         members: Dict[str, list],
                         root_node: Optional[str] = EGFR_UNIPROT,
                         core_layers: Optional[Sequence[Sequence[str]]] = None,
                         order_graph: Optional[nx.DiGraph] = None,) -> tuple[set, set]:
    """
    Decide the top-to-bottom order of the protein boxes for write_graphviz_dot.

    Graphviz ranks a node below everything that points at it and breaks cycles by itself. With
    sites grouped by protein, a site written by a downstream kinase (MAPK3 -> EGFR T693) sits in
    an upstream box, so Graphviz pulls that whole box down and the root can end up mid-figure.
    Here the order is built at the level of boxes (a protein box, or a lone node):
      1. the core layers, top to bottom, each layer below the previous one;
      2. the selected edges, in topological order of their source, each kept only if it does not
         point into the root box and does not contradict an order already accepted;
      3. every box left without an accepted parent is hung below the root.
    Rejected edges are drawn with constraint=false (upward arrows). Each accepted box edge
    (a, b) becomes invisible edges from a's protein node to every member of b, so the whole of
    box b sits below protein a. The accepted box graph is acyclic, so Graphviz never has to
    break a cycle.

    Args:
      graph: The graph being drawn (after any merging of feedback states).
      members: Protein accession -> nodes drawn inside its box, as built by
        write_graphviz_dot. Nodes outside every box are boxes of their own.
      root_node: Node whose box goes on top. Ignored when absent from graph.
      core_layers: Optional list of layers of protein node keys, top to bottom.
      order_graph: Acyclic graph used for the topological order of the edges (the selected
        network before merging feedback states). None uses graph when it is acyclic.

    Returns:
      Tuple (upward, invisible): the (source, target) edges of graph to draw with
      constraint=false, and the (source, target) invisible ordering edges to add.
    """
    box_of = {node: protein for protein, nodes in members.items() for node in nodes}

    def box(node: str) -> str:
        """
        Return the box a node is drawn in.

        Args:
          node: Node key.

        Returns:
          Protein accession of its box, or the node itself when it is not in a box.
        """
        return box_of.get(node, node)

    def box_members(b: str) -> list:
        """
        Return the nodes drawn in a box.

        Args:
          b: Box key.

        Returns:
          The box's member nodes, or [b] for a lone node.
        """
        return members.get(b, [b])

    def anchor(b: str) -> str:
        """
        Return the node the invisible ordering edges leave a box from.

        Args:
          b: Box key.

        Returns:
          The protein node when it is drawn, else the box's first member.
        """
        return b if b in graph else box_members(b)[0]

    boxes = {box(n) for n in graph}
    root_box = box(root_node) if root_node is not None and root_node in graph else None
    accepted = nx.DiGraph()
    accepted.add_nodes_from(boxes)

    # 1. core layers
    layers = [sorted({box(n) for n in layer if n in graph}) for layer in (core_layers or [])]
    layers = [layer for layer in layers if layer]
    for upper, lower in zip(layers, layers[1:]):
        for a in upper:
            for b in lower:
                if a != b and b != root_box and not nx.has_path(accepted, b, a):
                    accepted.add_edge(a, b)

    # 2. selected edges, upstream first
    order_graph = graph if order_graph is None else order_graph
    rank = ({n: i for i, n in enumerate(nx.topological_sort(order_graph))}
            if nx.is_directed_acyclic_graph(order_graph) else {})
    upward = set()
    for u, v, data in sorted(graph.edges(data=True), key=lambda e: rank.get(e[0], 0)):
        if data.get("edge_type") == "feedback":
            continue  # already constraint=false in dot_edge
        a, b = box(u), box(v)
        if a == b:
            continue
        if b == root_box or nx.has_path(accepted, b, a):
            upward.add((u, v))
            continue
        accepted.add_edge(a, b)

    # 3. orphans below the root
    if root_box is not None:
        for b in boxes:
            if b != root_box and accepted.in_degree(b) == 0:
                accepted.add_edge(root_box, b)

    invisible = {(anchor(a), m) for a, b in accepted.edges() for m in box_members(b) if anchor(a) != m}
    return upward, invisible


def core_layer_order(core_groups: Dict[str, Sequence[str]],
                     prior_edges: Sequence[tuple],
                     gene_to_uniprot: Dict[str, str],) -> list[list[str]]:
    """
    Order the core groups top to bottom along the curated cascade, for write_graphviz_dot.

    The order comes from the prior-knowledge edges (EGFR -> SHC -> GRB2 -> GAB2 -> RAS -> RAF ->
    MEK -> ERK), not from the order of core_groups: each group's layer is its longest-path depth
    in the group-level prior graph. Gene-level edges (BRAF -> MAP2K1) count for their groups;
    genes outside every group are ignored.

    Args:
      core_groups: Group name -> gene symbols.
      prior_edges: (source, target[, note]) tuples of group names or gene symbols.
      gene_to_uniprot: Gene symbol -> UniProt accession.

    Returns:
      List of layers, top first, each a list of UniProt accessions. Raises ValueError if the
      prior edges between groups form a cycle.
    """
    group_of = {gene: group for group, genes in core_groups.items() for gene in genes}
    group_graph = nx.DiGraph()
    group_graph.add_nodes_from(core_groups)
    for edge in prior_edges:
        a = edge[0] if edge[0] in core_groups else group_of.get(edge[0])
        b = edge[1] if edge[1] in core_groups else group_of.get(edge[1])
        if a and b and a != b:
            group_graph.add_edge(a, b)
    if not nx.is_directed_acyclic_graph(group_graph):
        raise ValueError("The prior edges between core groups form a cycle; no top-down order exists.")
    depth = {}
    for group in nx.topological_sort(group_graph):
        depth[group] = max((depth[p] + 1 for p in group_graph.predecessors(group)), default=0)
    layers: Dict[int, list] = {}
    for group, level in depth.items():
        layers.setdefault(level, []).extend(gene_to_uniprot[g] for g in core_groups[group] if g in gene_to_uniprot)
    return [layers[level] for level in sorted(layers)]


# ═════════════════════════════════════════════════════════════════════════════════════════
# 8. diaPASEF (hme1_lfq) adapter
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Everything above was written for the TMT hme1_2 table, where there is exactly one cell line
# ("WT"), the EGF grid is {2, 5, 10, 15, 90}, and FragPipe supplied `PhosSites`, `n:reps` and
# `ReferenceIntensity`. The hme1_diaPASEF table differs in three ways that make those functions
# unusable as they stand:
#
#   1. eight cell lines share one file, so the column prefix is a parameter, not "WT";
#   2. the EGF grid is {2, 5, 10, 15, 20, 30, 90};
#   3. the FragPipe DIA output has no `PhosSites` / `n:reps` / `ReferenceIntensity` column, and
#      `{cell_line}_peak:FC_EGF` is a float (90.0) rather than the TMT string ("90").
#
# The functions below are additive: nothing above is modified, and the TMT route still runs
# exactly as before. The intended use is
#
#   build_diapasef_source_parquet(...)   once, to cut the 0.9 GB TSV down to a small parquet
#   prepare_peak_fc_table_diapasef(...)  once per cell line, then straight into
#                                        build_candidate_graph() unchanged.

DIAPASEF_CELL_LINES = (
    "WT",
    "EGFRT693A",
    "BRAFS151A1",
    "SOS1S1178A",
    "SHOC2T71A",
    "BRAFS151A2",
    "GAB1Y259A",
    "RPS6KA3S375A",
)

# Post-stimulation timepoints of hme1_diaPASEF, in minutes. `full` and `starve` are controls and
# are never candidate peak times.
DIAPASEF_EGF_TIMES = ("2", "5", "10", "15", "20", "30", "90")

# Same idea as ALLOWED_ACTIVATION_TIMES, widened to the diaPASEF grid. 0 lets a kinase sit
# upstream of the earliest measured site.
DIAPASEF_ALLOWED_ACTIVATION_TIMES = (0, 2, 5, 10, 15, 20, 30, 90)

# Same idea as TIME_COLORS, with the two extra diaPASEF timepoints.
DIAPASEF_TIME_COLORS = {
    2: "#2563eb",
    5: "#16a34a",
    10: "#f59e0b",
    15: "#dc2626",
    20: "#db2777",
    30: "#0891b2",
    90: "#7c3aed",
}

# Metadata columns read out of the diaPASEF table. `Protein Description` is renamed to
# `description` so infer_tf_protein_ids() works unchanged.
_DIAPASEF_METADATA_COLUMNS = (
    "peptide_index",
    "protein_name",
    "protein_Id",
    "peptide_seq",
    "SequenceWindow",
    "Start",
    "End",
    "Protein Description",
    "Mapped Genes",
    "Multiplicity",
    "Precursor Count",
    "Best Localization",
    "Probability",
    "site",
)

_STY_POSITION_SUFFIX = re.compile(r"_((?:[STY]\d+)+)$")
_STY_POSITION = re.compile(r"[STY]\d+")


def phossites_from_peptide_index(peptide_index: object) -> Optional[str]:
    """
    Recover the TMT-style `PhosSites` string from a diaPASEF `peptide_index`.

    `peptide_index` is `{protein}_{start}_{end}_{n_mods}_{n_sty}[_{positions}]`, e.g.
    'Q9H2G2_565_571_2_2_S565T569'. The optional trailing field is the concatenated list of
    localized S/T/Y positions and is absent whenever `n_sty` is 0, i.e. whenever the peptide is
    phosphorylated but the position was not localized. This function returns that field split
    into individual sites and re-joined with ';', which is exactly the format the TMT pipeline
    stores in `PhosSites` ('S565;T569'), so `make_protein_site_id()` and the `kinsub_site_id`
    construction in `build_candidate_graph()` both work without change.

    Note that a multi-site peptide yields a multi-site key ('Q9H2G2_S565;T569') which cannot
    match the kinase-substrate table, whose targets are single sites ('Q9H2G2_S565'). That is
    the TMT behaviour too — 17% of localized TMT rows are multi-site and are silently lost at
    the join — and it is reproduced here deliberately rather than fixed.

    Args:
      peptide_index: One `peptide_index` value; anything that is not a string is treated as
        missing.

    Returns:
      The ';'-joined S/T/Y positions, e.g. 'S166' or 'S565;T569', or None when the peptide index
      carries no localized position field.
    """
    if not isinstance(peptide_index, str):
        return None
    match = _STY_POSITION_SUFFIX.search(peptide_index)
    if not match:
        return None
    positions = _STY_POSITION.findall(match.group(1))
    return ";".join(positions) if positions else None


def diapasef_source_columns(cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                            timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                            condition: str = "EGF",
                            include_ffdr: bool = True,) -> list[str]:
    """
    List the columns `build_diapasef_source_parquet` needs out of the full diaPASEF table.

    Args:
      cell_lines: Cell-line prefixes to keep.
      timepoints: Post-stimulation timepoint labels to keep, as strings.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      include_ffdr: Whether to also keep the per-cell-line limma omnibus FFDR column, which is
        not used by the optimisation but is useful for an optional responsiveness filter.

    Returns:
      List of column names: the shared metadata columns, then per cell line the peak-timepoint
      column, the log2 fold-change columns of every requested timepoint, and optionally the
      omnibus FFDR column.
    """
    columns = list(_DIAPASEF_METADATA_COLUMNS)
    for cell_line in cell_lines:
        columns.append(f"{cell_line}_peak:FC_{condition}")
        columns.extend(f"{cell_line}_log2:FC_{condition}_{timepoint}" for timepoint in timepoints)
        if include_ffdr:
            columns.append(f"{cell_line}_log2:FFDR_{condition}_omnibus")
    return columns


def build_diapasef_source_parquet(source_tsv: Path,
                                  out_parquet: Path,
                                  cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                                  timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                  condition: str = "EGF",
                                  include_ffdr: bool = True,
                                  overwrite: bool = False,) -> pd.DataFrame:
    """
    Cut the large diaPASEF TSV down to the small parquet the network notebook reads.

    Reads only the columns of `diapasef_source_columns()`, derives the two fields the FragPipe
    DIA output does not carry but the TMT pipeline does — `PhosSites` (from `peptide_index`) and
    `description` (renamed from `Protein Description`) — and writes the result to parquet. All
    eight cell lines stay in one file on purpose: `load_tf_protein_ids()` infers the
    transcription-factor terminals from the protein descriptions of whatever file it is given, so
    a shared file guarantees the eight runs are compared against an identical TF set.

    Args:
      source_tsv: Path to the processed diaPASEF table, e.g.
        `Experiment/hme1_diaPASEF/Data/Processed/20260824_peptide_MS2quant_None_batchCorrected_transformed_limma_phPlus.tsv`.
      out_parquet: Path the reduced table is written to. Never overwritten unless `overwrite`.
      cell_lines: Cell-line prefixes to keep.
      timepoints: Post-stimulation timepoint labels to keep, as strings.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      include_ffdr: Whether to carry the per-cell-line limma omnibus FFDR column through.
      overwrite: When False (the default) an existing `out_parquet` is loaded and returned
        untouched, so re-running the notebook cell is cheap.

    Returns:
      The reduced DataFrame, one row per peptide_index, carrying the metadata columns plus
      `PhosSites`, `description`, and the per-cell-line peak / log2:FC / FFDR columns.
    """
    out_parquet = Path(out_parquet)
    if out_parquet.exists() and not overwrite:
        return pd.read_parquet(out_parquet)

    columns = diapasef_source_columns(cell_lines=cell_lines,
                                      timepoints=timepoints,
                                      condition=condition,
                                      include_ffdr=include_ffdr,)
    header = pd.read_csv(source_tsv, sep="\t", nrows=0)
    missing = [column for column in columns if column not in header.columns]
    if missing:
        raise ValueError(f"{source_tsv} is missing expected columns: {missing}")

    table = pd.read_csv(source_tsv,
                        sep="\t",
                        usecols=columns,
                        low_memory=False,)
    table = table.rename(columns={"Protein Description": "description"})
    table["PhosSites"] = table["peptide_index"].map(phossites_from_peptide_index)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_parquet, index=False)
    return table


def prepare_peak_fc_table_diapasef(source_parquet: Path,
                                   cell_line: str,
                                   timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                   condition: str = "EGF",
                                   max_ffdr: Optional[float] = None,
                                   min_localization: Optional[float] = None,) -> pd.DataFrame:
    """
    Collapse the diaPASEF table into one row per phosphosite of ONE cell line, with its peak.

    The diaPASEF counterpart of `prepare_peak_fc_table()`, and the only function in this module
    that had to change rather than be parameterised. Three differences, all forced by the data:

      * the column prefix is `cell_line`, not the hard-coded 'WT';
      * `{cell_line}_peak:FC_{condition}` is a float, so it is formatted back to the integer
        label ('90', not '90.0') the fold-change columns are named after;
      * a site with no peak timepoint is **dropped instead of crashing**. In hme1_diaPASEF about
        31% of rows have no data at all for a given cell line, so this is the normal case, not an
        edge case. The TMT function raises on those rows (recorded in section 12.2 of the
        tutorial notebook).

    Where several peptide rows map to the same phosphosite, the row with the largest absolute
    peak fold change is kept, with the number of observed timepoints and then the localization
    probability as tie-breakers (the TMT version uses `n:reps` and `ReferenceIntensity`, neither
    of which exists in the DIA output).

    Args:
      source_parquet: Path to the reduced parquet written by `build_diapasef_source_parquet`.
      cell_line: Cell-line prefix, one of `DIAPASEF_CELL_LINES`.
      timepoints: Post-stimulation timepoint labels, as strings, in grid order.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      max_ffdr: Optional limma omnibus FFDR cutoff applied to this cell line before collapsing.
        None keeps every site, which is what the TMT tutorial does. Sites limma never tested
        carry NaN and are dropped when a cutoff is given.
      min_localization: Optional minimum `Best Localization` probability. None keeps every
        localized row.

    Returns:
      DataFrame with one row per protein_site_id, sorted by descending
      `peak_abs_log2_fc_vs_starve`, carrying exactly the columns `build_candidate_graph()` reads
      (protein_site_id, kinsub_site_id, protein_name, protein_Id, PhosSites, peak_fc_time_min,
      peak_log2_fc_vs_starve, peak_abs_log2_fc_vs_starve, peak_linear_fc_vs_starve) plus the
      provenance columns (n_source_rows, n_observed_timepoints, Best Localization, site,
      peptide_seq, SequenceWindow, cell_line).
    """
    peak_column = f"{cell_line}_peak:FC_{condition}"
    fc_columns = [f"{cell_line}_log2:FC_{condition}_{timepoint}" for timepoint in timepoints]

    table = pd.read_parquet(source_parquet)
    required = [peak_column, *fc_columns, "PhosSites", "protein_Id", "protein_name"]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"{source_parquet} is missing columns for cell line {cell_line!r}: {missing}")

    localized = table[table["PhosSites"].notna()].copy()
    if min_localization is not None:
        localized = localized[localized["Best Localization"] >= min_localization].copy()
    if max_ffdr is not None:
        ffdr_column = f"{cell_line}_log2:FFDR_{condition}_omnibus"
        if ffdr_column not in localized.columns:
            raise ValueError(f"{source_parquet} has no column {ffdr_column!r}; re-run "
                             "build_diapasef_source_parquet with include_ffdr=True")
        localized = localized[localized[ffdr_column].notna() & (localized[ffdr_column] <= max_ffdr)].copy()

    # A site with no measured profile in this cell line has no peak timepoint. Drop it: it
    # carries no prize and the fold-change lookup below has nothing to read.
    localized = localized[localized[peak_column].notna()].copy()

    localized["protein_site_id"] = make_protein_site_id(localized)
    localized["kinsub_site_id"] = localized["protein_Id"].astype(str) + "_" + localized["PhosSites"].astype(str)
    localized["peak_fc_time_min"] = localized[peak_column].astype(float).round().astype("Int64")
    localized["n_observed_timepoints"] = localized[fc_columns].notna().sum(axis=1)

    # Pick the fold change at each site's own peak timepoint, vectorised per timepoint rather
    # than row by row so the 71k-row table stays fast.
    peak_fc = pd.Series(np.nan, index=localized.index, dtype=float)
    for timepoint in timepoints:
        on_this_timepoint = localized["peak_fc_time_min"] == int(timepoint)
        peak_fc.loc[on_this_timepoint] = localized.loc[on_this_timepoint,
                                                       f"{cell_line}_log2:FC_{condition}_{timepoint}"]
    localized["peak_log2_fc_vs_starve"] = peak_fc
    localized = localized[localized["peak_log2_fc_vs_starve"].notna()].copy()
    localized["peak_abs_log2_fc_vs_starve"] = localized["peak_log2_fc_vs_starve"].abs()
    localized["peak_linear_fc_vs_starve"] = 2.0 ** localized["peak_log2_fc_vs_starve"]
    localized["cell_line"] = cell_line

    source_counts = localized.groupby("protein_site_id").size().rename("n_source_rows")
    localized = localized.join(source_counts, on="protein_site_id")
    localized = localized.sort_values(
        ["protein_site_id", "peak_abs_log2_fc_vs_starve", "n_observed_timepoints", "Best Localization"],
        ascending=[True, False, False, False],
        na_position="last",
    )
    site_level = localized.drop_duplicates("protein_site_id", keep="first")

    keep = [
        "protein_site_id", "kinsub_site_id", "protein_name", "protein_Id", "PhosSites",
        "peak_fc_time_min", "peak_log2_fc_vs_starve", "peak_abs_log2_fc_vs_starve",
        "peak_linear_fc_vs_starve", "n_source_rows", "n_observed_timepoints",
        "Best Localization", "site", "peptide_seq", "SequenceWindow", "cell_line",
    ]
    return site_level[keep].sort_values("peak_abs_log2_fc_vs_starve", ascending=False)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 9. diaPASEF: a site universe shared by every cell line
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Why this exists. `prepare_peak_fc_table_diapasef()` builds one table per cell line from
# whatever that cell line measured, and `build_candidate_graph()` then keeps the top fraction by
# |peak log2 FC| *within that table*. Both steps are per cell line, so the eight runs select from
# eight different candidate graphs. Measured on hme1_diaPASEF at TOP_FRACTION = 0.10: the eight
# top-10% sets hold ~3000-3450 sites each, their union is 14419 and their **intersection is 68**.
# Pairwise overlap with WT is 21-28%. A difference between two of those networks is therefore
# mostly a difference in which peptides were measured and which happened to rank high, and the
# BRAF-duplicate null of 77 differing sites is the direct consequence.
#
# The functions below build the other mode: one site set, fixed once, used by all eight runs.
# Because `build_candidate_graph()` is deterministic given its site table, and the kinase, TF and
# pruning steps depend only on the site identifiers, feeding it the same site set in every run
# produces a **byte-identical candidate graph**. The only things that then differ between runs
# are each site's prize (|peak log2 FC|) and its measured activation time — which is exactly the
# comparison "did this mutation change the dynamics of these sites?" calls for.
#
# Keep both modes. The shared universe answers "did the dynamics change on sites we measured
# everywhere"; the per-cell-line universe answers "what does each cell line's own data pick out",
# and its answer is confounded with coverage.


def diapasef_site_coverage(source_parquet: Path,
                           cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                           timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                           condition: str = "EGF",
                           min_localization: Optional[float] = None,) -> pd.DataFrame:
    """
    Report, for every localized phosphosite, how many timepoints each cell line measured.

    One row per phosphosite, collapsed from the peptide rows by a rule that does **not** depend
    on the cell line: the peptide row with the most observations summed over all cell lines wins,
    with `Best Localization` as the tie-breaker. This matters — `prepare_peak_fc_table_diapasef()`
    collapses by each cell line's own largest |peak FC|, so a site measured on two peptides can
    be represented by a different peptide in different cell lines, and the profiles then are not
    strictly comparable. Here every cell line is described by the same peptide.

    Coverage is counted on the `log2:FC` columns, not the raw intensities, so a site whose starve
    control is missing in a cell line counts as zero observed timepoints there. That is the right
    definition for this purpose: without a starve there is no fold change and no prize.

    Args:
      source_parquet: Path to the reduced parquet written by `build_diapasef_source_parquet`.
      cell_lines: Cell-line prefixes to report on.
      timepoints: Post-stimulation timepoint labels, as strings.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      min_localization: Optional minimum `Best Localization` probability applied before
        collapsing. None keeps every localized row.

    Returns:
      DataFrame indexed by kinsub_site_id, carrying the identifier columns (protein_site_id,
      protein_name, protein_Id, PhosSites, peptide_index, site, peptide_seq, SequenceWindow,
      Best Localization), one `n_obs_{cell_line}` column per cell line, one
      `peak_abs_{cell_line}` column per cell line, and `n_cell_lines_covered` counting the cell
      lines with at least one observed timepoint.
    """
    table = pd.read_parquet(source_parquet)
    localized = table[table["PhosSites"].notna()].copy()
    if min_localization is not None:
        localized = localized[localized["Best Localization"] >= min_localization].copy()

    localized["protein_site_id"] = make_protein_site_id(localized)
    localized["kinsub_site_id"] = localized["protein_Id"].astype(str) + "_" + localized["PhosSites"].astype(str)

    observed = {}
    peak_abs = {}
    for cell_line in cell_lines:
        fc_columns = [f"{cell_line}_log2:FC_{condition}_{timepoint}" for timepoint in timepoints]
        observed[cell_line] = localized[fc_columns].notna().sum(axis=1)
        peak_abs[cell_line] = localized[fc_columns].abs().max(axis=1)
    observed = pd.DataFrame(observed, index=localized.index)
    peak_abs = pd.DataFrame(peak_abs, index=localized.index)

    # Collapse to one peptide row per site with a rule shared by every cell line.
    localized["_total_observations"] = observed.sum(axis=1)
    ordered = localized.sort_values(["kinsub_site_id", "_total_observations", "Best Localization"],
                                    ascending=[True, False, False],
                                    na_position="last",)
    kept = ordered.drop_duplicates("kinsub_site_id", keep="first")

    coverage = kept[["kinsub_site_id", "protein_site_id", "protein_name", "protein_Id",
                     "PhosSites", "peptide_index", "site", "peptide_seq", "SequenceWindow",
                     "Best Localization"]].copy()
    for cell_line in cell_lines:
        coverage[f"n_obs_{cell_line}"] = observed.loc[kept.index, cell_line].values
        coverage[f"peak_abs_{cell_line}"] = peak_abs.loc[kept.index, cell_line].values
    observation_columns = [f"n_obs_{cell_line}" for cell_line in cell_lines]
    coverage["n_cell_lines_covered"] = (coverage[observation_columns] > 0).sum(axis=1)
    return coverage.set_index("kinsub_site_id")


def common_coverage_census(coverage: pd.DataFrame,
                           cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                           n_timepoints: int = len(DIAPASEF_EGF_TIMES),) -> pd.DataFrame:
    """
    Count how many sites survive each possible "covered in every cell line" threshold.

    Printed before choosing `min_observed_timepoints`, so the cost of the choice is visible
    rather than assumed.

    Args:
      coverage: Coverage table as returned by `diapasef_site_coverage`.
      cell_lines: Cell-line prefixes the requirement must hold for.
      n_timepoints: Number of post-stimulation timepoints, i.e. the strictest threshold.

    Returns:
      DataFrame indexed by `min_observed_timepoints` (1 to n_timepoints) with the number and
      fraction of sites meeting that threshold in every cell line.
    """
    observation_columns = [f"n_obs_{cell_line}" for cell_line in cell_lines]
    observations = coverage[observation_columns]
    rows = []
    for threshold in range(1, n_timepoints + 1):
        n_sites = int((observations >= threshold).all(axis=1).sum())
        rows.append({"min_observed_timepoints": threshold,
                     "n_sites_covered_in_every_cell_line": n_sites,
                     "fraction_of_localized_sites": round(n_sites / len(coverage), 4),})
    return pd.DataFrame(rows).set_index("min_observed_timepoints")


def prepare_common_peak_fc_tables(source_parquet: Path,
                                  cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                                  timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                  condition: str = "EGF",
                                  min_observed_timepoints: int = len(DIAPASEF_EGF_TIMES),
                                  top_fraction: float = DEFAULT_TOP_FRACTION,
                                  rank_by: str = "max",
                                  max_ffdr: Optional[float] = None,
                                  ffdr_combine: str = "any",
                                  min_localization: Optional[float] = None,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build one peak-response table per cell line over a single site set shared by all of them.

    The shared-universe counterpart of `prepare_peak_fc_table_diapasef()`. Four steps:

      1. collapse peptide rows to sites with the cell-line-independent rule of
         `diapasef_site_coverage`;
      2. keep the sites measured at `min_observed_timepoints` or more timepoints **in every**
         cell line, and optionally those limma calls responsive;
      3. rank that common set by one statistic computed **across** cell lines and keep
         `top_fraction` of it — one ranking, so the retained set is the same for every run;
      4. emit each cell line's own peak time and peak fold change on exactly those sites.

    Step 3 is the part that makes the runs comparable. Ranking within each cell line, as the
    per-cell-line mode does, reintroduces a different site set per run even on a common universe.
    Because the resulting site set is identical, `build_candidate_graph()` returns an identical
    candidate graph for every cell line, and only the prizes and activation times differ.

    Args:
      source_parquet: Path to the reduced parquet written by `build_diapasef_source_parquet`.
      cell_lines: Cell-line prefixes to build tables for.
      timepoints: Post-stimulation timepoint labels, as strings, in grid order.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      min_observed_timepoints: How many of the `timepoints` each cell line must have measured for
        a site to enter the common universe. The default requires the complete profile
        everywhere; `common_coverage_census` shows what looser thresholds cost.
      top_fraction: Fraction of the common universe retained by the cross-cell-line ranking.
      rank_by: The statistic ranked in step 3. 'max' takes each site's largest |peak log2 FC|
        over the cell lines (a site responding strongly anywhere is kept), 'mean' its average
        (favours sites responding consistently everywhere), and a cell-line name ranks by that
        one cell line, which makes it the reference and the others comparisons.
      max_ffdr: Optional limma omnibus FFDR cutoff. None applies no responsiveness filter.
      ffdr_combine: 'any' keeps a site responsive in at least one cell line, 'all' requires every
        cell line. Ignored when `max_ffdr` is None.
      min_localization: Optional minimum `Best Localization` probability. None keeps every
        localized site.

    Returns:
      Tuple of (tables, coverage). `tables` is the long-format concatenation of all cell lines'
      site tables, carrying a `cell_line` column and otherwise exactly the columns
      `build_candidate_graph()` reads, so `tables[tables.cell_line == x]` is a drop-in
      replacement for `prepare_peak_fc_table_diapasef(..., cell_line=x)`. `coverage` is the
      `diapasef_site_coverage` table for every localized site, with the extra boolean columns
      `in_common_universe` and `in_shared_top`, and the `rank_statistic` column, so the sites
      that were dropped can be inspected rather than silently disappearing.
    """
    coverage = diapasef_site_coverage(source_parquet,
                                      cell_lines=cell_lines,
                                      timepoints=timepoints,
                                      condition=condition,
                                      min_localization=min_localization,)

    observation_columns = [f"n_obs_{cell_line}" for cell_line in cell_lines]
    peak_columns = [f"peak_abs_{cell_line}" for cell_line in cell_lines]
    in_universe = (coverage[observation_columns] >= min_observed_timepoints).all(axis=1)
    in_universe &= coverage[peak_columns].notna().all(axis=1)

    if max_ffdr is not None:
        table = pd.read_parquet(source_parquet).set_index("peptide_index")
        ffdr = pd.DataFrame(
            {cell_line: coverage["peptide_index"].map(table[f"{cell_line}_log2:FFDR_{condition}_omnibus"])
             for cell_line in cell_lines},
            index=coverage.index,
        )
        responsive = (ffdr <= max_ffdr).fillna(False)
        in_universe &= responsive.any(axis=1) if ffdr_combine == "any" else responsive.all(axis=1)

    if rank_by == "max":
        rank_statistic = coverage[peak_columns].max(axis=1)
    elif rank_by == "mean":
        rank_statistic = coverage[peak_columns].mean(axis=1)
    elif rank_by in cell_lines:
        rank_statistic = coverage[f"peak_abs_{rank_by}"]
    else:
        raise ValueError(f"rank_by must be 'max', 'mean' or one of {list(cell_lines)}, got {rank_by!r}")
    coverage["rank_statistic"] = rank_statistic
    coverage["in_common_universe"] = in_universe

    universe = coverage.loc[in_universe]
    n_top = math.ceil(len(universe) * top_fraction)
    shared_sites = universe.nlargest(n_top, "rank_statistic").index
    coverage["in_shared_top"] = coverage.index.isin(shared_sites)

    # Each cell line's own peak time and peak fold change, on exactly the shared sites.
    source = pd.read_parquet(source_parquet).set_index("peptide_index")
    selected = coverage.loc[shared_sites]
    peptide_index = selected["peptide_index"]

    tables = []
    for cell_line in cell_lines:
        fc = pd.DataFrame(
            {timepoint: peptide_index.map(source[f"{cell_line}_log2:FC_{condition}_{timepoint}"])
             for timepoint in timepoints},
            index=selected.index,
        )
        peak_time = peptide_index.map(source[f"{cell_line}_peak:FC_{condition}"])
        peak_fc = pd.Series(np.nan, index=selected.index, dtype=float)
        for timepoint in timepoints:
            on_this_timepoint = peak_time == float(timepoint)
            peak_fc.loc[on_this_timepoint] = fc.loc[on_this_timepoint, timepoint]

        table = pd.DataFrame({
            "kinsub_site_id": selected.index,
            "protein_site_id": selected["protein_site_id"].values,
            "protein_name": selected["protein_name"].values,
            "protein_Id": selected["protein_Id"].values,
            "PhosSites": selected["PhosSites"].values,
            "peak_fc_time_min": peak_time.round().astype("Int64").values,
            "peak_log2_fc_vs_starve": peak_fc.values,
            "n_observed_timepoints": selected[f"n_obs_{cell_line}"].values,
            "Best Localization": selected["Best Localization"].values,
            "site": selected["site"].values,
            "peptide_seq": selected["peptide_seq"].values,
            "SequenceWindow": selected["SequenceWindow"].values,
            "cell_line": cell_line,
        })
        table["peak_abs_log2_fc_vs_starve"] = table["peak_log2_fc_vs_starve"].abs()
        table["peak_linear_fc_vs_starve"] = 2.0 ** table["peak_log2_fc_vs_starve"]
        table["n_source_rows"] = 1
        tables.append(table.sort_values("peak_abs_log2_fc_vs_starve", ascending=False))

    return pd.concat(tables, ignore_index=True), coverage.reset_index()


# ═════════════════════════════════════════════════════════════════════════════════════════
# 10. diaPASEF: replicate-coverage site universes and the a1 / a2 / b scenarios
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Section 9 defined coverage on the log2:FC columns: "this cell line produced a fold change at
# N of the 7 post-stimulation timepoints". That counts a timepoint as covered when a single
# replicate carried it, and it says nothing about `full` and `starve`.
#
# This section replaces it with a replicate-level rule. A site is **complete** in a cell line
# when every one of the NINE timepoints (`full`, `starve` and the seven post-stimulation points)
# was detected in at least `min_replicates` of the three replicates. That is a statement about
# the measurement, made before any fold change is computed.
#
# Two universes follow, and three scenarios are built on them:
#
#   universe A  complete in EVERY cell line          5383 sites at min_replicates = 2
#   universe B  complete in AT LEAST ONE cell line  14963 sites at min_replicates = 2
#
#   a1  universe A, ranked ONCE by the reference cell line (WT). All 8 runs get the same sites,
#       so any difference between the selected networks comes from the temporal dynamics alone.
#   a2  universe A, ranked by each cell line separately. Every site is measurable everywhere, so
#       a difference in which sites are picked is a difference in preference, not in coverage.
#   b   each cell line draws from the sites complete IN ITSELF, ranked by itself. Sites missing
#       from other cell lines are now allowed in, so coverage differences come back on purpose.
#
# a1 ⊆ a2's pool ⊆ b's pool, so the three are nested and directly comparable.

DIAPASEF_ALL_TIMEPOINTS = ("full", "starve", "2", "5", "10", "15", "20", "30", "90")
DIAPASEF_REPLICATES = ("r1", "r2", "r3")
DIAPASEF_SCENARIOS = ("a1", "a2", "b")


def build_diapasef_network_source(source_tsv: Path,
                                  out_parquet: Path,
                                  limma_tsv: Optional[Path] = None,
                                  cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                                  all_timepoints: Sequence[str] = DIAPASEF_ALL_TIMEPOINTS,
                                  response_timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                  replicates: Sequence[str] = DIAPASEF_REPLICATES,
                                  condition: str = "EGF",
                                  overwrite: bool = False,) -> pd.DataFrame:
    """
    Cut the large diaPASEF TSV to the parquet the scenario notebook reads, with replicate counts.

    Supersedes `build_diapasef_source_parquet` (kept, still valid for the section-9 route). Three
    things are added:

      * one `n_reps_{cell_line}_{timepoint}` column per cell line and per **nine** timepoints,
        counting replicates with a positive raw intensity. This is what the completeness rule of
        `diapasef_replicate_coverage` is evaluated on, and storing the counts rather than the 216
        raw columns keeps the parquet small;
      * `log2:FC` at `full` and `starve` as well as the response timepoints, for plotting;
      * the limma omnibus FFDR, merged from `limma_tsv` if given.

    **The FFDR merge is not cosmetic.** In
    `20260824_..._batchCorrected_transformed_limma_phPlus.tsv` every limma statistics column is
    NaN for every row: that table was merged on `site`, whose phosphopeptide sequence is
    uppercased there, so the key never matched. The statistics are intact in the limma output
    itself, which carries only a `site` column — its `peptide_index` prefix (the part before
    '~') joins cleanly, and reproduces the 29% non-NaN / 125-significant WT figures of the
    uncorrected merged table exactly. Default to the limma fitted on **uncorrected** values, per
    the project's two-track rule: the corrected matrix is for clustering, PCA and plots, never
    for inference.

    Args:
      source_tsv: Path to the processed diaPASEF table carrying the raw:abs, log2:FC and peak
        columns.
      out_parquet: Path the reduced table is written to. Never overwritten unless `overwrite`.
      limma_tsv: Optional path to the limma p-value output to merge the omnibus FFDR from. None
        leaves the FFDR columns out, and FFDR-based ranking then raises.
      cell_lines: Cell-line prefixes to keep.
      all_timepoints: Every timepoint the completeness rule is evaluated on, controls included.
      response_timepoints: The post-stimulation timepoints a peak may fall on.
      replicates: Replicate suffixes of the raw:abs columns.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      overwrite: When False an existing `out_parquet` is loaded and returned untouched.

    Returns:
      DataFrame with one row per peptide_index, carrying the metadata columns plus `PhosSites`,
      `description`, per cell line the peak timepoint, the nine log2:FC columns, the omnibus
      FFDR, and the nine `n_reps_{cell_line}_{timepoint}` counts.
    """
    out_parquet = Path(out_parquet)
    if out_parquet.exists() and not overwrite:
        return pd.read_parquet(out_parquet)

    raw_columns = [f"{cell_line}_raw:abs_{condition}_{timepoint}_{replicate}"
                   for cell_line in cell_lines
                   for timepoint in all_timepoints
                   for replicate in replicates]
    value_columns = [f"{cell_line}_log2:FC_{condition}_{timepoint}"
                     for cell_line in cell_lines
                     for timepoint in all_timepoints]
    peak_columns = [f"{cell_line}_peak:FC_{condition}" for cell_line in cell_lines]
    wanted = list(_DIAPASEF_METADATA_COLUMNS) + peak_columns + value_columns + raw_columns

    header = pd.read_csv(source_tsv, sep="\t", nrows=0)
    missing = [column for column in wanted if column not in header.columns]
    if missing:
        raise ValueError(f"{source_tsv} is missing expected columns: {missing[:10]} "
                         f"({len(missing)} in total)")

    table = pd.read_csv(source_tsv, sep="\t", usecols=wanted, low_memory=False)
    table = table.rename(columns={"Protein Description": "description"})
    table["PhosSites"] = table["peptide_index"].map(phossites_from_peptide_index)

    # Replicate detection counts, then drop the 216 raw columns they summarise.
    counts = {}
    for cell_line in cell_lines:
        for timepoint in all_timepoints:
            columns = [f"{cell_line}_raw:abs_{condition}_{timepoint}_{replicate}"
                       for replicate in replicates]
            counts[f"n_reps_{cell_line}_{timepoint}"] = (
                table[columns].gt(0).sum(axis=1).astype("int8")
            )
    table = pd.concat([table.drop(columns=raw_columns), pd.DataFrame(counts, index=table.index)],
                      axis=1)

    if limma_tsv is not None:
        ffdr_columns = [f"{cell_line}_log2:FFDR_{condition}_omnibus" for cell_line in cell_lines]
        header = pd.read_csv(limma_tsv, sep="\t", nrow_s=0) if False else pd.read_csv(limma_tsv, sep="\t", nrows=0)
        available = [c for c in ffdr_columns if c in header.columns]
        # Newer limma outputs also carry the cross-cell-line omnibus families.
        available += [c for c in header.columns
                      if c.startswith(("ANYLINE_log2:FFDR", "ANYLINEC_log2:FFDR"))
                      and c not in available]
        if "peptide_index" in header.columns:
            limma = pd.read_csv(limma_tsv, sep="\t",
                                usecols=["peptide_index"] + available, low_memory=False)
        else:
            limma = pd.read_csv(limma_tsv, sep="\t", usecols=["site"] + available, low_memory=False)
            limma["peptide_index"] = limma["site"].astype(str).str.split("~").str[0]
            limma = limma.drop(columns="site")
        limma = limma.drop_duplicates("peptide_index")
        table = table.merge(limma, on="peptide_index", how="left")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_parquet, index=False)
    return table


def diapasef_replicate_coverage(source_parquet: Path,
                                cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                                all_timepoints: Sequence[str] = DIAPASEF_ALL_TIMEPOINTS,
                                response_timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                condition: str = "EGF",
                                min_replicates: int = 2,
                                min_localization: Optional[float] = None,) -> pd.DataFrame:
    """
    Mark, for every localized phosphosite, which cell lines measured it completely.

    A site is **complete** in a cell line when every timepoint in `all_timepoints` was detected
    in at least `min_replicates` replicates. `full` and `starve` are included: a site without a
    solid starve has no trustworthy fold change, and one without `full` cannot be compared to the
    unstimulated steady state.

    Peptide rows are collapsed to sites by a rule that does not depend on the cell line — the row
    complete in the most cell lines, then the most total replicate-observations, then the best
    localization — so every cell line is described by the same peptide and the profiles really
    are comparable.

    Args:
      source_parquet: Path to the parquet written by `build_diapasef_network_source`.
      cell_lines: Cell-line prefixes to evaluate.
      all_timepoints: Timepoints the completeness rule covers, controls included.
      response_timepoints: Post-stimulation timepoints the peak statistics are read from.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.
      min_replicates: Replicates required at every timepoint. 2 of 3 is the project default.
      min_localization: Optional minimum `Best Localization` probability applied before
        collapsing. None keeps every localized row.

    Returns:
      DataFrame indexed by kinsub_site_id with the identifier columns, and per cell line
      `min_reps_{cell_line}` (the worst timepoint's replicate count), `complete_{cell_line}`,
      `peak_abs_{cell_line}` and `ffdr_{cell_line}` when the FFDR columns are present. Plus
      `n_complete_cell_lines`, `in_universe_A` (complete everywhere) and `in_universe_B`
      (complete somewhere).
    """
    table = pd.read_parquet(source_parquet)
    localized = table[table["PhosSites"].notna()].copy()
    if min_localization is not None:
        localized = localized[localized["Best Localization"] >= min_localization].copy()

    localized["protein_site_id"] = make_protein_site_id(localized)
    localized["kinsub_site_id"] = localized["protein_Id"].astype(str) + "_" + localized["PhosSites"].astype(str)

    minimum_reps = {}
    total_reps = {}
    for cell_line in cell_lines:
        columns = [f"n_reps_{cell_line}_{timepoint}" for timepoint in all_timepoints]
        minimum_reps[cell_line] = localized[columns].min(axis=1)
        total_reps[cell_line] = localized[columns].sum(axis=1)
    minimum_reps = pd.DataFrame(minimum_reps, index=localized.index)
    complete = minimum_reps >= min_replicates

    # Cell-line-independent choice of the representative peptide row.
    localized["_n_complete"] = complete.sum(axis=1)
    localized["_total_reps"] = pd.DataFrame(total_reps, index=localized.index).sum(axis=1)
    ordered = localized.sort_values(["kinsub_site_id", "_n_complete", "_total_reps", "Best Localization"],
                                    ascending=[True, False, False, False],
                                    na_position="last",)
    kept = ordered.drop_duplicates("kinsub_site_id", keep="first")

    coverage = kept[["kinsub_site_id", "protein_site_id", "protein_name", "protein_Id",
                     "PhosSites", "peptide_index", "site", "peptide_seq", "SequenceWindow",
                     "Best Localization"]].copy()
    for cell_line in cell_lines:
        fc_columns = [f"{cell_line}_log2:FC_{condition}_{timepoint}" for timepoint in response_timepoints]
        coverage[f"min_reps_{cell_line}"] = minimum_reps.loc[kept.index, cell_line].values
        coverage[f"complete_{cell_line}"] = complete.loc[kept.index, cell_line].values
        coverage[f"peak_abs_{cell_line}"] = kept[fc_columns].abs().max(axis=1).values
        ffdr_column = f"{cell_line}_log2:FFDR_{condition}_omnibus"
        if ffdr_column in kept.columns:
            coverage[f"ffdr_{cell_line}"] = kept[ffdr_column].values

    complete_columns = [f"complete_{cell_line}" for cell_line in cell_lines]
    coverage["n_complete_cell_lines"] = coverage[complete_columns].sum(axis=1)
    coverage["in_universe_A"] = coverage[complete_columns].all(axis=1)
    coverage["in_universe_B"] = coverage[complete_columns].any(axis=1)
    return coverage.set_index("kinsub_site_id")


def replicate_coverage_census(coverage: pd.DataFrame,
                              cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,) -> pd.DataFrame:
    """
    Summarise a replicate-coverage table: pool size per cell line and per universe.

    Args:
      coverage: Table as returned by `diapasef_replicate_coverage`.
      cell_lines: Cell-line prefixes to report on.

    Returns:
      DataFrame indexed by cell line with `n_complete_sites`, plus two extra rows
      'UNIVERSE_A (all cell lines)' and 'UNIVERSE_B (>= 1 cell line)'.
    """
    rows = {cell_line: int(coverage[f"complete_{cell_line}"].sum()) for cell_line in cell_lines}
    rows["UNIVERSE_A (all cell lines)"] = int(coverage["in_universe_A"].sum())
    rows["UNIVERSE_B (>= 1 cell line)"] = int(coverage["in_universe_B"].sum())
    census = pd.DataFrame({"n_complete_sites": rows})
    census["fraction_of_localized_sites"] = (census["n_complete_sites"] / len(coverage)).round(4)
    return census


def _rank_series(coverage: pd.DataFrame,
                 cell_line: str,
                 rank_metric: str,) -> pd.DataFrame:
    """
    Build the sort keys that decide which sites are 'top' for one cell line.

    Args:
      coverage: Table as returned by `diapasef_replicate_coverage`.
      cell_line: Cell-line prefix to rank by.
      rank_metric: 'peak_fc' ranks by descending |peak log2 FC|. 'ffdr' ranks by ascending limma
        omnibus FFDR, with |peak log2 FC| as the tie-breaker — FFDR has heavy ties and is NaN for
        every site limma could not test, and those sites are dropped.

    Returns:
      DataFrame with a `_primary` column, a `_secondary` tie-breaker and a `_valid` mask, all
      aligned to the index of `coverage`.
    """
    peak = coverage[f"peak_abs_{cell_line}"]
    if rank_metric == "peak_fc":
        return pd.DataFrame({"_primary": -peak, "_secondary": -peak, "_valid": peak.notna()})
    if rank_metric == "ffdr":
        ffdr_column = f"ffdr_{cell_line}"
        if ffdr_column not in coverage.columns:
            raise ValueError("No FFDR columns in the coverage table. Rebuild the source parquet "
                             "with build_diapasef_network_source(limma_tsv=...).")
        ffdr = coverage[ffdr_column]
        return pd.DataFrame({"_primary": ffdr, "_secondary": -peak,
                             "_valid": ffdr.notna() & peak.notna()})
    raise ValueError(f"rank_metric must be 'peak_fc' or 'ffdr', got {rank_metric!r}")


def select_scenario_sites(coverage: pd.DataFrame,
                          scenario: str,
                          cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                          reference_cell_line: str = "WT",
                          n_top: Optional[int] = None,
                          top_fraction: Optional[float] = None,
                          rank_metric: str = "peak_fc",) -> dict:
    """
    Pick the top sites each cell line's network is built from, under one of the three scenarios.

    | scenario | pool | ranked by |
    |---|---|---|
    | 'a1' | universe A (complete in every cell line) | `reference_cell_line` only, once |
    | 'a2' | universe A | each cell line separately |
    | 'b'  | the sites complete in that cell line | each cell line separately |

    Exactly one of `n_top` and `top_fraction` is used. `n_top` gives every run the same number of
    candidate sites, which is what makes the three scenarios comparable — scenario b's pools are
    roughly 1.8x universe A, so a fraction would hand b larger networks for reasons that have
    nothing to do with biology. `top_fraction` is offered for future use and applies the fraction
    to whatever pool each cell line has.

    Args:
      coverage: Table as returned by `diapasef_replicate_coverage`.
      scenario: 'a1', 'a2' or 'b'.
      cell_lines: Cell-line prefixes to select for.
      reference_cell_line: The cell line whose ranking scenario a1 uses for all runs.
      n_top: Fixed number of sites per run. Mutually exclusive with `top_fraction`.
      top_fraction: Fraction of each pool per run. Mutually exclusive with `n_top`.
      rank_metric: 'peak_fc' or 'ffdr'; see `_rank_series`.

    Returns:
      Dict mapping cell line to a pandas Index of the selected kinsub_site_ids. Under 'a1' all
      eight values are the same Index object's contents.
    """
    if scenario not in DIAPASEF_SCENARIOS:
        raise ValueError(f"scenario must be one of {DIAPASEF_SCENARIOS}, got {scenario!r}")
    if (n_top is None) == (top_fraction is None):
        raise ValueError("Pass exactly one of n_top or top_fraction")

    def take_top(pool: pd.DataFrame, cell_line: str) -> pd.Index:
        keys = _rank_series(pool, cell_line, rank_metric)
        valid = pool.loc[keys["_valid"]]
        keys = keys.loc[valid.index]
        size = n_top if n_top is not None else math.ceil(len(valid) * top_fraction)
        ordered = keys.sort_values(["_primary", "_secondary"], kind="mergesort")
        return ordered.index[:min(size, len(ordered))]

    universe_a = coverage.loc[coverage["in_universe_A"]]
    if scenario == "a1":
        selected = take_top(universe_a, reference_cell_line)
        return {cell_line: selected for cell_line in cell_lines}
    if scenario == "a2":
        return {cell_line: take_top(universe_a, cell_line) for cell_line in cell_lines}
    return {cell_line: take_top(coverage.loc[coverage[f"complete_{cell_line}"]], cell_line)
            for cell_line in cell_lines}


def prepare_scenario_peak_fc_tables(source_parquet: Path,
                                    coverage: pd.DataFrame,
                                    selection: dict,
                                    cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                                    response_timepoints: Sequence[str] = DIAPASEF_EGF_TIMES,
                                    condition: str = "EGF",) -> pd.DataFrame:
    """
    Turn a scenario's per-cell-line site selection into the tables `build_candidate_graph` reads.

    Args:
      source_parquet: Path to the parquet written by `build_diapasef_network_source`.
      coverage: Table as returned by `diapasef_replicate_coverage`.
      selection: Dict of cell line to selected kinsub_site_ids, from `select_scenario_sites`.
      cell_lines: Cell-line prefixes to build tables for.
      response_timepoints: Post-stimulation timepoints, in grid order.
      condition: Treatment token in the column names; 'EGF' for every diaPASEF run.

    Returns:
      Long-format DataFrame carrying a `cell_line` column and otherwise exactly the columns
      `build_candidate_graph()` reads, so `tables[tables.cell_line == x]` is a drop-in site
      table. Sites whose peak timepoint or peak fold change is missing in their own cell line are
      dropped, which under the completeness rule is rare and is reported by the caller.
    """
    source = pd.read_parquet(source_parquet).set_index("peptide_index")

    tables = []
    for cell_line in cell_lines:
        chosen = coverage.loc[selection[cell_line]]
        peptide_index = chosen["peptide_index"]
        fc = pd.DataFrame(
            {timepoint: peptide_index.map(source[f"{cell_line}_log2:FC_{condition}_{timepoint}"])
             for timepoint in response_timepoints},
            index=chosen.index,
        )
        peak_time = peptide_index.map(source[f"{cell_line}_peak:FC_{condition}"])
        peak_fc = pd.Series(np.nan, index=chosen.index, dtype=float)
        for timepoint in response_timepoints:
            on_this_timepoint = peak_time == float(timepoint)
            peak_fc.loc[on_this_timepoint] = fc.loc[on_this_timepoint, timepoint]

        table = pd.DataFrame({
            "kinsub_site_id": chosen.index,
            "protein_site_id": chosen["protein_site_id"].values,
            "protein_name": chosen["protein_name"].values,
            "protein_Id": chosen["protein_Id"].values,
            "PhosSites": chosen["PhosSites"].values,
            "peak_fc_time_min": peak_time.round().astype("Int64").values,
            "peak_log2_fc_vs_starve": peak_fc.values,
            "min_reps": chosen[f"min_reps_{cell_line}"].values,
            "Best Localization": chosen["Best Localization"].values,
            "site": chosen["site"].values,
            "peptide_seq": chosen["peptide_seq"].values,
            "SequenceWindow": chosen["SequenceWindow"].values,
            "cell_line": cell_line,
        })
        if f"ffdr_{cell_line}" in chosen.columns:
            table["ffdr"] = chosen[f"ffdr_{cell_line}"].values
        table["peak_abs_log2_fc_vs_starve"] = table["peak_log2_fc_vs_starve"].abs()
        table["peak_linear_fc_vs_starve"] = 2.0 ** table["peak_log2_fc_vs_starve"]
        table["n_source_rows"] = 1
        table = table[table["peak_fc_time_min"].notna() & table["peak_log2_fc_vs_starve"].notna()]
        tables.append(table.sort_values("peak_abs_log2_fc_vs_starve", ascending=False))

    return pd.concat(tables, ignore_index=True)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 11. Comparing the selected networks across cell lines and scenarios
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Colours are the validated default data-viz palette. Categorical slots 1-3 (blue, orange,
# aqua) are the three that clear the all-pairs colour-vision gates, so no plot here uses more
# than three categorical hues; everything else is a one-hue sequential ramp or neutral ink.
# Every categorical mark also carries a printed value, so hue never carries meaning alone.

VIZ_SERIES = ("#2a78d6", "#eb6834", "#1baf7a")          # categorical slots 1-3
VIZ_SEQUENTIAL = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
VIZ_INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8880"}
VIZ_NEUTRAL = {"candidate": "#d8d7d2", "absent": "#f2f1ee", "grid": "#e4e3df"}


def load_scenario_runs(results_dir: Path,
                       scenario: str,
                       cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,) -> tuple[pd.DataFrame, dict]:
    """
    Load every saved run of one scenario from disk.

    Args:
      results_dir: Directory the runs were written to.
      scenario: Scenario tag, 'a1', 'a2' or 'b'.
      cell_lines: Cell-line prefixes, used only to order the output.

    Returns:
      Tuple of (summaries, node_tables). `summaries` is one row per run indexed by cell line;
      `node_tables` maps cell line to its selected-nodes DataFrame. Both are empty when the
      scenario has not been run yet.
    """
    summaries = []
    node_tables = {}
    for path in sorted(Path(results_dir).glob(f"diapasef_{scenario}_*_rpcst_cost_*.summary.json")):
        summary = json.loads(path.read_text())
        cell_line = summary.get("cell_line", path.stem)
        summaries.append(summary)
        nodes_path = path.with_name(path.name.replace(".summary.json", ".selected_nodes.csv"))
        if nodes_path.exists():
            node_tables[cell_line] = pd.read_csv(nodes_path)
    if not summaries:
        return pd.DataFrame(), {}
    table = pd.DataFrame(summaries).set_index("cell_line")
    order = [line for line in cell_lines if line in table.index]
    return table.loc[order], {line: node_tables[line] for line in order if line in node_tables}


def selected_node_sets(node_tables: dict,
                       node_type: str = "phosphosite",) -> dict:
    """
    Extract the set of selected node identifiers per cell line.

    Args:
      node_tables: Dict of cell line to selected-nodes DataFrame, from `load_scenario_runs`.
      node_type: 'phosphosite' or 'kinase'; which node class to collect.

    Returns:
      Dict mapping cell line to the set of that run's selected node keys.
    """
    return {line: set(table.loc[table["node_type"] == node_type, "node"])
            for line, table in node_tables.items()}


def jaccard_matrix(sets: dict) -> pd.DataFrame:
    """
    Pairwise Jaccard similarity between each cell line's selected node set.

    Jaccard = |intersection| / |union|: 1.0 means the two runs selected exactly the same nodes,
    0.0 means they share none. It is the right measure here because the sets can differ in size
    and a plain overlap count would reward the larger network.

    Args:
      sets: Dict of cell line to node set, from `selected_node_sets`.

    Returns:
      Square DataFrame of Jaccard similarities, indexed and columned by cell line.
    """
    lines = list(sets)
    matrix = pd.DataFrame(np.eye(len(lines)), index=lines, columns=lines)
    for i, first in enumerate(lines):
        for second in lines[i + 1:]:
            union = sets[first] | sets[second]
            value = len(sets[first] & sets[second]) / len(union) if union else np.nan
            matrix.loc[first, second] = matrix.loc[second, first] = value
    return matrix


def site_selection_matrix(node_tables: dict,
                          candidate_sites: dict,) -> pd.DataFrame:
    """
    Build the sites x cell lines state table underlying the presence plot.

    Three states, and the distinction matters: 'selected' means the optimiser chose the site;
    'candidate' means the site was offered to the optimiser and rejected, which is a real
    difference in dynamics; 'not complete' means the site never entered that cell line's pool,
    which is a coverage difference and not biology. In scenarios a1 and a2 no site can be
    'not complete', because the pool is universe A by construction.

    Args:
      node_tables: Dict of cell line to selected-nodes DataFrame, from `load_scenario_runs`.
      candidate_sites: Dict of cell line to the set of site ids that cell line could have
        selected from.

    Returns:
      DataFrame indexed by (protein_site_id, node) with one column per cell line holding
      'selected' / 'candidate' / 'not complete', plus an integer `n_runs_selected` column,
      sorted by that count descending.
    """
    rows = []
    for line, table in node_tables.items():
        sites = table[table["node_type"] == "phosphosite"]
        for row in sites.itertuples(index=False):
            rows.append({"cell_line": line,
                         "node": row.node,
                         "protein_site_id": getattr(row, "protein_site_id", row.node)})
    if not rows:
        return pd.DataFrame()
    long = pd.DataFrame(rows)
    selected = (long.assign(selected=1)
                    .pivot_table(index=["protein_site_id", "node"], columns="cell_line",
                                 values="selected", fill_value=0,))
    states = selected.astype(object)
    for line in selected.columns:
        pool = candidate_sites.get(line, set())
        for index, value in selected[line].items():
            if value == 1:
                states.loc[index, line] = "selected"
            elif index[1] in pool:
                states.loc[index, line] = "candidate"
            else:
                states.loc[index, line] = "not complete"
    states["n_runs_selected"] = selected.sum(axis=1)
    return states.sort_values("n_runs_selected", ascending=False)


def scenario_site_flow(scenario_sets: dict,
                       cell_lines: Sequence[str] = DIAPASEF_CELL_LINES,
                       reference_scenario: str = "a1",) -> pd.DataFrame:
    """
    Count, per cell line, how each scenario's selection relates to the reference scenario's.

    Args:
      scenario_sets: Dict of scenario tag to {cell line: selected node set}.
      cell_lines: Cell-line prefixes to report on.
      reference_scenario: The scenario the others are compared against, normally 'a1'.

    Returns:
      Long DataFrame with columns cell_line, scenario, kept (also selected in the reference),
      gained (selected here but not in the reference), lost (in the reference but not here) and
      n_selected.
    """
    reference = scenario_sets.get(reference_scenario, {})
    rows = []
    for scenario, sets in scenario_sets.items():
        for line in cell_lines:
            if line not in sets:
                continue
            here, there = sets[line], reference.get(line, set())
            rows.append({"cell_line": line,
                         "scenario": scenario,
                         "kept": len(here & there),
                         "gained": len(here - there),
                         "lost": len(there - here),
                         "n_selected": len(here),})
    return pd.DataFrame(rows)


def _style_axis(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """
    Apply the shared chart styling: recessive spines and grid, text in ink tokens.

    Args:
      ax: Matplotlib axes to style, modified in place.
      title: Axes title.
      xlabel: X axis label.
      ylabel: Y axis label.

    Returns:
      None.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(VIZ_NEUTRAL["grid"])
    ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    if title:
        ax.set_title(title, color=VIZ_INK["primary"], fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=VIZ_INK["secondary"], fontsize=9)
    ax.set_ylabel(ylabel, color=VIZ_INK["secondary"], fontsize=9)


def plot_jaccard_heatmap(matrix: pd.DataFrame,
                         title: str = "Selected-site overlap between cell lines",
                         highlight: tuple = ("BRAFS151A1", "BRAFS151A2"),
                         value_label: str = "Jaccard similarity",
                         ax=None,):
    """
    Draw the pairwise Jaccard similarity matrix, marking the biological-duplicate cell.

    The highlighted cell is the null: two cultures of the same mutant, so its similarity is what
    this pipeline produces when there is no biological difference. Any pair scoring at or above
    it is indistinguishable from no effect.

    Args:
      matrix: Jaccard or containment DataFrame from `jaccard_matrix` / `containment_matrix`.
        Need not be square — section 14 passes a scenario-pair by cell-line matrix.
      title: Axes title.
      highlight: The two cell lines forming the biological duplicate, outlined in the plot. Pass
        None to skip.
      value_label: Colourbar label. Change it when the matrix is not a Jaccard one, e.g. the
        containment matrix.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the heatmap was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    rows, columns = matrix.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(1.0 * columns + 2.5, 1.0 * rows + 1.5))
    cmap = LinearSegmentedColormap.from_list("seq_blue", VIZ_SEQUENTIAL)
    image = ax.imshow(matrix.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(columns), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(rows), matrix.index)

    for i in range(rows):
        for j in range(columns):
            value = matrix.values[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if value > 0.55 else VIZ_INK["primary"],)
    if highlight and all(line in matrix.index and line in matrix.columns for line in highlight):
        i, j = matrix.index.get_loc(highlight[0]), matrix.columns.get_loc(highlight[1])
        for corner in ((i, j), (j, i)):
            ax.add_patch(Rectangle((corner[1] - 0.5, corner[0] - 0.5), 1, 1,
                                   fill=False, edgecolor=VIZ_SERIES[1], linewidth=2.5,))
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label(value_label, color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_site_selection_matrix(states: pd.DataFrame,
                               title: str = "Which cell lines selected each site",
                               max_sites: int = 60,
                               ax=None,):
    """
    Draw the sites x cell lines state matrix as a categorical heatmap.

    Args:
      states: State table from `site_selection_matrix`.
      title: Axes title.
      max_sites: How many sites to draw, taken from the most frequently selected downwards.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the matrix was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    lines = [column for column in states.columns if column != "n_runs_selected"]
    shown = states.head(max_sites)
    codes = {"not complete": 0.0, "candidate": 1.0, "selected": 2.0}
    values = np.vstack([shown[line].map(codes).astype(float).values for line in lines]).T

    if ax is None:
        _, ax = plt.subplots(figsize=(0.75 * len(lines) + 4.5, 0.22 * len(shown) + 2.0))
    cmap = ListedColormap([VIZ_NEUTRAL["absent"], VIZ_NEUTRAL["candidate"], VIZ_SERIES[0]])
    ax.imshow(values, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(lines)), lines, rotation=45, ha="right")
    ax.set_yticks(range(len(shown)), [index[0] for index in shown.index], fontsize=6.5)
    ax.set_xticks(np.arange(-0.5, len(lines), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(shown), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(facecolor=VIZ_SERIES[0], label="selected"),
                       Patch(facecolor=VIZ_NEUTRAL["candidate"], label="candidate, not selected"),
                       Patch(facecolor=VIZ_NEUTRAL["absent"], label="not complete in this line"),],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8,
              labelcolor=VIZ_INK["secondary"],)
    return ax


def plot_selection_frequency(states: pd.DataFrame,
                             title: str = "How many cell lines selected each site",
                             ax=None,):
    """
    Bar chart of how many sites were selected in exactly k of the cell lines.

    A pipeline that selected on biology alone would put most mass at k = 8 (a shared core) and
    at k = 1 (line-specific responses). A flat spread in between means the selection is
    unstable.

    Args:
      states: State table from `site_selection_matrix`.
      title: Axes title.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the bars were drawn on.
    """
    import matplotlib.pyplot as plt

    counts = states["n_runs_selected"].astype(int).value_counts().sort_index()
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.bar(counts.index, counts.values, color=VIZ_SERIES[0], width=0.62)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value)}", ha="center",
                va="bottom", fontsize=8, color=VIZ_INK["secondary"],)
    ax.set_xticks(counts.index)
    ax.grid(axis="y", color=VIZ_NEUTRAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    _style_axis(ax, title, "number of cell lines that selected the site", "sites")
    return ax


def plot_scenario_flow(flow: pd.DataFrame,
                       reference_scenario: str = "a1",
                       title: str = "Selection change relative to scenario a1",
                       ax=None,):
    """
    Grouped bars of kept / gained / lost sites per cell line and scenario.

    Args:
      flow: Long table from `scenario_site_flow`.
      reference_scenario: The scenario used as the reference; its own bars are all 'kept' by
        definition and are omitted.
      title: Axes title.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the bars were drawn on.
    """
    import matplotlib.pyplot as plt

    shown = flow[flow["scenario"] != reference_scenario].copy()
    scenarios = sorted(shown["scenario"].unique())
    lines = list(dict.fromkeys(shown["cell_line"]))
    if ax is None:
        _, ax = plt.subplots(figsize=(1.35 * len(lines) + 3.0, 4.2))

    width = 0.8 / max(len(scenarios), 1)
    positions = np.arange(len(lines))
    for offset, scenario in enumerate(scenarios):
        subset = shown[shown["scenario"] == scenario].set_index("cell_line").reindex(lines)
        x = positions + (offset - (len(scenarios) - 1) / 2) * width
        ax.bar(x, subset["kept"], width * 0.92, color=VIZ_SERIES[0],
               label="kept from a1" if offset == 0 else None,)
        ax.bar(x, subset["gained"], width * 0.92, bottom=subset["kept"], color=VIZ_SERIES[1],
               label="gained" if offset == 0 else None,)
        ax.bar(x, -subset["lost"], width * 0.92, color=VIZ_SERIES[2],
               label="lost from a1" if offset == 0 else None,)
        for xi, row in zip(x, subset.itertuples()):
            ax.text(xi, row.kept + row.gained, f"{scenario}\n{row.n_selected}", ha="center",
                    va="bottom", fontsize=7, color=VIZ_INK["secondary"],)

    ax.axhline(0, color=VIZ_INK["muted"], linewidth=0.9)
    ax.set_xticks(positions, lines, rotation=45, ha="right")
    ax.grid(axis="y", color=VIZ_NEUTRAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    _style_axis(ax, title, "", "sites (below zero = lost)")
    ax.legend(frameon=False, fontsize=8, labelcolor=VIZ_INK["secondary"], ncol=3)
    return ax


def plot_activation_time_heatmap(node_tables: dict,
                                 uniprot_to_gene: Optional[dict] = None,
                                 title: str = "Assigned kinase activation time (minutes)",
                                 ax=None,):
    """
    Heatmap of the activation time the optimiser assigned each kinase, per cell line.

    Time is a magnitude, so it gets a single-hue sequential ramp rather than the categorical
    timepoint colours used in the Graphviz rendering. Blank cells are kinases that cell line's
    network did not select.

    Args:
      node_tables: Dict of cell line to selected-nodes DataFrame, from `load_scenario_runs`.
      uniprot_to_gene: Optional accession to gene-name lookup, from `uniprot_to_gene_map`, used
        to label the rows.
      title: Axes title.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the heatmap was drawn on.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    rows = []
    for line, table in node_tables.items():
        kinases = table[table["node_type"] == "kinase"]
        for row in kinases.itertuples(index=False):
            rows.append({"cell_line": line, "kinase": row.node,
                         "time": getattr(row, "assigned_activation_time", np.nan)})
    if not rows:
        return None
    matrix = (pd.DataFrame(rows)
                .pivot_table(index="kinase", columns="cell_line", values="time", aggfunc="first"))
    matrix = matrix.loc[matrix.notna().sum(axis=1).sort_values(ascending=False).index]
    labels = [f"{uniprot_to_gene.get(k, k)} ({k})" if uniprot_to_gene else k for k in matrix.index]

    if ax is None:
        _, ax = plt.subplots(figsize=(0.8 * matrix.shape[1] + 4.5, 0.26 * len(matrix) + 2.0))
    cmap = LinearSegmentedColormap.from_list("seq_blue", VIZ_SEQUENTIAL)
    cmap.set_bad(VIZ_NEUTRAL["absent"])
    image = ax.imshow(np.ma.masked_invalid(matrix.values), cmap=cmap, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix)), labels, fontsize=7)
    for i in range(len(matrix)):
        for j in range(matrix.shape[1]):
            value = matrix.values[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:g}", ha="center", va="center", fontsize=6.5,
                    color="white" if value > np.nanmedian(matrix.values) else VIZ_INK["primary"],)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    bar.set_label("minutes", color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def containment_matrix(sets: dict) -> pd.DataFrame:
    """
    Pairwise containment: how much of the SMALLER selection sits inside the larger one.

    Defined as |A ∩ B| / min(|A|, |B|). This exists because Jaccard is bounded by size
    asymmetry and will mislead whenever the networks differ in size — with |A| = 25 and |B| = 4
    the Jaccard cannot exceed 0.16 however perfectly B nests inside A, so a low value reads as
    "different networks" when the truth is "same network, smaller".

    Read the two together:

    | Jaccard | containment | reading |
    |---|---|---|
    | high | high | the two runs selected essentially the same network |
    | low | **high** | the smaller network is **nested** inside the larger — a difference of *size*, not of topology |
    | low | low | genuinely different nodes — rewiring |

    Args:
      sets: Dict of cell line to node set, from `selected_node_sets`.

    Returns:
      Square DataFrame of containment values, indexed and columned by cell line. The matrix is
      symmetric, and 1.0 on the diagonal.
    """
    lines = list(sets)
    matrix = pd.DataFrame(np.eye(len(lines)), index=lines, columns=lines)
    for i, first in enumerate(lines):
        for second in lines[i + 1:]:
            smaller = min(len(sets[first]), len(sets[second]))
            value = len(sets[first] & sets[second]) / smaller if smaller else np.nan
            matrix.loc[first, second] = matrix.loc[second, first] = value
    return matrix


def plot_network_sizes(sizes: pd.DataFrame,
                       title: str = "Selected phosphosites per cell line",
                       ax=None,):
    """
    Grouped bars of how many phosphosites each cell line's network selected, per scenario.

    The companion to the containment matrix: when mutant networks nest inside WT's, this is the
    plot that carries the actual result, because the difference between the runs is their size.

    Args:
      sizes: DataFrame indexed by cell line with one column per scenario, holding the number of
        selected phosphosites.
      title: Axes title.
      ax: Optional matplotlib axes; a new figure is created when omitted.

    Returns:
      The matplotlib axes the bars were drawn on.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(1.25 * len(sizes) + 3.0, 4.0))
    scenarios = list(sizes.columns)
    width = 0.8 / max(len(scenarios), 1)
    positions = np.arange(len(sizes))
    for offset, scenario in enumerate(scenarios):
        x = positions + (offset - (len(scenarios) - 1) / 2) * width
        bars = ax.bar(x, sizes[scenario].values, width * 0.92,
                      color=VIZ_SERIES[offset % len(VIZ_SERIES)], label=scenario,)
        for bar, value in zip(bars, sizes[scenario].values):
            if value == value:
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value)}", ha="center",
                        va="bottom", fontsize=7.5, color=VIZ_INK["secondary"],)
    ax.set_xticks(positions, sizes.index, rotation=45, ha="right")
    ax.grid(axis="y", color=VIZ_NEUTRAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    _style_axis(ax, title, "", "selected phosphosites")
    ax.legend(frameon=False, fontsize=8, labelcolor=VIZ_INK["secondary"], title="scenario",
              title_fontsize=8, ncol=len(scenarios),)
    return ax


# ═════════════════════════════════════════════════════════════════════════════════════════
# 12. Forced core-pathway proteins (EGFR -> SHC/GRB2/GAB -> RAS -> RAF -> MEK -> ERK)
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Used by `notebooks/07_dynamics_RPCST/dynamic_network_core_pathway.ipynb`. The tutorial lets the
# objective decide which proteins appear; here a user-editable list of core proteins is forced
# into the network. Two obstacles had to be removed first, both structural:
#
#   1. Only kinases and TFs have out-edges in the candidate graph (tutorial §12.1), so GRB2, SHC1,
#      GAB2 and RAS could never be selected, whatever their prize. add_core_pathway_nodes() gives
#      every non-kinase core protein a protein-level "adaptor" node (latent activation time, like
#      a kinase), routes its measured phosphosites into it, and connects the core proteins with
#      curated prior-knowledge edges (EGFR -> SHC1 -> GRB2 -> RAS -> RAF -> MEK -> ERK ...).
#   2. A core site outside the top fraction is not a candidate at all. build_candidate_graph()
#      now takes `extra_site_ids`, so the measured sites of core proteins can be added on top.
#
# The forcing itself is constraint C7 in dynamic_rpcst_selection (`required_node_groups`): at
# least one member of each group (e.g. RAF = ARAF | BRAF | RAF1) is selected. Everything here is
# additive; with no core proteins the tutorial runs unchanged.

# Gene symbol -> UniProt accession for the default core set and common additions.
EGFR_CORE_UNIPROT = {
    "EGFR": "P00533",
    "GRB2": "P62993",
    "SHC1": "P29353",
    "GAB1": "Q13480",
    "GAB2": "Q9UQC2",
    "SOS1": "Q07889",
    "PTPN11": "Q06124",
    "HRAS": "P01112",
    "KRAS": "P01116",
    "NRAS": "P01111",
    "ARAF": "P10398",
    "BRAF": "P15056",
    "RAF1": "P04049",
    "MAP2K1": "Q02750",
    "MAP2K2": "P36507",
    "MAPK3": "P27361",
    "MAPK1": "P28482",
    "RPS6KA1": "Q15418",
    "RPS6KA3": "P51812",
}

# Forced groups: at least one gene of every group must appear in the network.
EGFR_CORE_GROUPS = {
    "EGFR": ["EGFR"],
    "GRB2": ["GRB2"],
    "SHC": ["SHC1"],
    "GAB2": ["GAB2"],
    "RAS": ["HRAS", "KRAS", "NRAS"],
    "RAF": ["ARAF", "BRAF", "RAF1"],
    "MEK": ["MAP2K1", "MAP2K2"],
    "ERK": ["MAPK3", "MAPK1"],
}

# Curated edges, written with group names or gene symbols; a group expands to all its genes.
# SOS1 (GRB2 -> RAS) and SHP2/PTPN11 (GAB -> RAS) are collapsed unless added as proteins.
EGFR_CORE_PRIOR_EDGES = [
    ("EGFR", "SHC"),
    ("EGFR", "GRB2"),
    ("SHC", "GRB2"),
    ("GRB2", "GAB2"),
    ("GRB2", "RAS"),
    ("GAB2", "RAS"),
    ("RAS", "RAF"),
    ("RAF", "MEK"),
    ("MEK", "ERK"),
]


def expand_core_names(name: str,
                      core_groups: Dict[str, Sequence[str]],) -> list[str]:
    """
    Expand a group name to its gene symbols, or return a gene symbol as a one-element list.

    Args:
      name: A key of core_groups (e.g. 'RAF') or a plain gene symbol (e.g. 'SOS1').
      core_groups: Mapping of group name to gene symbols.

    Returns:
      List of gene symbols.
    """
    return list(core_groups[name]) if name in core_groups else [name]


def resolve_core_uniprot(genes: Sequence[str],
                         known: Optional[Dict[str, str]] = None,
                         uniprot_table_path: Optional[Path] = None,) -> Dict[str, str]:
    """
    Map gene symbols to UniProt accessions, so a protein can be added by gene name only.

    Genes in `known` are taken from it; the rest are looked up in the reviewed human UniProt
    table (first token of its 'Gene Names' column must equal the symbol exactly).

    Args:
      genes: Gene symbols to resolve.
      known: Explicit gene -> accession mapping that takes precedence. None uses
        EGFR_CORE_UNIPROT.
      uniprot_table_path: Path to External_Data/Metadata/uniprotkb_..._de_compressed.tsv.
        Needed only when a gene is missing from `known`.

    Returns:
      Dict gene symbol -> UniProt accession. Raises ValueError naming every gene that could
      not be resolved, or that resolves to more than one reviewed entry.
    """
    known = EGFR_CORE_UNIPROT if known is None else known
    resolved = {gene: known[gene] for gene in genes if gene in known}
    missing = [gene for gene in genes if gene not in resolved]
    if missing and uniprot_table_path is not None:
        table = pd.read_csv(uniprot_table_path,
                            sep="\t",
                            usecols=["Entry", "Gene Names"],)
        primary = table["Gene Names"].fillna("").astype(str).str.split().str[0]
        for gene in list(missing):
            hits = table.loc[primary == gene, "Entry"].astype(str).unique()
            if len(hits) == 1:
                resolved[gene] = hits[0]
                missing.remove(gene)
    if missing:
        raise ValueError(f"Could not resolve a unique UniProt accession for: {missing}. "
                         "Add them to the gene -> UniProt dictionary by hand.")
    return resolved


def add_core_pathway_nodes(candidate_graph: nx.DiGraph,
                           core_groups: Dict[str, Sequence[str]],
                           gene_to_uniprot: Dict[str, str],
                           kinase_ids: Set[str],
                           prior_edges: Sequence[tuple] = (),
                           prior_edge_weight: float = 1.0,
                           root_kinase: str = EGFR_UNIPROT,) -> tuple[nx.DiGraph, pd.DataFrame]:
    """
    Give every core protein a protein-level node and wire the core with prior-knowledge edges.

    Kinases get the usual kinase node (added if the top-fraction graph did not contain it).
    Non-kinases get an 'adaptor' node with a latent activation time, and each of their
    phosphosites already in the graph gets a phosphosite -> protein edge into it — the same
    construction the tutorial uses for kinases, so the protein is reached only through its own
    measured sites or through a prior-knowledge edge. Prior edges are added between protein
    nodes (never into the root kinase), with edge_type 'prior_knowledge'; a pair that already
    has an edge is left untouched.

    Args:
      candidate_graph: Graph from build_candidate_graph, with ROOT and SINK. Not modified.
      core_groups: Group name -> gene symbols of the core proteins.
      gene_to_uniprot: Gene symbol -> UniProt accession for every gene in core_groups and
        prior_edges.
      kinase_ids: Accessions that act as kinases (the `source` column of the kinase-substrate
        table); decides kinase node vs adaptor node.
      prior_edges: Sequence of (source, target) tuples, each a group name or gene symbol. A
        third element (a note) is allowed and ignored.
      prior_edge_weight: Weight of every prior edge. Edge cost is 1 - weight, so 1.0 makes the
        curated backbone free; lower it to make the solver prefer data-supported edges.
      root_kinase: Accession of the receptor at time 0; prior edges into it are skipped.

    Returns:
      Tuple of (new graph, DataFrame with one row per core gene: group, gene, uniprot,
      node_type, newly_added, n_sites_in_graph, n_prior_out, n_prior_in).
    """
    graph = candidate_graph.copy()
    rows = []
    for group, genes in core_groups.items():
        for gene in genes:
            accession = gene_to_uniprot[gene]
            newly_added = accession not in graph
            if newly_added:
                if accession in kinase_ids or accession == root_kinase:
                    add_kinase_node(graph, accession, root_kinase)
                else:
                    graph.add_node(accession,
                                   node_type="adaptor",
                                   latent_time=True,
                                   dynamic_exempt=False,)
            graph.nodes[accession]["gene"] = gene
            graph.nodes[accession]["core_group"] = group
            sites = [n for n, d in graph.nodes(data=True)
                     if d.get("node_type") == "phosphosite" and str(d.get("protein_id")) == accession]
            if graph.nodes[accession].get("node_type") == "adaptor":
                for site in sites:
                    if not graph.has_edge(site, accession):
                        graph.add_edge(site, accession, edge_type="phosphosite_to_protein", weight=1.0)
            rows.append({"group": group,
                         "gene": gene,
                         "uniprot": accession,
                         "node_type": graph.nodes[accession].get("node_type"),
                         "newly_added": newly_added,
                         "n_sites_in_graph": len(sites),})

    for edge in prior_edges:
        source_name, target_name = edge[0], edge[1]
        for source_gene in expand_core_names(source_name, core_groups):
            for target_gene in expand_core_names(target_name, core_groups):
                source, target = gene_to_uniprot.get(source_gene), gene_to_uniprot.get(target_gene)
                if source is None or target is None or source not in graph or target not in graph:
                    continue
                if target == root_kinase or source == target or graph.has_edge(source, target):
                    continue
                graph.add_edge(source, target,
                               edge_type="prior_knowledge",
                               weight=float(prior_edge_weight),
                               resources="prior_knowledge",)

    table = pd.DataFrame(rows)
    if len(table):
        table["n_prior_out"] = [sum(1 for _, _, d in graph.out_edges(a, data=True) if d.get("edge_type") == "prior_knowledge")
                                for a in table["uniprot"]]
        table["n_prior_in"] = [sum(1 for _, _, d in graph.in_edges(a, data=True) if d.get("edge_type") == "prior_knowledge")
                               for a in table["uniprot"]]
    return graph, table


def core_node_groups(graph: nx.DiGraph,
                     core_groups: Dict[str, Sequence[str]],
                     gene_to_uniprot: Dict[str, str],
                     members: str = "protein_node",) -> Dict[str, list[str]]:
    """
    Translate the core groups into the node keys that satisfy each group.

    Args:
      graph: Candidate graph after add_core_pathway_nodes.
      core_groups: Group name -> gene symbols.
      gene_to_uniprot: Gene symbol -> UniProt accession.
      members: 'protein_node' — a group is satisfied only by a protein-level (kinase or
        adaptor) node; 'any' — a selected phosphosite of the protein also counts.

    Returns:
      Dict group name -> list of node keys present in the graph.
    """
    if members not in {"protein_node", "any"}:
        raise ValueError("members must be 'protein_node' or 'any'")
    groups = {}
    for group, genes in core_groups.items():
        accessions = {gene_to_uniprot[g] for g in genes}
        nodes = [a for a in accessions if a in graph]
        if members == "any":
            nodes += [n for n, d in graph.nodes(data=True)
                      if d.get("node_type") == "phosphosite" and str(d.get("protein_id")) in accessions]
        groups[group] = sorted(nodes)
    return groups


def core_feasibility_report(graph: nx.DiGraph,
                            groups: Dict[str, Sequence[str]],
                            root_name: str = ROOT,
                            sink_name: str = SINK,
                            leaf_nodes: Optional[Sequence[str]] = None,) -> pd.DataFrame:
    """
    Check, before solving, whether every forced group can lie on a ROOT -> SINK path.

    A selected node needs an incoming path from ROOT and an outgoing path to SINK (constraints
    C2-C4). A group none of whose members has both is certainly infeasible under hard forcing.
    The check ignores the temporal constraint, so passing it is necessary, not sufficient.

    Args:
      graph: Candidate graph still carrying ROOT and SINK.
      groups: Group name -> node keys, as returned by core_node_groups.
      root_name: Key of the root node.
      sink_name: Key of the sink node.
      leaf_nodes: [leaf option] nodes allowed to end a path (see dynamic_rpcst_selection). A
        member then only needs a downstream path to SINK *or* to any leaf node. None = SINK only.

    Returns:
      DataFrame, one row per group: n_members, n_from_root, n_to_sink (can reach SINK or a
      leaf), n_on_path, feasible.
    """
    from_root = nx.descendants(graph, root_name) if root_name in graph else set()
    # Reverse breadth-first search from every allowed path end.
    ends = ({sink_name} if sink_name in graph else set()) | {n for n in (leaf_nodes or []) if n in graph}
    to_sink, frontier = set(ends), list(ends)
    while frontier:
        node = frontier.pop()
        for parent in graph.predecessors(node):
            if parent not in to_sink:
                to_sink.add(parent)
                frontier.append(parent)
    to_sink.discard(sink_name)
    rows = []
    for group, nodes in groups.items():
        nodes = [n for n in nodes if n in graph]
        on_path = [n for n in nodes if n in from_root and n in to_sink]
        rows.append({"group": group,
                     "n_members": len(nodes),
                     "n_from_root": sum(n in from_root for n in nodes),
                     "n_to_sink": sum(n in to_sink for n in nodes),
                     "n_on_path": len(on_path),
                     "feasible": len(on_path) > 0,})
    return pd.DataFrame(rows)


def core_selection_report(selected_graph: nx.DiGraph,
                          groups: Dict[str, Sequence[str]],) -> pd.DataFrame:
    """
    Report which members of every core group ended up in the selected network.

    Args:
      selected_graph: Subgraph returned by dynamic_rpcst_selection.
      groups: Group name -> node keys, as returned by core_node_groups.

    Returns:
      DataFrame, one row per group: selected (bool), selected_nodes (labels joined by ';',
      gene names for protein nodes, protein_site_id for sites) and assigned_times.
    """
    rows = []
    for group, nodes in groups.items():
        chosen = [n for n in nodes if n in selected_graph]
        labels = [selected_graph.nodes[n].get("gene") or selected_graph.nodes[n].get("protein_site_id", n) for n in chosen]
        times = [selected_graph.nodes[n].get("assigned_activation_time") for n in chosen]
        rows.append({"group": group,
                     "selected": bool(chosen),
                     "selected_nodes": ";".join(map(str, labels)),
                     "assigned_times": ";".join("NA" if t is None else f"{t:g}" for t in times),})
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 13. Feedback loops through feedback-state nodes P*
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# The ILP keeps one node per protein, acyclic (C4) and time-ordered (C5), so a site on an
# upstream protein (EGFR T693 written by ERK) could not close a loop: the edge T693 -> EGFR runs
# backwards in time and creates a cycle. Here every protein node P (kinase or adaptor) gets a
# twin P*, "P after a feedback modification", and each site on P an extra edge site -> P*:
#
#   ROOT -> EGFR(0) -> ... -> ERK(5) -> EGFR_T693(10) -> EGFR*(>=10)
#
# P* is a separate node, so C4 and C5 hold unchanged; the loop is P and P* read as one protein.
# In dynamic_rpcst_selection:
#   C3  P* is exempt (it ends the loop, it has no out-edges)
#   C8  x_P* <= x_P: a loop can only close onto a protein already in the network
#   C9  (strict_sink_reach=True) every other selected node lies on a selected path to SINK, so
#       the kinase writing a feedback site must be in the network for another reason as well
#   C10 (feedback_writer_rule="downstream", default) site -> P* only when the site's selected
#       writer is P itself (autophosphorylation) or a kinase deeper than P and not earlier.
#       Without it, P's activating sites (MEK -> ERK T185) could close onto P* instead of
#       feeding P, P lost its lower time bound and was pinned at t = 0 (added 2026-10-15)
# This replaces ALLOW_SITE_LEAVES' "any site may end a path": a site may end a path only by
# closing a loop onto its own protein. The sign of the feedback is not modelled yet.

FEEDBACK_SUFFIX = "*"


def feedback_loop_type(selected_graph: nx.DiGraph,
                       site: str,
                       fb_node: str,) -> str:
    """
    Classify one selected site -> P* edge by who writes the site.

    Args:
      selected_graph: Subgraph returned by dynamic_rpcst_selection.
      site: The phosphosite node closing the loop.
      fb_node: The feedback-state node P* it points to.

    Returns:
      'autophosphorylation' when P itself is among the site's selected writers (takes
      precedence, even if a downstream kinase writes it too); 'feedback' when some other writer
      lies downstream of P in the selected network; 'parallel' otherwise (written from another
      branch, or no selected writer).
    """
    protein = selected_graph.nodes[fb_node].get("feedback_of")
    writers = [u for u in selected_graph.predecessors(site)
               if selected_graph[u][site].get("edge_type") == "kinase_to_phosphosite"]
    if protein in writers:
        return "autophosphorylation"
    downstream = nx.descendants(selected_graph, protein) if protein in selected_graph else set()
    if any(w in downstream for w in writers):
        return "feedback"
    return "parallel"


def add_feedback_state_nodes(candidate_graph: nx.DiGraph,
                             protein_node_types: Sequence[str] = ("kinase", "adaptor"),
                             suffix: str = FEEDBACK_SUFFIX,
                             feedback_edge_weight: float = 1.0,) -> tuple[nx.DiGraph, pd.DataFrame]:
    """
    Give every protein node P a feedback-state twin P* and connect each site on P to it.

    P* carries node_type 'feedback_state', feedback_of = P and latent_time=True, so the solver
    assigns it a time no earlier than the site that reaches it (C5). Whether a P* can be used
    is decided in dynamic_rpcst_selection (C8: only when P itself is selected). Proteins with no
    phosphosite in the graph get no P*.

    Args:
      candidate_graph: Graph from build_candidate_graph (optionally after
        add_core_pathway_nodes, so adaptors get a twin too), still carrying ROOT and SINK. Not
        modified.
      protein_node_types: node_type values that count as a protein node.
      suffix: Appended to P's key to form P*'s key ('P00533' -> 'P00533*').
      feedback_edge_weight: Weight of every site -> P* edge. Edge cost is 1 - weight, so 1.0
        makes closing a loop free; the site still pays node_penalty and its kinase edge.

    Returns:
      Tuple of (new graph, DataFrame with one row per P* added: protein, feedback_node, gene,
      node_type of P, n_feedback_sites).
    """
    graph = candidate_graph.copy()
    sites_by_protein: Dict[str, list] = {}
    for node, data in graph.nodes(data=True):
        if data.get("node_type") == "phosphosite":
            sites_by_protein.setdefault(str(data.get("protein_id")), []).append(node)
    rows = []
    proteins = [(n, d) for n, d in graph.nodes(data=True) if d.get("node_type") in set(protein_node_types)]
    for protein, data in proteins:
        sites = sites_by_protein.get(str(protein), [])
        if not sites:
            continue
        fb_node = f"{protein}{suffix}"
        graph.add_node(fb_node,
                       node_type="feedback_state",
                       feedback_of=protein,
                       latent_time=True,
                       dynamic_exempt=False,
                       gene=f"{data['gene']}*" if data.get("gene") else None,)
        for site in sites:
            graph.add_edge(site, fb_node,
                           edge_type="feedback",
                           weight=float(feedback_edge_weight),
                           resources="feedback",)
        rows.append({"protein": protein,
                     "feedback_node": fb_node,
                     "gene": data.get("gene"),
                     "node_type": data.get("node_type"),
                     "n_feedback_sites": len(sites),})
    return graph, pd.DataFrame(rows)


def feedback_loop_report(selected_graph: nx.DiGraph,
                         uniprot_to_gene: Optional[Dict[str, str]] = None,) -> pd.DataFrame:
    """
    List the feedback loops in a selected network, one row per selected site -> P* edge.

    Args:
      selected_graph: Subgraph returned by dynamic_rpcst_selection.
      uniprot_to_gene: Optional accession -> gene lookup for the kinase and protein labels
        (e.g. uniprot_to_gene_map(SOURCE_PARQUET)); falls back to the node's 'gene' attribute,
        then to the accession.

    Returns:
      DataFrame with columns site, protein, protein_gene, writer_kinases (selected kinases with an
      edge into the site, ';'-joined), t_writers, t_site, t_protein, t_feedback_state,
      protein_selected (C8 check, must be True) and loop_type. Empty when there is no loop.
      loop_type (from feedback_loop_type) separates what the P* edge actually closes:
        'autophosphorylation' P itself writes the site (EGFR -> EGFR Y1172). Takes precedence
                            over 'feedback' when a downstream kinase writes it as well
        'feedback'          some other writer lies downstream of P in the selected network (a
                            real loop, e.g. EGFR -> ... -> MAPK3 -> EGFR T693)
        'parallel'          no writer is downstream of P: the site is written from another branch.
                            With feedback_writer_rule="any" this included MEK -> MAPK3 T202 with
                            MAPK3 earlier in the network; "downstream" (default) forbids that
    """
    uniprot_to_gene = uniprot_to_gene or {}

    def label(node: str) -> str:
        """
        Return a readable label for a protein node.

        Args:
          node: Node key.

        Returns:
          Gene name when known, else the node key.
        """
        return uniprot_to_gene.get(node) or selected_graph.nodes[node].get("gene") or node

    def fmt(value: object) -> str:
        """
        Format an assigned time for the report.

        Args:
          value: Time or None.

        Returns:
          'NA' for None, else the number without trailing zeros.
        """
        return "NA" if value is None else f"{float(value):g}"

    rows = []
    for site, fb_node, data in selected_graph.edges(data=True):
        if data.get("edge_type") != "feedback":
            continue
        protein = selected_graph.nodes[fb_node].get("feedback_of")
        writers = [u for u in selected_graph.predecessors(site)
                   if selected_graph[u][site].get("edge_type") == "kinase_to_phosphosite"]
        # Old rule (autophosphorylation only when P was the ONLY writer), kept for comparison:
        # downstream = nx.descendants(selected_graph, protein) if protein in selected_graph else set()
        # if any(w != protein and w in downstream for w in writers):
        #     loop_type = "feedback"
        # elif writers and all(w == protein for w in writers):
        #     loop_type = "autophosphorylation"
        # else:
        #     loop_type = "parallel"
        loop_type = feedback_loop_type(selected_graph,
                                       site,
                                       fb_node,)
        rows.append({"site": selected_graph.nodes[site].get("protein_site_id", site),
                     "protein": protein,
                     "protein_gene": label(protein) if protein in selected_graph else protein,
                     "writer_kinases": ";".join(label(w) for w in writers),
                     "t_writers": ";".join(fmt(selected_graph.nodes[w].get("assigned_activation_time")) for w in writers),
                     "t_site": selected_graph.nodes[site].get("assigned_activation_time"),
                     "t_protein": selected_graph.nodes[protein].get("assigned_activation_time") if protein in selected_graph else None,
                     "t_feedback_state": selected_graph.nodes[fb_node].get("assigned_activation_time"),
                     "protein_selected": protein in selected_graph,
                     "loop_type": loop_type,})
    return pd.DataFrame(rows)


def sink_reach_violations(result: dict,
                          sink_name: str = SINK,
                          leaf_nodes: Optional[Sequence[str]] = None,) -> list[str]:
    """
    Re-check C9 on a solved network: list selected nodes with no selected path to SINK.

    Exempt, as in the ILP: feedback-state nodes, nodes in leaf_nodes, and sites that close a
    selected feedback loop. An empty list means the strict reach-SINK rule holds.

    Args:
      result: Result dict from dynamic_rpcst_selection called with return_problem=True.
      sink_name: Key of the artificial sink node.
      leaf_nodes: The leaf_nodes passed to the solver, if any.

    Returns:
      Sorted list of offending node keys.
    """
    full = nx.DiGraph()
    full.add_edges_from(result["selected_edges"])
    if sink_name not in full:
        return sorted(full.nodes())
    reaches = nx.ancestors(full, sink_name)
    subgraph = result["subgraph"]
    leaf_set = set(leaf_nodes or [])
    offenders = []
    for node in full.nodes():
        if node == sink_name or node in reaches or node in leaf_set:
            continue
        if node in subgraph and subgraph.nodes[node].get("node_type") == "feedback_state":
            continue
        if node in subgraph and any(d.get("edge_type") == "feedback" for _, _, d in subgraph.out_edges(node, data=True)):
            continue
        offenders.append(node)
    return sorted(offenders)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 14. Any processed table (TMT or diaPASEF), any cell line, any condition
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Used by `dynamic_network_core_pathway.ipynb`. The tutorial reads a hme1_2-only parquet (WT,
# EGF, fixed grid) and the diaPASEF route has its own adapter (section 8). Here one route reads
# any processed table that follows the project naming scheme:
#
#   load_network_dataset()        metadata + one cell line x one condition, straight from the TSV
#   -> filtering in the notebook  with the existing functions of src/filters.py and src/QC.py
#   add_site_localization()       NumPhos / LocalizedNumPhos / PhosSites / fully_localized, read
#                                 from the `site` key (hme1_1 and diaPASEF lack those columns)
#   prepare_network_site_table()  one row per site: activation time and prize, from the stored
#                                 {cell_line}_peak:FC / peak:step columns (not recomputed)
#   network_protein_metadata()    protein names + descriptions for the TF terminals and labels
#
# Every table carries `site` = '{accession}_{start}_{end}_{nPhos}_{nLocalized}[_{positions}]~
# {peptide}', so site identity and localization are read from it in one way for every dataset.

_SITE_INDEX_PATTERN = re.compile(r"^(?P<acc>.+?)_(?P<start>\d+)_(?P<end>\d+)_(?P<n_phos>\d+)_(?P<n_loc>\d+)(?:_(?P<pos>(?:[STY]\d+)+))?$")

NETWORK_METADATA_COLUMNS = (
    "protein_Id", "protein_name", "site", "peptide_index", "peptide_seq", "SequenceWindow",
    "description", "Protein Description", "n:reps", "CON", "REV", "NumPhos", "LocalizedNumPhos",
    "PhosSites", "ReferenceIntensity", "Best Localization", "signor_kinase", "signor_effect",
    "signor_site",
)

NETWORK_DATA_TYPES = ("log2:FC", "log2:step", "raw:abs", "log2:FFDR")


def network_dataset_options(tsv_path: Path) -> dict:
    """
    List what a processed table offers, so the parameter cell can be checked before loading.

    Reads only the header.

    Args:
      tsv_path: Path to a processed .tsv following the {CellLine}_{DataType}_{Condition}_{t}
        naming scheme.

    Returns:
      Dict with 'cell_lines' (cell lines that have log2:FC columns; MIX is not one), 'conditions'
      ({cell line: conditions}) and 'timepoints' ({(cell line, condition): timepoint labels}).
    """
    columns = pd.read_csv(tsv_path, sep="\t", nrows=0).columns
    options = {"cell_lines": [], "conditions": {}, "timepoints": {}}
    for column in columns:
        parts = column.split("_")
        if len(parts) < 4 or parts[1] != "log2:FC":
            continue
        cell_line, condition, timepoint = parts[0], parts[2], parts[3]
        if cell_line not in options["cell_lines"]:
            options["cell_lines"].append(cell_line)
        options["conditions"].setdefault(cell_line, [])
        if condition not in options["conditions"][cell_line]:
            options["conditions"][cell_line].append(condition)
        options["timepoints"].setdefault((cell_line, condition), []).append(timepoint)
    return options


def load_network_dataset(tsv_path: Path,
                         cell_line: str,
                         condition: str,
                         ffdr_cell_line: Optional[str] = None,
                         cache_dir: Optional[Path] = None,) -> pd.DataFrame:
    """
    Read the columns one network run needs from a processed table: metadata + one cell line x
    one condition.

    Data columns are chosen with ColumnSpec.select (log2:FC, log2:step, raw:abs replicates and
    the limma omnibus FFDR), plus the stored peak columns {cell_line}_peak:FC_{condition} and
    {cell_line}_peak:step_{condition}, and {cell_line}_peak:rise_{condition} when the table has
    it (written by add_peak_rise). Only columns whose first field is exactly `cell_line`
    are kept, so BRAFS151A1 never pulls in BRAFS151A2. Nothing is filled: missing values stay
    NaN for the filters.

    Args:
      tsv_path: Processed .tsv (TMT or diaPASEF).
      cell_line: Cell line, exactly as in the column names (e.g. 'WT', 'EGFRT693A').
      condition: Condition without underscores ('EGF', 'INS', 'EGFnINS'); surrounding '_' are
        stripped if given.
      ffdr_cell_line: Cell line whose omnibus FFDR column is also loaded, e.g. 'ANYLINEC' on
        the corrected diaPASEF table. None loads only cell_line's.
      cache_dir: Optional folder for a parquet copy of the loaded columns, named after the
        source file, cell line and condition. Reused only while it is newer than the source
        TSV, so editing or replacing the TSV invalidates it. None = no cache.

    Returns:
      DataFrame with the metadata columns present in the file and the selected data columns.
      Raises ValueError naming the available choices when the cell line, the condition or the
      peak columns are absent.
    """
    tsv_path = Path(tsv_path)
    condition = str(condition).strip("_")
    options = network_dataset_options(tsv_path)
    if cell_line not in options["cell_lines"]:
        raise ValueError(f"Cell line {cell_line!r} not in {tsv_path.name}. Available: {options['cell_lines']}")
    if condition not in options["conditions"][cell_line]:
        raise ValueError(f"Condition {condition!r} not measured for {cell_line} in {tsv_path.name}. "
                         f"Available: {options['conditions'][cell_line]}")

    cache_path = None
    if cache_dir is not None:
        cache_path = Path(cache_dir) / f"{tsv_path.stem}__{cell_line}_{condition}.parquet"
        if cache_path.exists() and cache_path.stat().st_mtime > tsv_path.stat().st_mtime:
            return pd.read_parquet(cache_path)

    header = pd.DataFrame(columns=pd.read_csv(tsv_path, sep="\t", nrows=0).columns)
    selected = []
    for data_type in NETWORK_DATA_TYPES:
        for line in dict.fromkeys([cell_line, ffdr_cell_line or cell_line]):
            if data_type == "log2:FFDR" or line == cell_line:
                selected += [c for c in ColumnSpec.select(header,
                                                          cell_lines=[line],
                                                          data_type=data_type,
                                                          conditions=[f"_{condition}_"],)
                             if c.split("_")[0] == line]
    peak_columns = [f"{cell_line}_peak:FC_{condition}", f"{cell_line}_peak:step_{condition}"]
    missing_peaks = [c for c in peak_columns if c not in header.columns]
    if missing_peaks:
        raise ValueError(f"{tsv_path.name} has no {missing_peaks}. Add the peak columns with "
                         "add_peak_timepoints() in the preprocessing notebook.")
    # peak:rise (add_peak_rise, `*_peakrise.tsv` tables) is optional: loaded when present, needed
    # only for prepare_network_site_table(activation_metric="rise").
    rise_column = f"{cell_line}_peak:rise_{condition}"
    if rise_column in header.columns:
        peak_columns.append(rise_column)
    metadata = [c for c in NETWORK_METADATA_COLUMNS if c in header.columns]
    usecols = list(dict.fromkeys(metadata + selected + peak_columns))
    df = pd.read_csv(tsv_path, sep="\t", usecols=usecols, low_memory=False)[usecols]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


def add_site_localization(df: pd.DataFrame,
                          site_col: str = "site",) -> pd.DataFrame:
    """
    Read phosphorylation count, localized count and localized positions from the `site` key.

    `site` is '{accession}_{start}_{end}_{nPhos}_{nLocalized}[_{positions}]~{peptide}' in every
    processed table (TMT and diaPASEF), so this works where NumPhos / LocalizedNumPhos /
    PhosSites are absent (hme1_1, diaPASEF). Existing columns of those names are kept as they
    are; only missing ones are added.

    Args:
      df: DataFrame with the site key column.
      site_col: Name of the site key column.

    Returns:
      Copy of df with NumPhos, LocalizedNumPhos and PhosSites (localized positions joined by
      ';', e.g. 'S565;T569', NaN when none is localized) added when missing, plus
      fully_localized (1 when every phosphate is localized, else 0) — an integer column so
      filters.filter_by_localization(min_localized=1, loc_col='fully_localized') can use it.
    """
    out = df.copy()
    index = out[site_col].astype(str).str.split("~").str[0]
    parsed = index.str.extract(_SITE_INDEX_PATTERN)
    n_phos = pd.to_numeric(parsed["n_phos"], errors="coerce")
    n_loc = pd.to_numeric(parsed["n_loc"], errors="coerce")
    if "NumPhos" not in out.columns:
        out["NumPhos"] = n_phos
    if "LocalizedNumPhos" not in out.columns:
        out["LocalizedNumPhos"] = n_loc
    if "PhosSites" not in out.columns:
        out["PhosSites"] = parsed["pos"].map(lambda p: ";".join(_STY_POSITION.findall(p)) if isinstance(p, str) else np.nan)
    out["fully_localized"] = ((n_phos > 0) & (n_loc == n_phos)).astype(int)
    return out


def network_timepoint_grid(df: pd.DataFrame,
                           cell_line: str,
                           condition: str,) -> list[int]:
    """
    The stimulation timepoints (minutes) measured for one cell line and condition.

    Args:
      df: DataFrame carrying {cell_line}_log2:FC_{condition}_{t} columns.
      cell_line: Cell line.
      condition: Condition without underscores.

    Returns:
      Sorted list of integer minutes, 'full' and 'starve' excluded (e.g. [2, 5, 10, 15, 90]).
    """
    labels = ColumnSpec.timepoints_from(df,
                                        cell_line=cell_line,
                                        data_type="log2:FC",
                                        condition=f"_{str(condition).strip('_')}_",)
    return sorted(int(t) for t in labels if t.isdigit())


def prepare_network_site_table(df: pd.DataFrame,
                               cell_line: str,
                               condition: str,
                               activation_metric: str = "FC",
                               prize_metric: str = "FC",) -> pd.DataFrame:
    """
    One row per phosphosite with its activation time and prize, for build_candidate_graph.

    Both come from the dataset's stored peak columns, not recomputed here:
      activation time = {cell_line}_peak:{activation_metric}_{condition}
      prize           = |{cell_line}_log2:{prize_metric}_{condition}_{t}| at
                        t = {cell_line}_peak:{prize_metric}_{condition}
    so the prize is the largest |log2 FC| ('FC') or the largest |step| ('step') of the profile,
    whatever metric sets the time. activation_metric='rise' reads {cell_line}_peak:rise_{condition}
    (add_peak_rise): the largest step arriving at or before the peak:FC timepoint, in the peak's
    direction — the interval that builds the maximum, where 'step' can pick the fall after it.
    That column is NaN on sites with a gap in the time series (diaPASEF, nan_on_gap=True), and
    those sites are dropped here like any site without an activation time. Rows without a
    localized position, without an activation time or without a prize are dropped. Where several peptide forms give the same site
    (kinsub_site_id), the largest |prize| is kept, then the higher n:reps (TMT), then the more
    observed timepoints.

    The output keeps the column names the rest of the module reads — peak_fc_time_min is the
    activation time, peak_abs_log2_fc_vs_starve the prize (and the top-fraction ranking),
    peak_log2_fc_vs_starve its signed value — whatever the metrics; activation_metric and
    prize_metric record which ones were used.

    Args:
      df: Filtered DataFrame from load_network_dataset (after add_site_localization).
      cell_line: Cell line.
      condition: Condition without underscores.
      activation_metric: 'FC' (peak |log2 FC|), 'step' (largest |step|) or 'rise' (largest
        same-direction step up to the peak; needs the peak:rise column).
      prize_metric: 'FC' or 'step'.

    Returns:
      DataFrame sorted by descending prize with protein_site_id, kinsub_site_id, protein_name,
      protein_Id, PhosSites, peak_fc_time_min, peak_log2_fc_vs_starve,
      peak_abs_log2_fc_vs_starve, peak_linear_fc_vs_starve, activation_metric, prize_metric,
      prize_time_min, n_source_rows, n_observed_timepoints, n:reps (NaN when absent), site.
    """
    condition = str(condition).strip("_")
    if activation_metric not in {"FC", "step", "rise"}:
        raise ValueError(f"activation_metric must be 'FC', 'step' or 'rise', got {activation_metric!r}")
    if prize_metric not in {"FC", "step"}:
        raise ValueError(f"prize_metric must be 'FC' or 'step', got {prize_metric!r}")
    rise_column = f"{cell_line}_peak:rise_{condition}"
    if activation_metric == "rise" and rise_column not in df.columns:
        raise ValueError(f"activation_metric='rise' needs {rise_column!r}. Load a table written by "
                         "add_peak_rise() (the `*_peakrise.tsv` files from the preprocessing notebooks).")
    if "PhosSites" not in df.columns:
        df = add_site_localization(df)
    sites = df[df["PhosSites"].notna() & (df["PhosSites"].astype(str) != "")].copy()

    def peak_time(metric: str) -> pd.Series:
        """
        Read a stored peak column as integer minutes.

        Args:
          metric: 'FC', 'step' or 'rise'.

        Returns:
          Int64 Series ('90', 90 and 90.0 all read as 90; NaN stays missing).
        """
        return pd.to_numeric(sites[f"{cell_line}_peak:{metric}_{condition}"], errors="coerce").round().astype("Int64")

    sites["peak_fc_time_min"] = peak_time(activation_metric)
    sites["prize_time_min"] = peak_time(prize_metric)
    prize = pd.Series(np.nan, index=sites.index)
    for t in sites["prize_time_min"].dropna().unique():
        column = f"{cell_line}_log2:{prize_metric}_{condition}_{int(t)}"
        rows = sites["prize_time_min"] == t
        if column in sites.columns:
            prize[rows] = sites.loc[rows, column]
    sites["peak_log2_fc_vs_starve"] = prize
    sites = sites[sites["peak_fc_time_min"].notna() & sites["peak_log2_fc_vs_starve"].notna()].copy()
    sites["peak_abs_log2_fc_vs_starve"] = sites["peak_log2_fc_vs_starve"].abs()
    sites["peak_linear_fc_vs_starve"] = 2.0 ** sites["peak_log2_fc_vs_starve"]
    sites["activation_metric"] = activation_metric
    sites["prize_metric"] = prize_metric
    sites["protein_site_id"] = make_protein_site_id(sites)
    sites["kinsub_site_id"] = sites["protein_Id"].astype(str) + "_" + sites["PhosSites"].astype(str)
    fc_columns = [c for c in ColumnSpec.select(sites,
                                               cell_lines=[cell_line],
                                               data_type="log2:FC",
                                               conditions=[f"_{condition}_"],
                                               exclude_full=True,)
                  if c.split("_")[0] == cell_line and not c.endswith("_starve")]
    sites["n_observed_timepoints"] = sites[fc_columns].notna().sum(axis=1)
    if "n:reps" not in sites.columns:
        sites["n:reps"] = np.nan
    sites["n_source_rows"] = sites.groupby("kinsub_site_id")["kinsub_site_id"].transform("size")
    sites = sites.sort_values(["kinsub_site_id", "peak_abs_log2_fc_vs_starve", "n:reps", "n_observed_timepoints"],
                              ascending=[True, False, False, False],
                              na_position="last",)
    sites = sites.drop_duplicates("kinsub_site_id", keep="first")
    sites["peak_fc_time_min"] = sites["peak_fc_time_min"].astype(int)
    sites["prize_time_min"] = sites["prize_time_min"].astype(int)
    keep = ["protein_site_id", "kinsub_site_id", "protein_name", "protein_Id", "PhosSites",
            "peak_fc_time_min", "peak_log2_fc_vs_starve", "peak_abs_log2_fc_vs_starve",
            "peak_linear_fc_vs_starve", "activation_metric", "prize_metric", "prize_time_min",
            "n_source_rows", "n_observed_timepoints", "n:reps", "site"]
    return sites[keep].sort_values("peak_abs_log2_fc_vs_starve", ascending=False).reset_index(drop=True)


def network_protein_metadata(df: pd.DataFrame,
                             uniprot_table_path: Optional[Path] = None,) -> pd.DataFrame:
    """
    Protein names and descriptions for the TF terminals (infer_tf_protein_ids) and the figure
    labels (uniprot_to_gene_map), in the same way for every dataset.

    The description is UniProt's 'Protein names' when the accession is in the reviewed UniProt
    table, so the TF set does not depend on which table was loaded (hme1_1 has no description
    column, diaPASEF calls it 'Protein Description'). Accessions missing from UniProt (e.g.
    unreviewed A0A... entries) fall back to the dataset's own description.

    Args:
      df: Loaded DataFrame with protein_Id and protein_name.
      uniprot_table_path: Reviewed human UniProt .tsv (columns Entry, Protein names). None
        uses the dataset's description only.

    Returns:
      DataFrame with one row per protein_Id: protein_Id, protein_name, description,
      description_source ('uniprot', 'dataset' or 'none'). Write it to parquet and pass that
      path wherever the module asks for metadata_path.
    """
    proteins = df[["protein_Id", "protein_name"]].dropna(subset=["protein_Id"]).drop_duplicates("protein_Id").copy()
    proteins["protein_Id"] = proteins["protein_Id"].astype(str)
    own = next((c for c in ("description", "Protein Description") if c in df.columns), None)
    own_map = pd.Series(dtype=object)
    if own:
        first = df.dropna(subset=["protein_Id"]).drop_duplicates("protein_Id")
        own_map = pd.Series(first[own].to_numpy(), index=first["protein_Id"].astype(str))
    uniprot_map = pd.Series(dtype=object)
    if uniprot_table_path is not None:
        uniprot = pd.read_csv(uniprot_table_path, sep="\t", usecols=["Entry", "Protein names"])
        uniprot_map = uniprot.drop_duplicates("Entry").set_index("Entry")["Protein names"]
    from_uniprot = proteins["protein_Id"].map(uniprot_map)
    from_dataset = proteins["protein_Id"].map(own_map)
    proteins["description"] = from_uniprot.fillna(from_dataset)
    proteins["description_source"] = np.where(from_uniprot.notna(), "uniprot",
                                              np.where(from_dataset.notna(), "dataset", "none"))
    return proteins.reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 15. Comparing core-pathway networks across cell lines
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Used by `notebooks/07_dynamics_RPCST/network_comparison_cell_lines.ipynb`. Reads the runs
# `dynamic_network_core_pathway.ipynb` saved (one per cell line) and quantifies how they differ:
#
#   load_core_network_runs()        summaries + selected graphs, one per cell line
#   run_parameter_differences()     guard: were the runs made with the same settings?
#   network_elements()              the set a network is reduced to, at one of NETWORK_LEVELS
#   multilevel_overlap()            Jaccard / containment / only-A / only-B at every level
#   compare_to_reference()          each line vs the reference, next to the duplicate null
#   site_status_table()             rebuilds one line's site pool -> why a site is NOT selected
#   node_state_matrix()             selected / candidate / below cut / no response / not measured
#   gain_loss_table()               gained and lost sites vs the reference, split by reason
#   shared_timing_table()           activation-time shifts on the nodes two networks share
#   core_pathway_table()            forced-core member and time per group and line
#   feedback_loop_matrix()          which feedback loops close in which line
#   prize_capture_matrix()          cross-evaluation: line i's prize collected by network j
#   temporal_order_agreement_matrix()  cross-evaluation: is network j's ordering true in line i?
#   edit_locality_table()           does change concentrate near the edited protein?
#   write_network_comparison_dot()  union / pairwise differential network for Graphviz
#
# Node identity is shared between runs (a site key means the same residue in every line), so
# comparing two selected networks reduces to comparing sets: the graph edit distance between
# two labelled graphs IS the size of the symmetric difference of their node and edge sets.
# Spectral or kernel graph distances would throw that identity away and are not used.

NETWORK_LEVELS = ("phosphosite", "protein", "signalling_node", "core_member", "edge",
                  "kinase_substrate", "feedback", "tf_output")

NETWORK_LEVEL_DESCRIPTIONS = {
    "phosphosite": "selected phosphosite nodes (residue-level identity)",
    "protein": "every protein the network touches: kinase / adaptor nodes + proteins of selected sites",
    "signalling_node": "kinase and adaptor nodes (the proteins that carry signal)",
    "core_member": "forced-core group : chosen paralogue (e.g. RAF:RAF1)",
    "edge": "every selected edge (kinase->site, site->kinase, prior, feedback)",
    "kinase_substrate": "kinase -> phosphosite edges only (the data-driven routes)",
    "feedback": "closed feedback loops, site -> P*",
    "tf_output": "phosphosites that end a path (TF output sites)",
}

SITE_STATES = ("selected", "candidate", "below cut", "no response", "not measured")

SITE_STATE_DESCRIPTIONS = {
    "selected": "chosen by the optimiser",
    "candidate": "offered to the optimiser (top fraction, or a core-protein site) and NOT chosen",
    "below cut": "responded (passed every filter) but ranked below the top-fraction cut",
    "no response": "measured (localization + coverage passed) but failed the |log2 FC| / FFDR filter",
    "not measured": "failed localization or replicate coverage in this line: absent, not lost",
}

# Ordinal states -> one-hue ramp, dark = closer to selection; 'not measured' is hatched white.
SITE_STATE_COLORS = {
    "selected": VIZ_SEQUENTIAL[5],
    "candidate": VIZ_SEQUENTIAL[3],
    "below cut": VIZ_SEQUENTIAL[1],
    "no response": VIZ_NEUTRAL["candidate"],
    "not measured": "#ffffff",
}

# Summary keys that are INPUT parameters of a run (outputs such as objective_value differ by design).
RUN_PARAMETER_KEYS = ("dataset_tsv", "data_type", "condition", "activation_metric", "prize_metric",
                      "timepoint_grid", "allowed_activation_times", "root_uniprot", "filters",
                      "force_mode", "force_members", "core_groups", "prior_edges",
                      "prior_edge_weight", "add_core_sites", "multisite_mode", "multisite_rule",
                      "allow_site_leaves", "feedback_loops", "strict_sink_reach",
                      "feedback_node_cost", "feedback_edge_weight", "node_cost", "top_fraction")


def load_core_network_runs(results_dir: Path,
                           pattern: str,
                           cell_lines: Optional[Sequence[str]] = None,) -> tuple[pd.DataFrame, dict]:
    """
    Load the saved runs of dynamic_network_core_pathway.ipynb that match a file pattern.

    Args:
      results_dir: Folder the runs were written to (core_pathway_runs/).
      pattern: Glob for the summary files, e.g.
        '20261014_feedback_strict_20pcfraction_100_diaPSEF_*_EGF_*.summary.json'.
      cell_lines: Optional order (and subset) of cell lines. None orders by DIAPASEF_CELL_LINES,
        then alphabetically.

    Returns:
      Tuple (summaries, graphs). `summaries` is one row per run indexed by cell line, with a
      `prefix` column (path without suffix); `graphs` maps cell line to the selected
      nx.DiGraph read from the pickle. Raises ValueError when no file matches, or when two
      files give the same cell line (the pattern is too broad).
    """
    rows, graphs = [], {}
    for path in sorted(Path(results_dir).glob(pattern)):
        summary = json.loads(path.read_text())
        line = summary["cell_line"]
        if line in graphs:
            raise ValueError(f"Two runs for {line!r} match {pattern!r}; narrow the pattern.")
        prefix = Path(str(path)[:-len(".summary.json")])
        with open(f"{prefix}.selected_graph.pkl", "rb") as handle:
            graphs[line] = pickle.load(handle)
        summary["prefix"] = str(prefix)
        rows.append(summary)
    if not rows:
        raise ValueError(f"No summary file matches {pattern!r} in {results_dir}")
    table = pd.DataFrame(rows).set_index("cell_line")
    if cell_lines is None:
        known = [line for line in DIAPASEF_CELL_LINES if line in table.index]
        order = known + sorted(line for line in table.index if line not in known)
    else:
        order = [line for line in cell_lines if line in table.index]
    return table.loc[order], {line: graphs[line] for line in order}


def run_parameter_differences(summaries: pd.DataFrame,
                              keys: Sequence[str] = RUN_PARAMETER_KEYS,) -> pd.DataFrame:
    """
    List the input parameters that are NOT identical across the loaded runs.

    A comparison between networks is only a comparison between cell lines when everything else
    was held fixed. The filter log ('steps') is ignored because its row counts differ per line
    by design.

    Args:
      summaries: Output of load_core_network_runs.
      keys: Summary keys treated as input parameters.

    Returns:
      DataFrame (parameter x cell line) holding only the parameters that differ; empty when the
      runs are consistent.
    """
    def normalise(value):
        """
        Make a summary value comparable (drop the filter log, serialise containers).

        Args:
          value: A summary entry.

        Returns:
          A JSON string.
        """
        if isinstance(value, dict):
            # 'steps' is a per-line log; ffdr_cell_line defaults to the run's own line and is
            # inert when no FFDR filter was applied.
            value = {k: v for k, v in value.items()
                     if k != "steps" and not (k == "ffdr_cell_line" and value.get("max_ffdr") is None)}
        return json.dumps(value, sort_keys=True, default=str)

    rows = {}
    for key in keys:
        if key not in summaries.columns:
            continue
        values = summaries[key].map(normalise)
        if values.nunique() > 1:
            rows[key] = values
    return pd.DataFrame(rows).T


def comparison_gene_map(metadata_path: Optional[Path] = None,
                        extra: Optional[Dict[str, str]] = None,) -> Dict[str, str]:
    """
    UniProt accession -> gene symbol, for labelling kinase and adaptor nodes.

    Args:
      metadata_path: Protein-metadata parquet written by the core notebook (section 3.1), or
        None.
      extra: Further accession -> gene entries, applied last. None adds the inverse of
        EGFR_CORE_UNIPROT so the core proteins are always named.

    Returns:
      Dict accession -> gene symbol.
    """
    genes = uniprot_to_gene_map(metadata_path) if metadata_path is not None and Path(metadata_path).exists() else {}
    genes.update({acc: gene for gene, acc in EGFR_CORE_UNIPROT.items()} if extra is None else extra)
    return genes


def network_node_label(graph: nx.DiGraph,
                       node: str,
                       gene_map: Optional[Dict[str, str]] = None,) -> str:
    """
    Human-readable label of a node: gene_site for phosphosites, gene for proteins, gene* for P*.

    Args:
      graph: A selected network carrying the node.
      node: Node key.
      gene_map: Accession -> gene symbol.

    Returns:
      Label string; falls back to the node key.
    """
    gene_map = gene_map or {}
    data = graph.nodes[node] if node in graph else {}
    if data.get("node_type") == "phosphosite":
        return str(data.get("protein_site_id") or node)
    if data.get("node_type") == "feedback_state" or str(node).endswith("*"):
        base = str(data.get("feedback_of") or str(node).rstrip("*"))
        return f"{gene_map.get(base, base)}*"
    return str(data.get("gene") or gene_map.get(str(node), node))


def network_elements(graph: nx.DiGraph,
                     level: str = "phosphosite",) -> set:
    """
    Reduce a selected network to the set of elements compared at one level.

    Args:
      graph: Selected network (from load_core_network_runs).
      level: One of NETWORK_LEVELS (see NETWORK_LEVEL_DESCRIPTIONS).

    Returns:
      Set of hashable elements: node keys, accessions, 'GROUP:gene' strings or (source, target)
      edge tuples, depending on the level.
    """
    nodes = graph.nodes
    kind = {n: d.get("node_type") for n, d in graph.nodes(data=True)}
    if level == "phosphosite":
        return {n for n, t in kind.items() if t == "phosphosite"}
    if level == "protein":
        proteins = {n for n, t in kind.items() if t in {"kinase", "adaptor"}}
        proteins |= {str(nodes[n].get("protein_id")) for n, t in kind.items()
                     if t == "phosphosite" and nodes[n].get("protein_id")}
        return proteins
    if level == "signalling_node":
        return {n for n, t in kind.items() if t in {"kinase", "adaptor"}}
    if level == "core_member":
        return {f"{d['core_group']}:{d.get('gene', n)}" for n, d in graph.nodes(data=True) if d.get("core_group")}
    if level == "edge":
        return set(graph.edges())
    if level == "kinase_substrate":
        return {(u, v) for u, v, d in graph.edges(data=True) if d.get("edge_type") == "kinase_to_phosphosite"}
    if level == "feedback":
        return {(u, v) for u, v, d in graph.edges(data=True) if d.get("edge_type") == "feedback"}
    if level == "tf_output":
        return {n for n, t in kind.items() if t == "phosphosite" and graph.out_degree(n) == 0}
    raise ValueError(f"level must be one of {NETWORK_LEVELS}, got {level!r}")


def overlap_statistics(first: set,
                       second: set,) -> dict:
    """
    Size, overlap, Jaccard and containment of two element sets.

    Jaccard = |A∩B| / |A∪B| is capped by size asymmetry; containment = |A∩B| / min(|A|, |B|)
    is 1 when the smaller set is nested in the larger. Read them together (see
    containment_matrix).

    Args:
      first: Elements of network A.
      second: Elements of network B.

    Returns:
      Dict with n_a, n_b, shared, only_a, only_b, jaccard, containment (NaN when undefined).
    """
    shared = len(first & second)
    union = len(first | second)
    smaller = min(len(first), len(second))
    return {"n_a": len(first), "n_b": len(second), "shared": shared,
            "only_a": len(first - second), "only_b": len(second - first),
            "jaccard": shared / union if union else np.nan,
            "containment": shared / smaller if smaller else np.nan,}


def multilevel_overlap(graphs: dict,
                       levels: Sequence[str] = NETWORK_LEVELS,) -> pd.DataFrame:
    """
    Overlap statistics for every pair of cell lines at every level.

    Args:
      graphs: Cell line -> selected network.
      levels: Levels to compute (subset of NETWORK_LEVELS).

    Returns:
      Long DataFrame: level, line_a, line_b, n_a, n_b, shared, only_a, only_b, jaccard,
      containment. Each unordered pair appears once, in the order of `graphs`.
    """
    lines = list(graphs)
    rows = []
    for level in levels:
        sets = {line: network_elements(graphs[line], level) for line in lines}
        for i, first in enumerate(lines):
            for second in lines[i + 1:]:
                rows.append({"level": level, "line_a": first, "line_b": second,
                             **overlap_statistics(sets[first], sets[second])})
    return pd.DataFrame(rows)


def compare_to_reference(overlap: pd.DataFrame,
                         reference: str = "WT",
                         null_pair: Optional[tuple] = ("BRAFS151A1", "BRAFS151A2"),) -> pd.DataFrame:
    """
    Each cell line against the reference, next to the biological-duplicate null.

    The null pair is two independent cultures of the same genotype: their difference is what
    the whole pipeline (culture, MS, filtering, optimiser) produces with no genotype effect.
    `jaccard_excess` = null_jaccard - jaccard: positive means the line differs from the
    reference MORE than the duplicates differ from each other. It is one null value per level,
    not a distribution — read it as a yardstick, not as a p-value.

    Args:
      overlap: Output of multilevel_overlap.
      reference: Reference cell line.
      null_pair: The two duplicate lines, or None to skip.

    Returns:
      DataFrame with one row per (level, cell line) with n_reference, n_line, shared,
      only_reference (lost), only_line (gained), jaccard, containment, null_jaccard,
      null_containment, jaccard_excess.
    """
    rows = []
    for row in overlap.itertuples(index=False):
        if reference not in (row.line_a, row.line_b):
            continue
        flip = row.line_b == reference
        rows.append({"level": row.level,
                     "cell_line": row.line_a if flip else row.line_b,
                     "n_reference": row.n_b if flip else row.n_a,
                     "n_line": row.n_a if flip else row.n_b,
                     "shared": row.shared,
                     "only_reference": row.only_b if flip else row.only_a,
                     "only_line": row.only_a if flip else row.only_b,
                     "jaccard": row.jaccard,
                     "containment": row.containment,})
    table = pd.DataFrame(rows)
    if null_pair is not None and len(table):
        null = overlap[((overlap["line_a"] == null_pair[0]) & (overlap["line_b"] == null_pair[1]))
                       | ((overlap["line_a"] == null_pair[1]) & (overlap["line_b"] == null_pair[0]))]
        null = null.set_index("level")
        table["null_jaccard"] = table["level"].map(null["jaccard"])
        table["null_containment"] = table["level"].map(null["containment"])
        table["jaccard_excess"] = table["null_jaccard"] - table["jaccard"]
    return table


def overlap_heatmap_matrix(comparison: pd.DataFrame,
                           metric: str = "jaccard",
                           null_label: str = "null: BRAF1 vs BRAF2",) -> pd.DataFrame:
    """
    Pivot compare_to_reference into a (cell line x level) matrix with the null as first row.

    Args:
      comparison: Output of compare_to_reference.
      metric: 'jaccard' or 'containment'.
      null_label: Row label of the null row.

    Returns:
      DataFrame for plot_jaccard_heatmap (non-square is fine).
    """
    matrix = comparison.pivot(index="cell_line", columns="level", values=metric)
    levels = [lvl for lvl in NETWORK_LEVELS if lvl in matrix.columns]
    lines = list(dict.fromkeys(comparison["cell_line"]))
    matrix = matrix.loc[lines, levels]
    null_col = f"null_{metric}"
    if null_col in comparison.columns:
        null = comparison.drop_duplicates("level").set_index("level")[null_col].reindex(levels)
        matrix = pd.concat([pd.DataFrame([null.values], index=[null_label], columns=levels), matrix])
    return matrix


# ── 15.2 why is a site absent? the per-line site pool ────────────────────────────────────


def _resolve_dataset_path(dataset_tsv: str,
                          base_dir: Optional[Path] = None,) -> Path:
    """
    Resolve the dataset path stored in a run summary (relative to the core notebook's folder).

    Args:
      dataset_tsv: The summary's dataset_tsv entry.
      base_dir: Folder relative paths are resolved against; None = the 07_dynamics_RPCST folder.

    Returns:
      Absolute Path. Raises FileNotFoundError when it does not exist.
    """
    path = Path(dataset_tsv)
    if not path.is_absolute():
        base = Path(base_dir) if base_dir is not None else find_project_root() / "notebooks/07_dynamics_RPCST"
        path = (base / path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def site_status_table(summary: pd.Series,
                      core_protein_ids: Optional[Set[str]] = None,
                      cache_dir: Optional[Path] = None,
                      base_dir: Optional[Path] = None,) -> pd.DataFrame:
    """
    Rebuild one line's site pool with the run's own filters and label every site with WHY it
    could or could not be selected.

    Repeats sections 3.1-3.4 of dynamic_network_core_pathway.ipynb with the parameters stored
    in the run summary, in two stages:
      measured   = localization (+ contaminants and n:reps for TMT, replicate coverage for
                   diaPASEF) — the site was seen well enough to have a profile
      responsive = measured + |log2 FC| (+ FFDR) — the site table the run used
    and ranks the responsive sites by prize exactly as the core notebook does.

    Status (the 'selected' state is added later from the graph):
      candidate    rank <= ceil(top_fraction * n), or a site of a core protein when the run
                   used add_core_sites — the optimiser could have taken it
      below cut    responsive, outside the top fraction
      no response  measured, failed the response filters
    A site missing from the table was not measured in this line.

    ⚠ 'candidate' is an upper bound: build_candidate_graph also drops top-fraction sites
    without a kinase-substrate edge. That property is the same in every cell line (the
    kinase-substrate table is fixed), so a site selected in one line has its edges in all.

    Args:
      summary: One row of the summaries table (load_core_network_runs), name = cell line.
      core_protein_ids: Accessions of the core proteins (for add_core_sites). None = none.
      cache_dir: Parquet cache folder passed to load_network_dataset (core_pathway_runs/
        inputs_cache reuses the core notebook's copies).
      base_dir: Folder the summary's relative dataset path is resolved against.

    Returns:
      DataFrame indexed by site key (kinsub_site_id = the graph's phosphosite node key) with
      protein_site_id, protein_Id, status, prize (|peak log2 FC|), peak_log2_fc_vs_starve,
      activation_time, rank (NaN outside the responsive table). The attribute
      `.attrs['n_responsive']` holds the size of the rebuilt site table, to be checked against
      summary['n_sites_in_site_table'].
    """
    from src.filters import (filter_by_ffdr, filter_by_localization, filter_by_nreps,
                             filter_contaminants, filter_dynamics)
    from src.QC import subset_by_coverage

    line = summary.name
    condition = summary["condition"]
    filters = summary["filters"]
    tsv = _resolve_dataset_path(summary["dataset_tsv"], base_dir)
    loaded = load_network_dataset(tsv,
                                  line,
                                  condition,
                                  ffdr_cell_line=filters.get("ffdr_cell_line"),
                                  cache_dir=cache_dir,)
    loaded = add_site_localization(loaded)

    loc_col = "fully_localized" if filters.get("localization") == "full" else "LocalizedNumPhos"
    measured = filter_by_localization(loaded,
                                      min_localized=1,
                                      loc_col=loc_col,)
    if summary["data_type"] == "TMT":
        if filters.get("remove_contaminants"):
            measured = filter_contaminants(measured)
        if filters.get("min_reps") is not None:
            measured = filter_by_nreps(measured,
                                       min_reps=filters["min_reps"],)
    elif filters.get("min_coverage_reps") is not None:
        measured = subset_by_coverage(measured,
                                      cell_lines=[line],
                                      min_reps=filters["min_coverage_reps"],
                                      conditions=[condition],
                                      data_type="raw:abs",
                                      exclude_full=bool(filters.get("coverage_exclude_full")),
                                      verbose=False,)
    responsive = measured
    if filters.get("min_abs_fc") is not None:
        responsive = filter_dynamics(responsive,
                                     cell_lines=[line],
                                     conditions=[f"_{condition}_"],
                                     data_type="log2:FC",
                                     threshold=filters["min_abs_fc"],
                                     mode="extremes",
                                     exclude_full=True,)
    if filters.get("max_ffdr") is not None:
        responsive = filter_by_ffdr(responsive,
                                    cell_lines=[filters.get("ffdr_cell_line") or line],
                                    conditions=[condition],
                                    max_ffdr=filters["max_ffdr"],)

    kwargs = dict(activation_metric=summary["activation_metric"], prize_metric=summary["prize_metric"])
    measured_sites = prepare_network_site_table(measured, line, condition, **kwargs).set_index("kinsub_site_id")
    pool = prepare_network_site_table(responsive, line, condition, **kwargs)
    pool["rank"] = pool["peak_abs_log2_fc_vs_starve"].rank(ascending=False, method="first")
    n_top = int(np.ceil(len(pool) * float(summary["top_fraction"])))
    core_protein_ids = set(core_protein_ids or ())
    in_pool = pool["rank"] <= n_top
    if summary.get("add_core_sites", False):
        in_pool |= pool["protein_Id"].astype(str).isin(core_protein_ids)
    pool["status"] = np.where(in_pool, "candidate", "below cut")
    pool = pool.set_index("kinsub_site_id")

    table = measured_sites[["protein_site_id", "protein_Id", "peak_log2_fc_vs_starve",
                            "peak_abs_log2_fc_vs_starve", "peak_fc_time_min"]].copy()
    # The responsive table's choice of peptide form wins where the two differ.
    table.update(pool[["protein_site_id", "protein_Id", "peak_log2_fc_vs_starve",
                       "peak_abs_log2_fc_vs_starve", "peak_fc_time_min"]])
    missing = pool.index.difference(table.index)
    table = pd.concat([table, pool.loc[missing, table.columns]])
    table["status"] = pool["status"].reindex(table.index).fillna("no response")
    table["rank"] = pool["rank"].reindex(table.index)
    table = table.rename(columns={"peak_abs_log2_fc_vs_starve": "prize",
                                  "peak_fc_time_min": "activation_time"})
    table.attrs["n_responsive"] = len(pool)
    table.attrs["n_top"] = n_top
    return table


def node_state_matrix(graphs: dict,
                      status_tables: dict,
                      nodes: Optional[Sequence[str]] = None,) -> pd.DataFrame:
    """
    Phosphosite x cell line table of SITE_STATES, for the union of selected sites.

    The five states separate the three reasons a site can be missing from a network: the
    optimiser preferred something else (candidate), the response was weaker than in the other
    line (below cut / no response), or the site was simply not measured (not measured) — which
    is a coverage difference, never evidence of loss.

    Args:
      graphs: Cell line -> selected network.
      status_tables: Cell line -> site_status_table output.
      nodes: Site keys to report; None = every phosphosite selected in any line.

    Returns:
      DataFrame indexed by site key with one state column per cell line, plus `label`
      (protein_site_id), `n_selected`, `n_measured` (lines not 'not measured') and
      `selected_fraction_of_measured`; sorted by n_selected (desc) then label.
    """
    lines = list(graphs)
    if nodes is None:
        nodes = sorted(set().union(*(network_elements(graphs[line], "phosphosite") for line in lines)))
    states = pd.DataFrame(index=pd.Index(list(nodes), name="node"))
    labels = {}
    for line in lines:
        selected = network_elements(graphs[line], "phosphosite")
        status = status_tables[line]["status"] if line in status_tables else pd.Series(dtype=object)
        states[line] = [("selected" if node in selected else status.get(node, "not measured")) for node in nodes]
        for node in nodes:
            if node in graphs[line] and node not in labels:
                labels[node] = graphs[line].nodes[node].get("protein_site_id", node)
            elif node not in labels and line in status_tables and node in status_tables[line].index:
                labels[node] = status_tables[line].at[node, "protein_site_id"]
    states["label"] = [labels.get(node, node) for node in nodes]
    states["n_selected"] = (states[lines] == "selected").sum(axis=1)
    states["n_measured"] = (states[lines] != "not measured").sum(axis=1)
    states["selected_fraction_of_measured"] = states["n_selected"] / states["n_measured"].replace(0, np.nan)
    return states.sort_values(["n_selected", "label"], ascending=[False, True])


def site_value_matrix(states: pd.DataFrame,
                      status_tables: dict,
                      column: str = "prize",) -> pd.DataFrame:
    """
    The measured value behind each state: |peak log2 FC| (or activation time) per site and line.

    Shows whether a site lost in a mutant is lost because its response shrank — the
    distinction between "the optimiser chose differently" and "the data changed".

    Args:
      states: Output of node_state_matrix (its index and cell-line columns are used).
      status_tables: Cell line -> site_status_table output.
      column: 'prize', 'peak_log2_fc_vs_starve' or 'activation_time'.

    Returns:
      DataFrame (site key x cell line); NaN where the site was not measured.
    """
    lines = [c for c in states.columns if c in status_tables]
    return pd.DataFrame({line: status_tables[line][column].reindex(states.index) for line in lines})


def classify_conservation(states: pd.DataFrame,
                          reference: str = "WT",) -> pd.Series:
    """
    One category per site, from its row of node_state_matrix.

    Categories: 'conserved (all lines)'; 'reference + some mutants'; 'reference only';
    'mutants only (>= 2)'; 'one mutant only'.

    Args:
      states: Output of node_state_matrix.
      reference: Reference cell line.

    Returns:
      Series indexed like states.
    """
    lines = [c for c in states.columns if c not in {"label", "n_selected", "n_measured", "selected_fraction_of_measured"}]
    selected = states[lines] == "selected"
    n_lines = len(lines)

    def category(row) -> str:
        """
        Category of one site.

        Args:
          row: Boolean selection row.

        Returns:
          Category string.
        """
        count = int(row.sum())
        if count == n_lines:
            return "conserved (all lines)"
        if row[reference]:
            return "reference only" if count == 1 else "reference + some mutants"
        return "one mutant only" if count == 1 else "mutants only (>= 2)"

    return selected.apply(category, axis=1).rename("category")


def gain_loss_table(states: pd.DataFrame,
                    reference: str = "WT",) -> pd.DataFrame:
    """
    Sites lost and gained by each line relative to the reference, split by reason.

    lost   = selected in the reference, not in the line; reason = the site's state in the line
    gained = selected in the line, not in the reference; reason = its state in the reference
    Only 'candidate' is a choice of the optimiser on data that was there; 'below cut' and
    'no response' are a weaker response; 'not measured' is coverage.

    Args:
      states: Output of node_state_matrix.
      reference: Reference cell line.

    Returns:
      Long DataFrame: cell_line, direction ('lost' / 'gained' / 'shared'), reason, n.
    """
    lines = [c for c in states.columns if c not in {"label", "n_selected", "n_measured",
                                                     "selected_fraction_of_measured", "category"}]
    rows = []
    for line in lines:
        if line == reference:
            continue
        ref_sel = states[reference] == "selected"
        line_sel = states[line] == "selected"
        rows.append({"cell_line": line, "direction": "shared", "reason": "selected in both",
                     "n": int((ref_sel & line_sel).sum())})
        for direction, mask, other in (("lost", ref_sel & ~line_sel, line),
                                       ("gained", line_sel & ~ref_sel, reference)):
            counts = states.loc[mask, other].value_counts()
            for reason in SITE_STATES[1:]:
                rows.append({"cell_line": line, "direction": direction, "reason": reason,
                             "n": int(counts.get(reason, 0))})
    return pd.DataFrame(rows)


# ── 15.3 dynamics, core pathway and feedback ─────────────────────────────────────────────


def shared_timing_table(graphs: dict,
                        reference: str = "WT",
                        grid: Optional[Sequence[float]] = None,
                        gene_map: Optional[Dict[str, str]] = None,) -> pd.DataFrame:
    """
    Activation times of the nodes each line shares with the reference.

    Phosphosite times are MEASURED (the site's peak); kinase / adaptor / P* times are LATENT
    (chosen by the solver within the temporal constraints, weakly identified). They are kept in
    separate classes because only the first is data.

    Args:
      graphs: Cell line -> selected network.
      reference: Reference cell line.
      grid: Allowed activation times (minutes), used to express shifts in grid steps; None =
        the union of observed times.
      gene_map: Accession -> gene, for labels.

    Returns:
      Long DataFrame: cell_line, node, label, node_class ('measured' / 'latent'), t_reference,
      t_line, step_shift (index difference on the grid; positive = later in the line).
    """
    if grid is None:
        grid = sorted({float(d.get("assigned_activation_time")) for g in graphs.values()
                       for _, d in g.nodes(data=True) if d.get("assigned_activation_time") is not None})
    grid = [float(t) for t in grid]
    step = {t: i for i, t in enumerate(grid)}
    ref = graphs[reference]
    rows = []
    for line, graph in graphs.items():
        if line == reference:
            continue
        for node in set(ref.nodes) & set(graph.nodes):
            t_ref = ref.nodes[node].get("assigned_activation_time")
            t_line = graph.nodes[node].get("assigned_activation_time")
            if t_ref is None or t_line is None:
                continue
            node_type = ref.nodes[node].get("node_type")
            rows.append({"cell_line": line, "node": node,
                         "label": network_node_label(ref, node, gene_map),
                         "node_class": "measured" if node_type == "phosphosite" else "latent",
                         "t_reference": float(t_ref) + 0.0, "t_line": float(t_line) + 0.0,
                         "step_shift": step.get(float(t_line), np.nan) - step.get(float(t_ref), np.nan),})
    return pd.DataFrame(rows)


def timing_summary(timing: pd.DataFrame) -> pd.DataFrame:
    """
    Per line and node class: how far the shared nodes moved in time.

    Kendall's tau-b of the reference vs line times is the 'is the cascade order preserved'
    statistic (1 = identical order; ties are common on a 7-8 point grid, which tau-b handles).

    Args:
      timing: Output of shared_timing_table.

    Returns:
      DataFrame with cell_line, node_class, n_shared, fraction_same_time, median_abs_step_shift,
      n_earlier, n_later, kendall_tau, kendall_p.
    """
    from scipy.stats import kendalltau

    rows = []
    for (line, node_class), group in timing.groupby(["cell_line", "node_class"], sort=False):
        tau, p = (kendalltau(group["t_reference"], group["t_line"]) if len(group) >= 3
                  and group["t_reference"].nunique() > 1 and group["t_line"].nunique() > 1 else (np.nan, np.nan))
        rows.append({"cell_line": line, "node_class": node_class, "n_shared": len(group),
                     "fraction_same_time": float((group["step_shift"] == 0).mean()),
                     "median_abs_step_shift": float(group["step_shift"].abs().median()),
                     "n_earlier": int((group["step_shift"] < 0).sum()),
                     "n_later": int((group["step_shift"] > 0).sum()),
                     "kendall_tau": tau, "kendall_p": p,})
    return pd.DataFrame(rows)


def core_pathway_table(graphs: dict,
                       gene_map: Optional[Dict[str, str]] = None,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Which paralogue each forced-core group used, and when, in every line.

    In FORCE_MODE 'hard' group presence is forced; the outputs are the member choice and the
    assigned time.

    Args:
      graphs: Cell line -> selected network.
      gene_map: Accession -> gene (fallback when a node has no 'gene' attribute).

    Returns:
      Tuple (members, times): both group x cell line. `members` holds the selected genes joined
      by '/', `times` the earliest assigned activation time among them.
    """
    members, times = {}, {}
    for line, graph in graphs.items():
        for node, data in graph.nodes(data=True):
            group = data.get("core_group")
            if not group:
                continue
            gene = data.get("gene") or (gene_map or {}).get(node, node)
            members.setdefault(group, {}).setdefault(line, []).append(gene)
            t = data.get("assigned_activation_time")
            if t is not None:
                times.setdefault(group, {})[line] = min(float(t) + 0.0, times.get(group, {}).get(line, np.inf))  # + 0.0: no "-0"
    order = list(dict.fromkeys(g for graph in graphs.values() for _, d in graph.nodes(data=True)
                               if (g := d.get("core_group"))))
    member_table = pd.DataFrame({g: {line: "/".join(sorted(v)) for line, v in members[g].items()} for g in order}).T
    time_table = pd.DataFrame(times).T.reindex(order)
    return member_table.reindex(columns=list(graphs)), time_table.reindex(columns=list(graphs))


def feedback_loop_matrix(graphs: dict,
                         status_tables: Optional[dict] = None,
                         gene_map: Optional[Dict[str, str]] = None,) -> pd.DataFrame:
    """
    Feedback loop x cell line: is the loop closed, and if not, why.

    A loop is the edge site -> P* (the site on protein P, written by a downstream kinase,
    feeding back onto P). States: 'loop closed'; 'site selected, loop open' (the site is in the
    network on a forward path only); otherwise the site's SITE_STATES state in that line.

    Args:
      graphs: Cell line -> selected network.
      status_tables: Cell line -> site_status_table output (None: unselected sites read 'absent').
      gene_map: Accession -> gene, for labels.

    Returns:
      DataFrame indexed by 'site -> GENE*' with one column per line and `n_closed`, sorted by it.
    """
    loops = {}
    for graph in graphs.values():
        for u, v in network_elements(graph, "feedback"):
            loops[(u, v)] = f"{network_node_label(graph, u, gene_map)} -> {network_node_label(graph, v, gene_map)}"
    rows = {}
    for (site, state_node), label in loops.items():
        row = {}
        for line, graph in graphs.items():
            if graph.has_edge(site, state_node):
                row[line] = "loop closed"
            elif site in graph:
                row[line] = "site selected, loop open"
            elif status_tables and line in status_tables:
                row[line] = status_tables[line]["status"].get(site, "not measured")
            else:
                row[line] = "absent"
        rows[label] = row
    table = pd.DataFrame(rows).T.reindex(columns=list(graphs))
    table["n_closed"] = (table == "loop closed").sum(axis=1)
    return table.sort_values("n_closed", ascending=False)


# ── 15.4 cross-evaluation: score each network on every line's data ───────────────────────


def _line_prizes(status: pd.DataFrame,
                 transform: str = "abs",) -> pd.Series:
    """
    A line's prize per measured site, on the raw or the rank scale.

    Args:
      status: site_status_table output.
      transform: 'abs' = |peak log2 FC|; 'rank' = percentile of |peak log2 FC| among the line's
        measured sites (0-1), which removes the line's overall amplitude.

    Returns:
      Series indexed by site key.
    """
    prize = status["prize"].astype(float)
    if transform == "rank":
        return prize.rank(pct=True)
    if transform != "abs":
        raise ValueError("transform must be 'abs' or 'rank'")
    return prize


def prize_capture_matrix(graphs: dict,
                         status_tables: dict,
                         transform: str = "abs",) -> pd.DataFrame:
    """
    Cross-evaluation: how much of line i's prize does network j collect, relative to i's own.

        C[i, j] = sum_{s in sites(N_j)} p_i(s) / sum_{s in sites(N_i)} p_i(s)

    p_i is line i's measured |peak log2 FC| (0 where line i did not measure the site). A value
    near 1 means network j explains line i's data about as well as line i's own network: the
    two networks differ in which nodes they list, not in how much of the response they cover —
    solver indifference rather than biology. It can exceed 1: line i's optimum also pays edge
    and node costs and obeys line i's temporal order, which N_j is not checked against here
    (see temporal_order_agreement_matrix). With transform='rank' the overall amplitude of a line
    no longer counts — the amplitude-free version.

    Args:
      graphs: Cell line -> selected network.
      status_tables: Cell line -> site_status_table output.
      transform: 'abs' or 'rank' (see _line_prizes).

    Returns:
      Square DataFrame, rows = data line i, columns = network j.
    """
    lines = [line for line in graphs if line in status_tables]
    sites = {line: network_elements(graphs[line], "phosphosite") for line in lines}
    matrix = pd.DataFrame(np.nan, index=lines, columns=lines)
    for data_line in lines:
        prize = _line_prizes(status_tables[data_line], transform)
        own = prize.reindex(list(sites[data_line])).fillna(0).sum()
        for net_line in lines:
            matrix.loc[data_line, net_line] = prize.reindex(list(sites[net_line])).fillna(0).sum() / own if own else np.nan
    return matrix


def temporal_order_agreement_matrix(graphs: dict,
                                    status_tables: dict,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cross-evaluation of timing: is network j's causal ordering true in line i's data?

    For every pair of phosphosites (u, v) in network j where v lies downstream of u, count the
    pairs with t_i(u) <= t_i(v) under line i's MEASURED peak times. The ILP enforces this on its
    own data, so the diagonal is 1 by construction (a check of the rebuild). Off the diagonal it
    asks whether line j's wiring would still be temporally possible with line i's kinetics.

    Args:
      graphs: Cell line -> selected network.
      status_tables: Cell line -> site_status_table output (activation_time column).

    Returns:
      Tuple (agreement, n_pairs): square DataFrames, rows = data line i, columns = network j.
      Pairs where line i did not measure both sites are skipped.
    """
    lines = [line for line in graphs if line in status_tables]
    ordered_pairs = {}
    for line in lines:
        graph = graphs[line]
        sites = network_elements(graph, "phosphosite")
        ordered_pairs[line] = [(u, v) for u in sites for v in nx.descendants(graph, u) if v in sites]
    agreement = pd.DataFrame(np.nan, index=lines, columns=lines)
    counts = pd.DataFrame(0, index=lines, columns=lines)
    for data_line in lines:
        times = status_tables[data_line]["activation_time"].astype(float)
        for net_line in lines:
            pairs = [(times.get(u), times.get(v)) for u, v in ordered_pairs[net_line]]
            pairs = [(a, b) for a, b in pairs if pd.notna(a) and pd.notna(b)]
            counts.loc[data_line, net_line] = len(pairs)
            if pairs:
                agreement.loc[data_line, net_line] = np.mean([a <= b for a, b in pairs])
    return agreement, counts


# ── 15.5 is the change local to the edited protein? ──────────────────────────────────────


def union_network(graphs: dict,
                  merge_feedback_states: bool = True,) -> nx.DiGraph:
    """
    Union of the selected networks, each node and edge annotated with the lines holding it.

    Args:
      graphs: Cell line -> selected network.
      merge_feedback_states: True redirects site -> P* onto P (one node per protein).

    Returns:
      nx.DiGraph; node and edge attribute `lines` (list of cell lines) and `n_lines`, plus the
      node attributes of the first network that has the node.
    """
    union = nx.DiGraph()

    def key(graph, node):
        """
        Node key in the union (P* -> P when merging).

        Args:
          graph: Source network.
          node: Node key.

        Returns:
          Union node key.
        """
        if merge_feedback_states and graph.nodes[node].get("node_type") == "feedback_state":
            return graph.nodes[node].get("feedback_of") or str(node).rstrip("*")
        return node

    for line, graph in graphs.items():
        for node, data in graph.nodes(data=True):
            k = key(graph, node)
            if k not in union:
                union.add_node(k, **{a: v for a, v in data.items() if not (k != node and a in {"node_type", "gene"})}, lines=[])
                if k != node:
                    union.nodes[k]["node_type"] = "kinase"
            if line not in union.nodes[k]["lines"]:
                union.nodes[k]["lines"].append(line)
        for u, v, data in graph.edges(data=True):
            ku, kv = key(graph, u), key(graph, v)
            if not union.has_edge(ku, kv):
                union.add_edge(ku, kv, edge_type=data.get("edge_type"), lines=[])
            if line not in union.edges[ku, kv]["lines"]:
                union.edges[ku, kv]["lines"].append(line)
    for _, data in union.nodes(data=True):
        data["n_lines"] = len(data["lines"])
    for _, _, data in union.edges(data=True):
        data["n_lines"] = len(data["lines"])
    return union


def edit_locality_table(graphs: dict,
                        states: pd.DataFrame,
                        edited_genes: Dict[str, str],
                        gene_to_uniprot: Dict[str, str],
                        reference: str = "WT",
                        null_pair: Optional[tuple] = ("BRAFS151A1", "BRAFS151A2"),) -> pd.DataFrame:
    """
    Per site: its graph distance from the edited protein, and whether it changed.

    A mutation that removes one regulatory phosphosite should change the network NEAR the
    edited protein first; a change spread evenly over the network is amplitude or noise.
    Distance is the undirected shortest path in the union of all selected networks (the only
    topology the runs share; the candidate graph would be fairer but needs the 17M-row
    kinase-substrate table). A site counts only when it was measured in both lines compared,
    and 'changed' = selected in exactly one of them. The null pair is compared with each other,
    using the duplicates' own edited protein.

    Args:
      graphs: Cell line -> selected network.
      states: Output of node_state_matrix.
      edited_genes: Cell line -> edited gene (e.g. centroid_transfer.EDITED_SITES gene field).
      gene_to_uniprot: Gene -> accession.
      reference: Reference line.
      null_pair: Duplicate pair, or None.

    Returns:
      Long DataFrame: comparison, cell_line, edited_gene, edited_in_union, node, label,
      distance (NaN = edited protein not in the union, or unreachable), changed.
    """
    union = union_network(graphs).to_undirected()
    comparisons = [(line, reference, line) for line in graphs if line != reference and line in edited_genes]
    if null_pair is not None and all(line in graphs for line in null_pair):
        comparisons.append((f"null: {null_pair[0]} vs {null_pair[1]}", null_pair[0], null_pair[1]))
    rows = []
    for name, first, second in comparisons:
        gene = edited_genes.get(second) or edited_genes.get(first)
        accession = gene_to_uniprot.get(gene)
        in_union = accession in union
        distances = nx.single_source_shortest_path_length(union, accession) if in_union else {}
        both = (states[first] != "not measured") & (states[second] != "not measured")
        for node in states.index[both]:
            rows.append({"comparison": name, "cell_line": second, "edited_gene": gene,
                         "edited_in_union": in_union, "node": node, "label": states.at[node, "label"],
                         "distance": distances.get(node, np.nan),
                         "changed": (states.at[node, first] == "selected") != (states.at[node, second] == "selected"),})
    return pd.DataFrame(rows)


def locality_summary(locality: pd.DataFrame,
                     max_distance: int = 6,) -> pd.DataFrame:
    """
    Fraction of sites changed per distance bin, and the rank correlation of change with distance.

    Args:
      locality: Output of edit_locality_table.
      max_distance: Distances above this are pooled into the last bin.

    Returns:
      DataFrame: comparison, distance_bin, n_sites, n_changed, fraction_changed,
      spearman_rho (distance vs changed, per comparison; negative = change concentrates near
      the edit).
    """
    from scipy.stats import spearmanr

    rows = []
    for name, group in locality.groupby("comparison", sort=False):
        group = group.dropna(subset=["distance"])
        if group.empty:
            continue
        rho = spearmanr(group["distance"], group["changed"].astype(int)).statistic if group["changed"].nunique() > 1 else np.nan
        bins = group["distance"].clip(upper=max_distance).astype(int)
        for distance, sub in group.groupby(bins):
            rows.append({"comparison": name, "distance_bin": distance, "n_sites": len(sub),
                         "n_changed": int(sub["changed"].sum()),
                         "fraction_changed": float(sub["changed"].mean()), "spearman_rho": rho,})
    return pd.DataFrame(rows)


# ── 15.6 plots ───────────────────────────────────────────────────────────────────────────


def plot_state_heatmap(states: pd.DataFrame,
                       columns: Sequence[str],
                       state_colors: Dict[str, str],
                       labels: Optional[Sequence[str]] = None,
                       title: str = "",
                       hatch_states: Sequence[str] = ("not measured",),
                       ax=None,):
    """
    Categorical heatmap: one row per element, one column per cell line, cell colour = state.

    Args:
      states: DataFrame holding the state strings.
      columns: The state columns to draw (cell lines), in order.
      state_colors: State -> fill colour; also the legend order.
      labels: Row labels; None = states.index.
      title: Axes title.
      hatch_states: States drawn with a hatch so they read without colour.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    rows = len(states)
    if ax is None:
        _, ax = plt.subplots(figsize=(0.75 * len(columns) + 4.0, 0.2 * rows + 1.8))
    for i, (_, row) in enumerate(states.iterrows()):
        for j, column in enumerate(columns):
            state = row[column]
            ax.add_patch(Rectangle((j, i), 0.94, 0.88, facecolor=state_colors.get(state, "#ffffff"),
                                   edgecolor=VIZ_NEUTRAL["grid"], linewidth=0.5,
                                   hatch="////" if state in hatch_states else None,))
    ax.set_xlim(0, len(columns))
    ax.set_ylim(rows, 0)
    ax.set_xticks(np.arange(len(columns)) + 0.47, columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(rows) + 0.44, list(labels) if labels is not None else list(states.index), fontsize=7)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    handles = [Patch(facecolor=color, edgecolor=VIZ_INK["muted"], hatch="////" if state in hatch_states else None,
                     label=state) for state, color in state_colors.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              labelcolor=VIZ_INK["secondary"],)
    return ax


def plot_gain_loss(table: pd.DataFrame,
                   title: str = "Sites lost and gained relative to the reference",
                   ax=None,):
    """
    Diverging stacked bars per line: lost sites to the left, gained to the right, by reason.

    Reason shades run dark -> light from 'candidate' (the optimiser's choice on data that was
    there) to 'not measured' (coverage). Only the dark segment is a candidate for rewiring.

    Args:
      table: Output of gain_loss_table.
      title: Axes title.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    lines = list(dict.fromkeys(table["cell_line"]))
    if ax is None:
        _, ax = plt.subplots(figsize=(9.0, 0.55 * len(lines) + 1.8))
    reasons = list(SITE_STATES[1:])
    alphas = (1.0, 0.68, 0.42, 0.2)
    for i, line in enumerate(lines):
        sub = table[table["cell_line"] == line]
        for direction, sign, color in (("lost", -1, VIZ_SERIES[1]), ("gained", 1, VIZ_SERIES[0])):
            start = 0.0
            for reason, alpha in zip(reasons, alphas):
                n = int(sub[(sub["direction"] == direction) & (sub["reason"] == reason)]["n"].sum())
                if n:
                    ax.barh(i, sign * n, left=sign * start, height=0.62, color=color, alpha=alpha,
                            edgecolor="white", linewidth=1.0, hatch="////" if reason == "not measured" else None,)
                start += n
            ax.text(sign * (start + 0.6), i, f"{int(start)}", va="center", ha="left" if sign > 0 else "right",
                    fontsize=8, color=VIZ_INK["secondary"],)
        shared = int(sub[sub["direction"] == "shared"]["n"].sum())
        ax.text(0, i - 0.42, f"shared {shared}", ha="center", va="bottom", fontsize=7, color=VIZ_INK["muted"])
    ax.axvline(0, color=VIZ_INK["muted"], linewidth=0.8)
    ax.set_yticks(range(len(lines)), lines)
    ax.set_ylim(len(lines) - 0.5, -0.8)
    ax.grid(axis="x", color=VIZ_NEUTRAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    limit = ax.get_xlim()
    ax.set_xlim(min(limit[0], -1) * 1.12, max(limit[1], 1) * 1.12)
    _style_axis(ax, title, "<- lost (selected in reference only)      gained (selected in line only) ->", "")
    handles = [Patch(facecolor=VIZ_SERIES[1], alpha=a, hatch="////" if r == "not measured" else None, label=f"lost: {r}")
               for r, a in zip(reasons, alphas)]
    handles += [Patch(facecolor=VIZ_SERIES[0], alpha=a, hatch="////" if r == "not measured" else None, label=f"gained: {r}")
                for r, a in zip(reasons, alphas)]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              labelcolor=VIZ_INK["secondary"],)
    return ax


def plot_value_heatmap(values: pd.DataFrame,
                       labels: Optional[Sequence[str]] = None,
                       title: str = "",
                       value_label: str = "|peak log2 FC|",
                       states: Optional[pd.DataFrame] = None,
                       vmax: Optional[float] = None,
                       ax=None,):
    """
    Sequential heatmap of a per-site value across lines; selected cells outlined.

    Args:
      values: Output of site_value_matrix.
      labels: Row labels.
      title: Axes title.
      value_label: Colourbar label.
      states: node_state_matrix output; cells 'selected' there get a dark outline.
      vmax: Colour-scale maximum; None = 95th percentile.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    rows, columns = values.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(0.75 * columns + 4.0, 0.2 * rows + 1.8))
    cmap = LinearSegmentedColormap.from_list("seq_blue", VIZ_SEQUENTIAL)
    cmap.set_bad(VIZ_NEUTRAL["absent"])
    vmax = vmax if vmax is not None else float(np.nanpercentile(values.values, 95)) if np.isfinite(values.values).any() else 1.0
    image = ax.imshow(values.values.astype(float), cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    if states is not None:
        for i, node in enumerate(values.index):
            for j, line in enumerate(values.columns):
                if states.at[node, line] == "selected":
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=VIZ_INK["primary"], linewidth=1.2))
    ax.set_xticks(range(columns), values.columns, rotation=45, ha="right")
    ax.set_yticks(range(rows), list(labels) if labels is not None else list(values.index), fontsize=7)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label(value_label, color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_timing_shift(timing: pd.DataFrame,
                      grid: Sequence[float],
                      node_class: str = "measured",
                      ncols: int = 3,):
    """
    Small multiples, one per line: reference time (x) vs line time (y) of shared nodes.

    Bubble area = number of nodes at that (reference, line) time pair, with the count printed;
    nodes on the diagonal kept their time.

    Args:
      timing: Output of shared_timing_table.
      grid: Allowed activation times (minutes) — the axis ticks.
      node_class: 'measured' (phosphosites) or 'latent' (kinases / adaptors / P*).
      ncols: Panels per row.

    Returns:
      The matplotlib figure.
    """
    import matplotlib.pyplot as plt

    grid = [float(t) for t in grid]
    index = {t: i for i, t in enumerate(grid)}
    data = timing[timing["node_class"] == node_class]
    lines = list(dict.fromkeys(timing["cell_line"]))
    nrows = int(np.ceil(len(lines) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.2 * nrows), squeeze=False)
    for ax, line in zip(axes.flat, lines):
        sub = data[data["cell_line"] == line]
        counts = sub.groupby(["t_reference", "t_line"]).size()
        ax.plot([-0.5, len(grid) - 0.5], [-0.5, len(grid) - 0.5], color=VIZ_NEUTRAL["grid"], linewidth=1.0, zorder=0)
        for (t_ref, t_line), n in counts.items():
            x, y = index.get(t_ref), index.get(t_line)
            on_diag = x == y
            ax.scatter(x, y, s=40 + 28 * n, color=VIZ_SERIES[0] if on_diag else VIZ_SERIES[1],
                       alpha=0.8, edgecolor="white", linewidth=1.5,)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=7, color="white")
        ax.set_xticks(range(len(grid)), [f"{t:g}" for t in grid], fontsize=7)
        ax.set_yticks(range(len(grid)), [f"{t:g}" for t in grid], fontsize=7)
        ax.set_xlim(-0.6, len(grid) - 0.4)
        ax.set_ylim(-0.6, len(grid) - 0.4)
        same = (sub["step_shift"] == 0).mean() if len(sub) else np.nan
        _style_axis(ax, f"{line}  (n={len(sub)}, same t {same:.0%})", "reference time, min", f"{line} time, min")
    for ax in list(axes.flat)[len(lines):]:
        ax.set_visible(False)
    fig.suptitle(f"Activation time of shared {node_class} nodes (blue = unchanged, orange = shifted)",
                 x=0.01, ha="left", color=VIZ_INK["primary"], fontsize=11)
    fig.tight_layout()
    return fig


def plot_core_pathway(members: pd.DataFrame,
                      times: pd.DataFrame,
                      grid: Sequence[float],
                      title: str = "Forced core: chosen paralogue and assigned time",
                      ax=None,):
    """
    Group x line grid; cell colour = assigned activation time (ordinal, one-hue ramp), text =
    the chosen gene(s).

    Args:
      members: First output of core_pathway_table.
      times: Second output of core_pathway_table.
      grid: Allowed activation times — the colour steps.
      title: Axes title.
      ax: Optional matplotlib axes.

    Returns:
      The matplotlib axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    grid = [float(t) for t in grid]
    ramp = list(VIZ_SEQUENTIAL) + ["#071f40"]
    colors = ramp[:len(grid)] if len(grid) <= len(ramp) else ramp
    cmap = ListedColormap(colors)
    steps = times.apply(lambda col: col.map(lambda t: grid.index(float(t)) if pd.notna(t) and float(t) in grid else np.nan))
    if ax is None:
        _, ax = plt.subplots(figsize=(1.15 * times.shape[1] + 3.0, 0.5 * times.shape[0] + 1.8))
    image = ax.imshow(steps.values.astype(float), cmap=cmap, norm=BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)),
                      aspect="auto")
    for i in range(times.shape[0]):
        for j in range(times.shape[1]):
            text = members.iat[i, j] if i < members.shape[0] and j < members.shape[1] else ""
            if isinstance(text, str):
                step = steps.iat[i, j]
                ax.text(j, i, f"{text}\n{times.iat[i, j]:g} min", ha="center", va="center", fontsize=6.5,
                        color="white" if pd.notna(step) and step >= 3 else VIZ_INK["primary"],)
    ax.set_xticks(range(times.shape[1]), times.columns, rotation=45, ha="right")
    ax.set_yticks(range(times.shape[0]), times.index)
    _style_axis(ax, title)
    ax.spines[:].set_visible(False)
    bar = ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.02, ticks=range(len(colors)))
    bar.ax.set_yticklabels([f"{t:g}" for t in grid[:len(colors)]])
    bar.set_label("assigned time, min", color=VIZ_INK["secondary"], fontsize=9)
    bar.ax.tick_params(colors=VIZ_INK["secondary"], labelsize=8, length=0)
    bar.outline.set_visible(False)
    return ax


def plot_locality(summary: pd.DataFrame,
                  null_name: Optional[str] = None,
                  ncols: int = 3,):
    """
    Small multiples: fraction of sites changed vs distance from the edited protein, one panel
    per mutant, the duplicate null drawn grey in every panel.

    Args:
      summary: Output of locality_summary.
      null_name: The comparison name of the null (starts with 'null:'); None = detect it.
      ncols: Panels per row.

    Returns:
      The matplotlib figure (None when the summary is empty).
    """
    import matplotlib.pyplot as plt

    if summary.empty:
        return None
    names = list(dict.fromkeys(summary["comparison"]))
    null_name = null_name or next((n for n in names if n.startswith("null")), None)
    panels = [n for n in names if n != null_name]
    nrows = max(int(np.ceil(len(panels) / ncols)), 1)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.9 * nrows), squeeze=False, sharey=True)
    null = summary[summary["comparison"] == null_name] if null_name else None
    for ax, name in zip(axes.flat, panels):
        sub = summary[summary["comparison"] == name]
        if null is not None and len(null):
            ax.plot(null["distance_bin"], null["fraction_changed"], color=VIZ_INK["muted"], linewidth=2,
                    linestyle="--", label="duplicate null")
        ax.plot(sub["distance_bin"], sub["fraction_changed"], color=VIZ_SERIES[0], linewidth=2, marker="o",
                markersize=6, label=name)
        for row in sub.itertuples():
            ax.text(row.distance_bin, row.fraction_changed + 0.03, f"{row.n_changed}/{row.n_sites}", ha="center",
                    fontsize=6.5, color=VIZ_INK["secondary"])
        rho = sub["spearman_rho"].iloc[0]
        ax.grid(axis="y", color=VIZ_NEUTRAL["grid"], linewidth=0.8)
        ax.set_ylim(0, 1.08)
        _style_axis(ax, f"{name}  (rho {rho:+.2f})", "distance from edited protein (edges)", "fraction changed")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=7.5, labelcolor=VIZ_INK["secondary"])
    fig.tight_layout()
    return fig


def write_network_comparison_dot(graphs: dict,
                                 path: Path,
                                 gene_map: Optional[Dict[str, str]] = None,
                                 pair: Optional[tuple] = None,
                                 title: str = "",) -> Path:
    """
    Write a Graphviz DOT of the union of the networks (or of one pair, as a differential).

    Union mode (pair=None): fill darkness = number of lines selecting the node (one-hue ramp),
    edge width = number of lines using the edge, label carries 'k/N'.
    Pair mode (pair=(A, B)): nodes / edges only in A orange, only in B blue, shared grey.
    Phosphosites are ellipses, kinases boxes, adaptors rounded boxes; P* is merged onto its
    protein and feedback edges are dashed and do not constrain the layout.

    Args:
      graphs: Cell line -> selected network.
      path: Output .dot path.
      gene_map: Accession -> gene, for labels.
      pair: Optional (line_a, line_b) for a differential drawing.
      title: Graph label.

    Returns:
      The path written.
    """
    chosen = {line: graphs[line] for line in pair} if pair else graphs
    union = union_network(chosen)
    n_total = len(chosen)
    ramp = list(VIZ_SEQUENTIAL)
    lines_out = ["digraph G {", "  graph [rankdir=TB, newrank=true, splines=true, nodesep=0.15, ranksep=0.45,"
                 f" fontname=Helvetica, labelloc=t, label={quote_dot(title)}];",
                 "  node [fontname=Helvetica, fontsize=9, style=filled, penwidth=1.2];",
                 "  edge [arrowsize=0.6];"]

    def colours(holders: list) -> tuple[str, str, str]:
        """
        Fill, border and font colour for an element held by `holders`.

        Args:
          holders: Cell lines holding the element.

        Returns:
          (fill, border, fontcolor).
        """
        if pair:
            if len(holders) == 2:
                return VIZ_NEUTRAL["candidate"], VIZ_INK["muted"], VIZ_INK["primary"]
            return ((VIZ_SERIES[1], VIZ_SERIES[1], "white") if holders == [pair[0]]
                    else (VIZ_SERIES[0], VIZ_SERIES[0], "white"))
        step = int(round((len(holders) - 1) / max(n_total - 1, 1) * (len(ramp) - 1)))
        return ramp[step], ramp[min(step + 1, len(ramp) - 1)], "white" if step >= 3 else VIZ_INK["primary"]

    for node, data in union.nodes(data=True):
        fill, border, font = colours(data["lines"])
        node_type = data.get("node_type")
        shape = {"phosphosite": "ellipse", "adaptor": "box"}.get(node_type, "box")
        style = "filled,rounded" if node_type == "adaptor" else "filled"
        if node_type == "phosphosite":
            label = str(data.get("protein_site_id") or node)
        else:
            label = str(data.get("gene") or (gene_map or {}).get(str(node), node)).rstrip("*")
        if not pair:
            label += f"\\n{data['n_lines']}/{n_total}"
        lines_out.append(f"  {quote_dot(node)} [label={quote_dot(label)}, shape={shape}, style={quote_dot(style)},"
                         f" fillcolor={quote_dot(fill)}, color={quote_dot(border)}, fontcolor={quote_dot(font)}];")
    for u, v, data in union.edges(data=True):
        fill, border, _ = colours(data["lines"])
        colour = border if pair else VIZ_INK["muted"] if data["n_lines"] < n_total else VIZ_INK["primary"]
        width = 1.0 if pair else 0.6 + 2.4 * (data["n_lines"] - 1) / max(n_total - 1, 1)
        extra = ", style=dashed, constraint=false" if data.get("edge_type") == "feedback" else ""
        lines_out.append(f"  {quote_dot(u)} -> {quote_dot(v)} [color={quote_dot(colour)}, penwidth={width:.2f}{extra}];")
    lines_out.append("}")
    Path(path).write_text("\n".join(lines_out))
    return Path(path)


def write_union_graphviz_dot(graphs: dict,
                             path: Path,
                             gene_map: Dict[str, str],
                             title: str = "",
                             time_colors: dict | None = None,
                             core_groups: Optional[Dict[str, Sequence[str]]] = None,
                             prior_edges: Optional[Sequence[tuple]] = None,
                             root_node: Optional[str] = EGFR_UNIPROT,
                             merge_feedback_states: bool = True,
                             min_alpha: float = 0.3,
                             min_networks: int = 1,) -> list:
    """
    Draw the union of several selected networks in the per-run style of write_graphviz_dot.

    Same layout and styling as a single network (protein boxes, core cascade top-down, peak-time
    colours, SIGNOR-signed and curated edges, feedback / autophosphorylation loops), with the
    support of every element added on top:
      - every node label ends with 'k/N' (networks selecting it), and its border width grows
        with k;
      - phosphosites are coloured by their most frequent peak time across the networks (ties ->
        earliest); the label gives every peak time and the |log2 FC| range;
      - proteins show every assigned time;
      - kinase -> site edges are labelled 'weight · k/N' and loops 'loop type · k/N' (the edges
        the per-run figure labels too); every edge fades with lower k (alpha from min_alpha at
        k = 1 to opaque at k = N).
    Node / edge attributes are taken from the first network holding them.

    Args:
      graphs: Cell line -> selected network (e.g. from load_network_run_outputs).
      path: Output .dot path.
      gene_map: Accession -> gene symbol (uniprot_gene_symbols).
      title: Figure caption.
      time_colors: Peak-time -> fill colour; None = DIAPASEF_TIME_COLORS.
      core_groups: Core group -> gene symbols (summary 'core_groups'), for the top-down order.
        None = only the root is pinned.
      prior_edges: Prior edges between groups (summary 'prior_edges'), with core_groups.
      root_node: Node drawn on top (default EGFR).
      merge_feedback_states: As in write_graphviz_dot: True draws site -> P* back onto P.
      min_alpha: Opacity of an edge selected by a single network.
      min_networks: Draw only nodes and edges selected by at least this many networks (1 = the
        whole union). Nodes left without any edge are dropped.

    Returns:
      List of (source, target) edges drawn against the top-down order. The DOT file is written
      as a side effect.
    """
    time_colors = DIAPASEF_TIME_COLORS if time_colors is None else time_colors
    n_total = len(graphs)
    union = nx.DiGraph()
    node_lines: Dict[str, list] = {}
    edge_lines: Dict[tuple, list] = {}
    loop_types: Dict[tuple, list] = {}
    for line, graph in graphs.items():
        for node, data in graph.nodes(data=True):
            if node not in union:
                union.add_node(node, **data)
            node_lines.setdefault(node, []).append((line, data))
        for u, v, data in graph.edges(data=True):
            if not union.has_edge(u, v):
                union.add_edge(u, v, **data)
            elif data.get("draw_color") and not union.edges[u, v].get("draw_color"):
                union.edges[u, v].update(data)
            edge_lines.setdefault((u, v), []).append(line)
            if data.get("edge_type") == "feedback":
                loop_types.setdefault((u, v), []).append(feedback_loop_type(graph,
                                                                            u,
                                                                            v,))

    def support(k: int) -> float:
        """
        Position of k on the 1..N support scale.

        Args:
          k: Number of networks holding the element.

        Returns:
          0 at k = 1, 1 at k = N.
        """
        return (k - 1) / max(n_total - 1, 1)

    def fmt_times(values: list) -> str:
        """
        Format a set of times compactly.

        Args:
          values: Times in minutes (None entries ignored).

        Returns:
          '5' for one value, '2/5/15' for a few, '?' for none.
        """
        values = sorted({float(t) for t in values if t is not None and pd.notna(t)})
        return "/".join(f"{t:g}" for t in values) if values else "?"

    for node, held in node_lines.items():
        data = union.nodes[node]
        k = len(held)
        node_type = data.get("node_type")
        data["draw_node_penwidth"] = round(0.8 + 3.2 * support(k), 2)
        if node_type == "phosphosite":
            times = [d.get("activation_time") for _, d in held]
            counts = pd.Series([float(t) for t in times if t is not None and pd.notna(t)]).value_counts()
            if len(counts):
                mode = min(t for t, c in counts.items() if c == counts.max())
                data["draw_fillcolor"] = time_colors.get(int(mode) if float(mode).is_integer() else mode, "#6b7280")
            fcs = [abs(float(d["peak_abs_log2_fc_vs_starve"])) for _, d in held
                   if d.get("peak_abs_log2_fc_vs_starve") is not None]
            fc_text = (f"|log2FC|={min(fcs):.2f}" if fcs and min(fcs) == max(fcs)
                       else f"|log2FC|={min(fcs):.2f}-{max(fcs):.2f}" if fcs else "")
            data["draw_label"] = [str(data.get("protein_site_id", node)), f"t={fmt_times(times)} min", fc_text,
                                  f"{k}/{n_total}"]
            data["draw_border"] = "#0f172a"
        else:
            times = fmt_times([d.get("assigned_activation_time") for _, d in held])
            if node_type == "feedback_state":
                protein = data.get("feedback_of", node)
                gene = gene_map.get(str(protein)) or data.get("gene") or protein
                data["draw_label"] = [f"{gene}*", "feedback state", f"t={times}", f"{k}/{n_total}"]
            else:
                gene = gene_map.get(str(node)) or data.get("gene") or node
                data["draw_label"] = [str(gene), str(node), f"assigned t={times}", f"{k}/{n_total}"]
    for (u, v), held in edge_lines.items():
        data = union.edges[u, v]
        k = len(held)
        data["draw_alpha"] = round(min_alpha + (1 - min_alpha) * support(k), 3)
        if data.get("edge_type") == "feedback":
            types = pd.Series(loop_types[(u, v)]).value_counts()
            data["loop_type"] = types.index[0]
            data["draw_label"] = f"{'/'.join(types.index)} · {k}/{n_total}"
        elif data.get("edge_type") == "kinase_to_phosphosite" and "weight" in data:
            data["draw_label"] = f"{float(data['weight']):.2f} · {k}/{n_total}"

    if min_networks > 1:
        union.remove_edges_from([e for e, held in edge_lines.items() if len(held) < min_networks])
        union.remove_nodes_from([n for n, held in node_lines.items() if len(held) < min_networks])
        union.remove_nodes_from([n for n in list(union) if union.degree(n) == 0])

    core_layers = None
    if core_groups and prior_edges:
        gene_to_uniprot = {str(d["gene"]): str(n) for n, d in union.nodes(data=True)
                           if d.get("node_type") in {"kinase", "adaptor"} and d.get("gene")}
        gene_to_uniprot.update({g: a for a, g in gene_map.items()
                                if g in {x for genes in core_groups.values() for x in genes} and g not in gene_to_uniprot
                                and a in union})
        core_layers = core_layer_order(core_groups,
                                       prior_edges,
                                       gene_to_uniprot,)
    return write_graphviz_dot(union,
                              Path(path),
                              title,
                              time_colors=time_colors,
                              merge_feedback_states=merge_feedback_states,
                              group_sites_by_protein=True,
                              order_top_down=True,
                              root_node=root_node,
                              core_layers=core_layers,
                              gene_map=gene_map,
                              legend_notes=[f"k/{n_total}: number of networks selecting the node / edge"
                                            + (f" (only k >= {min_networks} drawn)" if min_networks > 1 else ""),
                                            "thicker node border, more opaque edge = more networks",
                                            "site colour: most frequent peak time; label: all peak times",],)


# ═════════════════════════════════════════════════════════════════════════════════════════
# 16. Loop-only networks: searching for (negative) feedback loops
# ═════════════════════════════════════════════════════════════════════════════════════════
#
# Used by `dynamic_network_feedback_loops.ipynb` (added 2026-10-15). The ILP is unchanged; only
# its terminals and exemptions differ from the core-pathway notebook:
#
#   terminals    every P* node -> SINK instead of TF site -> SINK (feedback_terminals), so
#                "reaching SINK" means "closing a loop onto a selected protein"
#   C9           strict reach: every selected node lies on a path that ends in a loop ...
#   leaf_nodes   ... except the forced core proteins and their sites (loop_mode_leaf_nodes)
#   C10          writer downstream of P; autophosphorylation does not count
#                (feedback_allow_autophosphorylation=False)
#   C4           min_sink_in_edges = the minimum number of loops (0 allowed)
#
# The ILP sees topology and time only. Whether a loop is NEGATIVE is scored afterwards by
# negative_feedback_table from two independent kinds of evidence: curated annotation (SIGNOR
# effect, PhosphoSitePlus ON_FUNCTION) and the data (does the protein's readout fall after the
# loop closes).

NEGATIVE_EFFECT_PATTERN = re.compile(r"down-regulates|inhibited", re.IGNORECASE)
POSITIVE_EFFECT_PATTERN = re.compile(r"up-regulates|induced", re.IGNORECASE)


def feedback_terminals(candidate_graph: nx.DiGraph,) -> list:
    """
    List the feedback-state nodes P* that serve as terminals of a loop-only network.

    Args:
      candidate_graph: Graph after add_feedback_state_nodes.

    Returns:
      Sorted list of P* node keys. Passed as `tfs` to dynamic_rpcst_selection, each gets an
      artificial P* -> SINK edge, so a path ends by closing a loop onto any selected protein.
    """
    return sorted(n for n, d in candidate_graph.nodes(data=True) if d.get("node_type") == "feedback_state")


def loop_mode_leaf_nodes(candidate_graph: nx.DiGraph,
                         core_protein_nodes: Sequence[str],
                         keep_core_sites: bool = True,) -> list:
    """
    Nodes exempt from "must lie on a path that ends in a loop" (C3 and C9) in a loop-only network.

    The forced core proteins are exempt, so a core protein that takes part in no loop (e.g. GAB2)
    can still be selected. With keep_core_sites, every measured site on a core protein may end a
    path too, so the core keeps its own sites; non-core sites still need a loop.

    Args:
      candidate_graph: Candidate graph (after add_core_pathway_nodes).
      core_protein_nodes: UniProt keys of every core protein node (all paralogues).
      keep_core_sites: Also exempt the phosphosites whose protein_id is a core protein.

    Returns:
      Sorted list of node keys for dynamic_rpcst_selection(leaf_nodes=).
    """
    core = {str(n) for n in core_protein_nodes}
    leaves = {n for n in core if n in candidate_graph}
    if keep_core_sites:
        leaves |= {n for n, d in candidate_graph.nodes(data=True)
                   if d.get("node_type") == "phosphosite" and str(d.get("protein_id")) in core}
    return sorted(leaves)


def site_annotation_table(tsv_path: Path,
                          columns: Sequence[str] = ("signor_kinase", "signor_effect", "signor_site", "ON_FUNCTION"),) -> pd.DataFrame:
    """
    Read the curated annotations of every site in a processed table, keyed like the network nodes.

    Args:
      tsv_path: Processed .tsv carrying `site`, `protein_Id` and the annotation columns
        (the `*_complete_signor.tsv` tables carry all four).
      columns: Annotation columns to read; absent ones are skipped.

    Returns:
      DataFrame indexed by kinsub_site_id ('{protein_Id}_{PhosSites}', the node key) with the
      annotation columns; several peptide rows of one site are joined with ' | '.
    """
    header = pd.read_csv(tsv_path, sep="\t", nrows=0).columns
    present = [c for c in columns if c in header]
    df = pd.read_csv(tsv_path, sep="\t", usecols=["site", "protein_Id"] + present, low_memory=False)
    df = add_site_localization(df)
    df = df[df["PhosSites"].notna()].copy()
    df["kinsub_site_id"] = df["protein_Id"].astype(str) + "_" + df["PhosSites"].astype(str)

    def join(values: pd.Series) -> object:
        """
        Join the distinct non-missing annotations of one site.

        Args:
          values: Annotation values of the rows of one site.

        Returns:
          ' | '-joined distinct strings, or NaN when there is none.
        """
        kept = list(dict.fromkeys(str(v) for v in values.dropna()))
        return " | ".join(kept) if kept else np.nan

    return df.groupby("kinsub_site_id")[present].agg(join)


def site_fc_profiles(dynamic_sites: pd.DataFrame,
                     loaded: pd.DataFrame,
                     cell_line: str,
                     condition: str,) -> pd.DataFrame:
    """
    The log2 FC time course of every network site, from the peptide row the site table kept.

    Args:
      dynamic_sites: Site table from prepare_network_site_table (its `site` column records which
        peptide row represents each kinsub_site_id).
      loaded: The table the site table was built from (load_network_dataset output).
      cell_line: Cell line.
      condition: Condition without underscores.

    Returns:
      DataFrame indexed by kinsub_site_id, one column per stimulation timepoint in minutes (int,
      ascending), holding {cell_line}_log2:FC_{condition}_{t}. `full` and `starve` are left out.
    """
    condition = str(condition).strip("_")
    fc_columns = [c for c in ColumnSpec.select(loaded,
                                               cell_lines=[cell_line],
                                               data_type="log2:FC",
                                               conditions=[f"_{condition}_"],
                                               exclude_full=True,)
                  if c.split("_")[0] == cell_line and not c.endswith("_starve")]
    by_time = {int(c.split("_")[-1]): c for c in fc_columns}
    rows = loaded.drop_duplicates("site").set_index("site")
    keep = dynamic_sites[dynamic_sites["site"].isin(rows.index)]
    profiles = rows.loc[keep["site"], [by_time[t] for t in sorted(by_time)]]
    profiles.columns = sorted(by_time)
    profiles.index = keep["kinsub_site_id"].values
    return profiles


def _effect_sign(texts: Sequence[str],) -> str:
    """
    Reduce annotation strings to one sign.

    Args:
      texts: Annotation strings (SIGNOR effects or PhosphoSitePlus functions).

    Returns:
      'negative', 'positive', 'mixed' (both kinds present) or 'none'.
    """
    joined = " ; ".join(str(t) for t in texts if isinstance(t, str))
    negative = bool(NEGATIVE_EFFECT_PATTERN.search(joined))
    positive = bool(POSITIVE_EFFECT_PATTERN.search(joined))
    if negative and positive:
        return "mixed"
    if negative:
        return "negative"
    if positive:
        return "positive"
    return "none"


def _signor_entries(annotation: pd.Series,
                    residues: Sequence[str],) -> list:
    """
    Split one site's aligned SIGNOR lists into (kinase, effect, residue) entries on given residues.

    Args:
      annotation: One row of site_annotation_table.
      residues: Residues of the network site, e.g. ['T693'] or ['S294', 'S301'].

    Returns:
      List of (kinase accession, effect, residue) tuples whose residue is in residues.
    """
    entries = []
    for kinases, effects, sites in zip(str(annotation.get("signor_kinase", "")).split(" | "),
                                       str(annotation.get("signor_effect", "")).split(" | "),
                                       str(annotation.get("signor_site", "")).split(" | ")):
        for kinase, effect, site in zip(kinases.split(";"), effects.split(";"), sites.split(";")):
            if site.strip() in residues and kinase not in {"", "nan"}:
                entries.append((kinase.strip(), effect.strip(), site.strip()))
    return entries


def negative_feedback_table(selected_graph: nx.DiGraph,
                            annotations: Optional[pd.DataFrame] = None,
                            profiles: Optional[pd.DataFrame] = None,
                            uniprot_to_gene: Optional[Dict[str, str]] = None,
                            min_readout_drop: float = 0.3,) -> pd.DataFrame:
    """
    Score every closed loop of a selected network for evidence that it is a NEGATIVE feedback.

    The ILP only says "a kinase downstream of P phosphorylates P after P was active". Two
    independent kinds of evidence for the sign are collected here, one row per site -> P* edge:

    Annotation (what is known about the site):
      signor_writer_effect  SIGNOR effect of a selected writer kinase on this residue
                            ('down-regulates activity', ...). The most specific evidence
      signor_any_effect     SIGNOR effects of any kinase on this residue
      psp_function          PhosphoSitePlus ON_FUNCTION of the site
      annotated_sign        'negative' / 'positive' / 'mixed' / 'none': the writer's SIGNOR effect
                            when there is one, else the other two together

    Data (what the protein does after the loop closes):
      t_close = the loop site's activation time. P's readout sites are the selected sites P
      writes (P a kinase) and the selected sites feeding P, the loop site excluded. Each readout
      profile y(t) is signed so that its peak is positive; drop = (max y up to t_close - mean y
      after t_close) / max y up to t_close. A readout is consistent with negative feedback when
      it peaks at or before t_close and drop >= min_readout_drop.
      n_readouts, n_consistent, median_drop, readouts
      data_supports_negative  True when most readouts are consistent (NaN with no readout, or
                            when t_close is the last timepoint)

    Calls (strongest first):
      'negative (annotated)'      annotated_sign negative
      'negative (data only)'      no annotation either way, data_supports_negative
      'positive (annotated)'      annotated_sign positive
      'conflicting annotation'    annotated_sign mixed
      'unresolved'                anything else

    Args:
      selected_graph: Subgraph returned by dynamic_rpcst_selection.
      annotations: site_annotation_table output; None skips the annotation columns.
      profiles: site_fc_profiles output; None skips the data columns.
      uniprot_to_gene: Optional accession -> gene map for readable labels.
      min_readout_drop: Fraction of the peak a readout must lose after t_close to count.

    Returns:
      DataFrame, one row per loop (as in feedback_loop_report) with loop_type, the annotation
      and data columns above and `call`, sorted by call strength.
    """
    uniprot_to_gene = uniprot_to_gene or {}

    def label(node: str) -> str:
        """
        Readable label for a node.

        Args:
          node: Node key.

        Returns:
          Gene for a protein node, protein_site_id for a site, else the key.
        """
        data = selected_graph.nodes[node] if node in selected_graph else {}
        return uniprot_to_gene.get(node) or data.get("gene") or data.get("protein_site_id") or node

    rows = []
    for site, fb_node, data in selected_graph.edges(data=True):
        if data.get("edge_type") != "feedback":
            continue
        protein = selected_graph.nodes[fb_node].get("feedback_of")
        writers = [u for u in selected_graph.predecessors(site)
                   if selected_graph[u][site].get("edge_type") == "kinase_to_phosphosite"]
        residues = [r for r in str(selected_graph.nodes[site].get("phosphosite", "")).split(";") if r]
        t_close = selected_graph.nodes[site].get("assigned_activation_time")
        row = {"site": selected_graph.nodes[site].get("protein_site_id", site),
               "protein": label(protein),
               "writers": ";".join(label(w) for w in writers),
               "loop_type": feedback_loop_type(selected_graph,
                                               site,
                                               fb_node,),
               "t_writers": ";".join(f"{float(selected_graph.nodes[w].get('assigned_activation_time')):g}"
                                     if selected_graph.nodes[w].get("assigned_activation_time") is not None else "NA"
                                     for w in writers),
               "t_protein": selected_graph.nodes[protein].get("assigned_activation_time") if protein in selected_graph else None,
               "t_close": t_close,}

        # --- annotation -------------------------------------------------------------------
        writer_sign, other_texts = "none", []
        if annotations is not None and site in annotations.index:
            annotation = annotations.loc[site]
            entries = _signor_entries(annotation, residues)
            writer_effects = [e for k, e, _ in entries if k in writers]
            row["signor_writer_effect"] = "; ".join(dict.fromkeys(writer_effects)) or np.nan
            row["signor_any_effect"] = "; ".join(dict.fromkeys(f"{label(k)}: {e}" for k, e, _ in entries)) or np.nan
            row["psp_function"] = annotation.get("ON_FUNCTION", np.nan)
            writer_sign = _effect_sign(writer_effects)
            other_texts = [e for _, e, _ in entries] + [row["psp_function"]]
        else:
            row.update({"signor_writer_effect": np.nan, "signor_any_effect": np.nan, "psp_function": np.nan})
        row["annotated_sign"] = writer_sign if writer_sign != "none" else _effect_sign(other_texts)

        # --- data -------------------------------------------------------------------------
        readouts = []
        if protein in selected_graph:
            readouts += [v for v in selected_graph.successors(protein)
                         if selected_graph[protein][v].get("edge_type") == "kinase_to_phosphosite"]
            readouts += [u for u in selected_graph.predecessors(protein)
                         if selected_graph[u][protein].get("edge_type") in {"phosphosite_to_kinase", "phosphosite_to_protein"}]
        readouts = [r for r in dict.fromkeys(readouts) if r != site]
        drops, consistent, used = [], 0, []
        if profiles is not None and t_close is not None:
            for readout in readouts:
                if readout not in profiles.index:
                    continue
                profile = profiles.loc[readout].dropna()
                before, after = profile[profile.index <= t_close], profile[profile.index > t_close]
                if before.empty or after.empty:
                    continue
                sign = np.sign(profile.loc[profile.abs().idxmax()]) or 1.0
                y_before, y_after = sign * before, sign * after
                peak = y_before.max()
                if peak <= 0:
                    continue
                drop = float((peak - y_after.mean()) / peak)
                drops.append(drop)
                used.append(f"{label(readout)} ({drop:+.2f})")
                peaks_before = profile.abs().idxmax() <= t_close
                consistent += int(peaks_before and drop >= min_readout_drop)
        row["n_readouts"] = len(drops)
        row["n_consistent"] = consistent
        row["median_drop"] = float(np.median(drops)) if drops else np.nan
        row["readouts"] = "; ".join(used)
        row["data_supports_negative"] = (consistent > len(drops) / 2) if drops else np.nan

        if row["annotated_sign"] == "negative":
            call = "negative (annotated)"
        elif row["annotated_sign"] == "positive":
            call = "positive (annotated)"
        elif row["annotated_sign"] == "mixed":
            call = "conflicting annotation"
        elif row["data_supports_negative"] is True:
            call = "negative (data only)"
        else:
            call = "unresolved"
        row["call"] = call
        rows.append(row)

    order = {"negative (annotated)": 0, "negative (data only)": 1, "conflicting annotation": 2,
             "positive (annotated)": 3, "unresolved": 4}
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["call", "protein"], key=lambda s: s.map(order) if s.name == "call" else s).reset_index(drop=True)


# ── 17. Literature-first kinase evidence and SIGNOR effect signs (2026-10-16) ─────────────
#
# Used by notebooks/07_dynamics_RPCST/dynamic_network_core_pathway_literature.ipynb. Purely
# additive: with kinase_priority="imputation" and no annotate_edge_effects call, a run is the
# same as before.
#
# Two sources of curated kinase -> site evidence:
#   kinsub 'literature' rows   already in the pickled kinase-substrate table. Their score is tiny
#                              (median 0.004), and build_candidate_graph keeps the MAX score over
#                              resources, so a literature-only edge costs ~1.0 (cost = 1 - weight)
#                              and the solver avoids it: literature is currently *penalised*.
#   SIGNOR                     the signor_kinase / signor_effect / signor_site columns of the
#                              *_complete_signor.tsv tables (merge_signor_kinases). These also say
#                              whether the phosphorylation up- or down-regulates the substrate.
#
# prioritize_literature_kinsub rewrites the kinsub table before build_candidate_graph:
#   "imputation"        unchanged (old behaviour)
#   "literature_boost"  every curated pair gets score >= literature_weight; predictions are kept
#   "literature_first"  for a residue with ANY curated kinase, only the curated kinases may write
#                       it; residues without curated evidence keep the predictions
#   "literature_only"   only curated pairs
#
# annotate_edge_effects signs the selected network: kinase -> site by the SIGNOR effect of that
# kinase on that residue, site -> protein (and site -> P* feedback) by the SIGNOR effect of the
# residue on its protein (any kinase). Green = up-regulates, red = down-regulates; only the edge
# types in color_edge_types (default: kinase -> site) are drawn in colour.

SIGNOR_POSITIVE_COLOR = "#16a34a"
SIGNOR_NEGATIVE_COLOR = "#dc2626"
# Prior-knowledge edges are green by default; with effect colouring on they are redrawn in this
# colour so green means "activating" only.
PRIOR_EDGE_COLOR_WITH_EFFECTS = "#111827"
LITERATURE_RESOURCES = ("literature", "signor")


def load_signor_groups(families_path: Optional[Path] = None,
                       complexes_path: Optional[Path] = None,) -> Dict[str, list]:
    """
    Read the SIGNOR protein-family and complex tables into id -> member UniProt accessions.

    SIGNOR reports a kinase family or complex by its own id ('SIGNOR-PF1' = ERK1/2,
    'SIGNOR-C17' = CyclinB/CDK1) instead of a UniProt accession. The exports are ';'-separated
    with a "LIST OF ENTITIES" column of ','-separated accessions.

    Args:
      families_path: SIGNOR_protein_families_*.csv, or None to skip families.
      complexes_path: SIGNOR_complexes_*.csv, or None to skip complexes.

    Returns:
      Dict SIGNOR id -> list of member UniProt accessions (families and complexes together).
    """
    groups: Dict[str, list] = {}
    for path in (families_path, complexes_path):
        if path is None:
            continue
        table = pd.read_csv(path, sep=";", dtype=str)
        for row in table.itertuples(index=False):
            members = [m.strip() for m in str(row[2]).split(",") if m.strip() and m.strip() != "nan"]
            groups[str(row[0]).strip()] = members
    return groups


def signor_effect_sign(effects: Sequence[str],) -> str:
    """
    Reduce SIGNOR EFFECT strings to one sign.

    Args:
      effects: EFFECT values, e.g. ['up-regulates activity', 'down-regulates quantity'].

    Returns:
      'positive' (only up-regulates), 'negative' (only down-regulates), 'mixed' (both) or
      'unknown' (neither, e.g. SIGNOR 'unknown', or no entry).
    """
    sign = _effect_sign(effects)
    return "unknown" if sign == "none" else sign


def signor_kinase_edges(tsv_path: Path,
                        signor_groups: Optional[Dict[str, list]] = None,
                        kinase_ids: Optional[Set[str]] = None,
                        verbose: bool = True,) -> pd.DataFrame:
    """
    Turn the SIGNOR columns of a processed table into kinase -> residue edges in kinsub format.

    The table's signor_kinase / signor_effect / signor_site columns are ';'-lists aligned entry by
    entry (merge_signor_kinases); each entry becomes one row. Family / complex ids are expanded
    to their members through signor_groups; ids that are neither a UniProt accession nor in
    signor_groups are dropped.

    Args:
      tsv_path: Processed *_complete_signor.tsv carrying site, protein_Id and the SIGNOR columns.
      signor_groups: SIGNOR id -> members, from load_signor_groups. None drops every family /
        complex entry.
      kinase_ids: Optional set of accessions allowed as writers (e.g. the kinsub sources). Applied
        to expanded family / complex members only, so a complex contributes its kinase subunit
        (CyclinB/CDK1 -> CDK1) and not the cyclin. Direct UniProt writers are always kept.
      verbose: Print how many entries were kept, expanded and dropped.

    Returns:
      DataFrame with columns source (kinase accession), target ('{protein_Id}_{residue}', the
      kinsub target format), signor_effect (';'-joined distinct effects of that pair),
      effect_sign (signor_effect_sign of them), signor_id (the original SIGNOR writer id(s)).
      One row per (source, target).
    """
    columns = ["site", "protein_Id", "signor_kinase", "signor_effect", "signor_site"]
    header = pd.read_csv(tsv_path, sep="\t", nrows=0).columns
    missing = [c for c in columns if c not in header]
    if missing:
        raise ValueError(f"{Path(tsv_path).name} has no {missing}: run merge_signor_kinases "
                         "(the *_complete_signor.tsv tables carry them).")
    df = pd.read_csv(tsv_path, sep="\t", usecols=columns, low_memory=False).dropna(subset=["signor_kinase"])
    rows = []
    for protein, kinases, effects, residues in zip(df["protein_Id"], df["signor_kinase"],
                                                   df["signor_effect"], df["signor_site"]):
        for kinase, effect, residue in zip(str(kinases).split(";"), str(effects).split(";"), str(residues).split(";")):
            rows.append((kinase.strip(), f"{protein}_{residue.strip()}", effect.strip()))
    entries = pd.DataFrame(rows, columns=["signor_id", "target", "signor_effect"]).drop_duplicates()

    groups = signor_groups or {}
    is_group = entries["signor_id"].str.startswith("SIGNOR-")
    direct = entries.loc[~is_group].assign(source=lambda t: t["signor_id"])
    grouped = entries.loc[is_group].assign(source=lambda t: t["signor_id"].map(groups)).dropna(subset=["source"]).explode("source")
    if kinase_ids is not None:
        grouped = grouped[grouped["source"].isin(kinase_ids)]
    n_unresolved = int(entries.loc[is_group, "signor_id"].map(lambda i: i not in groups).sum())
    edges = pd.concat([direct, grouped], ignore_index=True)

    def join(values: pd.Series) -> str:
        """
        Join distinct values of one (source, target) pair.

        Args:
          values: Strings of one pair.

        Returns:
          ';'-joined sorted distinct strings.
        """
        return ";".join(sorted(set(map(str, values))))

    edges = (edges.groupby(["source", "target"], as_index=False)
             .agg(signor_effect=("signor_effect", join), signor_id=("signor_id", join)))
    edges["effect_sign"] = [signor_effect_sign(e.split(";")) for e in edges["signor_effect"]]
    if verbose:
        print(f"SIGNOR: {len(entries)} (writer, residue, effect) entries -> {len(edges)} kinase -> residue edges "
              f"({int(is_group.sum())} family/complex entries, {n_unresolved} with an unknown SIGNOR id dropped)")
        print("  effect sign of the edges:", edges["effect_sign"].value_counts().to_dict())
    return edges[["source", "target", "signor_effect", "effect_sign", "signor_id"]]


def prioritize_literature_kinsub(kinsub: pd.DataFrame,
                                 signor_edges: Optional[pd.DataFrame] = None,
                                 mode: str = "literature_first",
                                 use_kinsub_literature: bool = True,
                                 literature_weight: float = 1.0,
                                 kinsub_literature_resource: str = "literature",) -> tuple[pd.DataFrame, dict]:
    """
    Rewrite the kinase-substrate table so curated (literature) kinase -> site pairs take priority
    over imputed ones. Pass the result to build_candidate_graph instead of the raw table.

    Curated pairs = kinsub rows whose resource is kinsub_literature_resource (when
    use_kinsub_literature) together with signor_edges. Every curated pair is (re)added as a row
    with score = literature_weight and resource 'literature' or 'signor', so after
    build_candidate_graph's max-over-resources its edge weight is at least literature_weight
    (edge cost = 1 - weight). Matching is per residue ('P27361_T202'), so it also applies to
    multi-site forms under multisite_mode='expand'.

    Args:
      kinsub: Table from load_kinsub (source, target, score, resource).
      signor_edges: Table from signor_kinase_edges, or None for kinsub literature only.
      mode: 'imputation' — return kinsub unchanged (old behaviour);
            'literature_boost' — keep every prediction, curated pairs get literature_weight;
            'literature_first' — on a residue with at least one curated kinase, drop the
              predicted (non-curated) writers; other residues keep their predictions;
            'literature_only' — keep curated pairs only.
      use_kinsub_literature: Count the kinsub 'literature' rows as curated evidence.
      literature_weight: Score given to curated pairs. 1.0 makes them free, like prior edges.
      kinsub_literature_resource: Value of kinsub.resource marking literature rows.

    Returns:
      Tuple (rewritten kinsub table with the four load_kinsub columns, statistics dict:
      n curated pairs from each source, n residues with curated evidence, n predicted rows
      removed).
    """
    if mode not in {"imputation", "literature_boost", "literature_first", "literature_only"}:
        raise ValueError("mode must be 'imputation', 'literature_boost', 'literature_first' or 'literature_only'")
    if mode == "imputation":
        return kinsub, {"mode": mode}
    curated = []
    is_lit = kinsub["resource"].astype(str) == kinsub_literature_resource
    if use_kinsub_literature:
        curated.append(kinsub.loc[is_lit, ["source", "target"]].assign(resource="literature"))
    if signor_edges is not None and len(signor_edges):
        curated.append(signor_edges[["source", "target"]].assign(resource="signor"))
    if not curated:
        raise ValueError("No curated evidence: enable use_kinsub_literature or pass signor_edges.")
    curated = pd.concat(curated, ignore_index=True).drop_duplicates()
    curated = curated.assign(score=float(literature_weight))[["source", "target", "score", "resource"]]
    curated_targets = set(curated["target"])

    if mode == "literature_only":
        kept = kinsub.iloc[0:0]
    elif mode == "literature_first":
        # Predictions survive only on residues without any curated writer. kinsub's own
        # literature rows are dropped here and re-added from `curated` with the new score.
        kept = kinsub.loc[~kinsub["target"].isin(curated_targets) & ~is_lit]
    else:
        kept = kinsub
    out = pd.concat([kept, curated], ignore_index=True)
    stats = {
        "mode": mode,
        "n_curated_pairs": int(len(curated)),
        "n_curated_pairs_kinsub_literature": int((curated["resource"] == "literature").sum()),
        "n_curated_pairs_signor": int((curated["resource"] == "signor").sum()),
        "n_curated_pairs_in_both": int(curated.duplicated(["source", "target"], keep=False).sum() // 2),
        "n_residues_with_curated_writer": len(curated_targets),
        "n_predicted_rows_removed": int(len(kinsub) - len(kept)) if mode != "literature_boost" else 0,
        "literature_weight": float(literature_weight),
    }
    return out, stats


def _site_residue_targets(graph: nx.DiGraph,
                          site: str,
                          via_residues: Optional[str] = None,) -> list:
    """
    The kinsub-format residue targets ('P27361_T202') of one phosphosite node.

    Args:
      graph: Network carrying the site node (protein_id, phosphosite attributes).
      site: Phosphosite node key.
      via_residues: Optional ';'-list of the residues an edge actually hit (multi-site edges).

    Returns:
      List of '{protein_id}_{residue}' strings.
    """
    data = graph.nodes[site]
    residues = str(via_residues or data.get("phosphosite") or site.split("_", 1)[-1]).split(";")
    return [f"{data.get('protein_id', site.split('_')[0])}_{r.strip()}" for r in residues if r.strip()]


def annotate_edge_effects(graph: nx.DiGraph,
                          signor_edges: pd.DataFrame,
                          positive_color: str = SIGNOR_POSITIVE_COLOR,
                          negative_color: str = SIGNOR_NEGATIVE_COLOR,
                          prior_color: Optional[str] = PRIOR_EDGE_COLOR_WITH_EFFECTS,
                          literature_penwidth: Optional[float] = 2.6,
                          color_edge_types: Sequence[str] = ("kinase_to_phosphosite",),) -> tuple[nx.DiGraph, pd.DataFrame]:
    """
    Mark every selected edge with the SIGNOR sign of the phosphorylation it stands for, so
    write_graphviz_dot draws activating edges green and inhibiting ones red.

    Two kinds of edge carry a sign:
      kinase -> site        the SIGNOR effect of THIS kinase on the site's residue(s); a pair
                            SIGNOR does not report stays uncoloured.
      site -> protein / P*  the SIGNOR effect of the residue on its own protein, over every
                            SIGNOR writer (phosphosite_to_kinase, phosphosite_to_protein and
                            feedback edges).
    'mixed' and 'unknown' keep the default colour. Attributes set on the copy: effect_sign,
    signor_effect, and draw_color / draw_penwidth (read by dot_edge). Prior-knowledge edges get
    draw_color = prior_color so that green only means "activating"; kinase -> site edges backed
    by a curated resource ('literature' / 'signor' in their resources) get draw_penwidth.

    Args:
      graph: Selected network (result["subgraph"]).
      signor_edges: Table from signor_kinase_edges.
      positive_color: Colour of up-regulating edges.
      negative_color: Colour of down-regulating edges.
      prior_color: Colour for prior_knowledge edges; None leaves them green.
      literature_penwidth: Line width of curated kinase -> site edges; None leaves it unchanged.
      color_edge_types: Edge types that are DRAWN green / red. Default: kinase -> site only. The
        sign is still stored (effect_sign, signor_effect) on the other edge types, which keep
        their default colour. Add 'phosphosite_to_kinase', 'phosphosite_to_protein', 'feedback'
        to colour the site -> protein arrows too.

    Returns:
      Tuple (annotated copy of graph, DataFrame with one row per signed or curated edge: source,
      target, edge_type, curated, effect_sign, signor_effect).
    """
    out = graph.copy()
    by_pair = signor_edges.set_index(["source", "target"])["signor_effect"].to_dict()
    by_residue = signor_edges.groupby("target")["signor_effect"].agg(";".join).to_dict()
    colors = {"positive": positive_color, "negative": negative_color}
    rows = []
    for u, v, data in out.edges(data=True):
        edge_type = data.get("edge_type")
        effects = []
        if edge_type == "kinase_to_phosphosite":
            for target in _site_residue_targets(out, v, data.get("via_residues")):
                if (str(u), target) in by_pair:
                    effects.extend(by_pair[(str(u), target)].split(";"))
        elif edge_type in {"phosphosite_to_kinase", "phosphosite_to_protein", "feedback"}:
            for target in _site_residue_targets(out, u):
                if target in by_residue:
                    effects.extend(by_residue[target].split(";"))
        elif edge_type == "prior_knowledge" and prior_color:
            data["draw_color"] = prior_color
            continue
        else:
            continue
        curated = edge_type == "kinase_to_phosphosite" and any(
            r in str(data.get("resources", "")).split(";") for r in LITERATURE_RESOURCES)
        if curated and literature_penwidth:
            data["draw_penwidth"] = literature_penwidth
        sign = signor_effect_sign(effects)
        data["effect_sign"] = sign
        if effects:
            data["signor_effect"] = ";".join(sorted(set(effects)))
        if sign in colors and edge_type in color_edge_types:
            data["draw_color"] = colors[sign]
        if effects or curated:
            rows.append({"source": u,
                         "target": v,
                         "edge_type": edge_type,
                         "curated": curated,
                         "effect_sign": sign,
                         "signor_effect": data.get("signor_effect"),})
    table = pd.DataFrame(rows, columns=["source", "target", "edge_type", "curated", "effect_sign", "signor_effect"])
    return out, table


# ── 18. Union of the per-cell-line networks + the diaPASEF rows of its sites (2026-10-19) ──
#
# Used by notebooks/07_dynamics_RPCST/dynamic_network_compbinator.ipynb. Reads saved runs only
# (summary.json + selected_graph.pkl + negative_feedback.tsv, through load_core_network_runs),
# never re-solves. Four products:
#   network_edge_union   one row per edge of any network: evidence (prior knowledge / curated /
#                        imputed / structural), weight and cost, SIGNOR sign, presence per line
#   network_node_union   one row per node: type, gene, per-line activation time and peak FC
#   network_loop_union   one row per feedback-loop site, with its per-line sign call
#   network_site_subset  the rows of the processed diaPASEF table behind the network's sites
#
# Prior-knowledge backbone edges (PRIOR_EDGES) carry no sign in the runs; they are signed here
# from SIGNOR protein -> protein relations (signor_protein_relations), matched on UniProt pair.

KINSUB_PREDICTORS = ("kinlib", "phosformer", "combined")
_STRINGENCY_ORDER = ("Strict", "Moderate", "Lenient")


def uniprot_gene_symbols(uniprot_table_path: Path,) -> Dict[str, str]:
    """
    UniProt accession -> primary gene symbol, from the reviewed human UniProt table.

    Args:
      uniprot_table_path: The uniprotkb_..._de_compressed.tsv table (columns Entry, Gene Names).

    Returns:
      Dict accession -> first gene symbol listed ('' entries are skipped).
    """
    table = pd.read_csv(uniprot_table_path, sep="\t", usecols=["Entry", "Gene Names"], dtype=str)
    genes = table["Gene Names"].fillna("").str.split().str[0]
    keep = genes.notna() & (genes != "")
    return dict(zip(table.loc[keep, "Entry"], genes[keep]))


def load_network_run_outputs(results_dir: Path,
                             pattern: str = "*.summary.json",
                             cell_lines: Optional[Sequence[str]] = None,) -> tuple[pd.DataFrame, dict, dict]:
    """
    Load every saved run in a folder: summaries, selected graphs and feedback-loop tables.

    Wraps load_core_network_runs (one run per cell line, error when two match) and adds the
    *.negative_feedback.tsv written by dynamic_network_feedback_loops.ipynb, when present.

    Args:
      results_dir: Folder holding the runs (e.g. feedback_loop_runs/20261019).
      pattern: Glob for the summary files; must select one run per cell line.
      cell_lines: Optional order / subset of cell lines; None = DIAPASEF_CELL_LINES order.

    Returns:
      Tuple (summaries, graphs, loops): summaries is one row per run indexed by cell line (with
      `prefix`), graphs maps cell line -> nx.DiGraph, loops maps cell line -> DataFrame (empty
      DataFrame when the run has no negative_feedback.tsv).
    """
    summaries, graphs = load_core_network_runs(results_dir,
                                               pattern,
                                               cell_lines=cell_lines,)
    loops = {}
    for line, prefix in summaries["prefix"].items():
        path = Path(f"{prefix}.negative_feedback.tsv")
        loops[line] = pd.read_csv(path, sep="\t") if path.exists() else pd.DataFrame()
    return summaries, graphs, loops


def signor_protein_relations(paths: Sequence[Path],
                             signor_groups: Optional[Dict[str, list]] = None,) -> pd.DataFrame:
    """
    SIGNOR causal relations between proteins, as UniProt source -> target with their effect.

    Reads SIGNOR exports (ENTITYA/IDA -> ENTITYB/IDB, EFFECT, MECHANISM, SIGNOR_ID). Family and
    complex ids (SIGNOR-PF*, SIGNOR-C*) are expanded to their members with signor_groups, so a
    'RAS family -> RAF' relation signs HRAS -> BRAF. Pathway exports with an extra
    PATHWAY_ID / PATHWAY_NAME prefix are read the same way.

    Args:
      paths: SIGNOR .tsv exports (e.g. SIGNOR-EGF_*.tsv, EGFR_relations_*.tsv).
      signor_groups: SIGNOR id -> member accessions (load_signor_groups); None = no expansion.

    Returns:
      DataFrame source, target, signor_effect, signor_mechanism, signor_id, one row per
      (expanded) relation, duplicates dropped.
    """
    groups = signor_groups or {}
    rows = []
    for path in paths:
        table = pd.read_csv(path, sep="\t", dtype=str)
        for rec in table.itertuples(index=False):
            rec = rec._asdict()
            sources = groups.get(rec["IDA"], [rec["IDA"]])
            targets = groups.get(rec["IDB"], [rec["IDB"]])
            for s in sources:
                for t in targets:
                    rows.append({"source": s,
                                 "target": t,
                                 "signor_effect": rec.get("EFFECT"),
                                 "signor_mechanism": rec.get("MECHANISM"),
                                 "signor_id": rec.get("SIGNOR_ID"),})
    return pd.DataFrame(rows, columns=["source", "target", "signor_effect", "signor_mechanism", "signor_id"]).drop_duplicates()


def classify_edge_evidence(edge_type: str,
                           resources: object,) -> tuple[str, str, str]:
    """
    Where an edge of a selected network comes from, in words.

    Args:
      edge_type: Edge attribute edge_type (kinase_to_phosphosite, prior_knowledge, feedback, ...).
      resources: Edge attribute `resources` (';'-joined kinsub resource names), or NaN.

    Returns:
      Tuple (knowledge, evidence, predictors):
        knowledge   'prior knowledge' | 'imputation' | 'structural'
        evidence    finer label, e.g. 'curated: KinSub literature + SIGNOR', 'imputed',
                    'core backbone (PRIOR_EDGES)', 'site -> own protein', 'feedback closure'
        predictors  for imputed kinase -> site edges, each predictor with its strictest passed
                    threshold ('kinlib (Strict); combined (Strict)'); '' otherwise.
    """
    tokens = [t for t in str(resources).split(";") if t and t != "nan"]
    if edge_type == "prior_knowledge":
        return "prior knowledge", "core backbone (PRIOR_EDGES)", ""
    if edge_type == "feedback":
        return "structural", "feedback closure (site -> P*)", ""
    if edge_type in {"phosphosite_to_kinase", "phosphosite_to_protein"}:
        return "structural", "site -> own protein", ""
    if edge_type != "kinase_to_phosphosite":
        return "structural", str(edge_type), ""
    literature = "literature" in tokens
    signor = "signor" in tokens
    predictors = []
    for name in KINSUB_PREDICTORS:
        levels = [lvl for lvl in _STRINGENCY_ORDER if f"{name}-{lvl}" in tokens]
        if levels:
            predictors.append(f"{name} ({levels[0]})")
    if literature or signor:
        source = " + ".join(s for s, flag in (("KinSub literature", literature), ("SIGNOR", signor)) if flag)
        return "prior knowledge", f"curated: {source}", "; ".join(predictors)
    return "imputation", "imputed", "; ".join(predictors)


def _per_line(values: dict) -> str:
    """
    Format a cell line -> value dict as 'WT:15;EGFRT693A:20' (missing values skipped).

    Args:
      values: Cell line -> value.

    Returns:
      ';'-joined 'line:value' string, '' when empty.
    """
    out = []
    for line, value in values.items():
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        out.append(f"{line}:{value}")
    return ";".join(out)


def _node_label(data: dict,
                node: str,
                gene_map: Dict[str, str],) -> str:
    """
    Readable label of a network node: protein_site_id for sites, gene for proteins, gene* for P*.

    Args:
      data: Node attribute dict.
      node: Node key.
      gene_map: Accession -> gene symbol.

    Returns:
      Label string; falls back to the node key.
    """
    if data.get("node_type") == "phosphosite":
        return str(data.get("protein_site_id") or node)
    if data.get("node_type") == "feedback_state" or str(node).endswith("*"):
        base = str(data.get("feedback_of") or str(node).rstrip("*"))
        return f"{gene_map.get(base, base)}*"
    gene = data.get("gene")
    if isinstance(gene, str) and gene:
        return gene
    return gene_map.get(str(node), str(node))


def network_node_union(graphs: dict,
                       gene_map: Optional[Dict[str, str]] = None,) -> pd.DataFrame:
    """
    Union of the nodes of several selected networks, one row per node.

    P* feedback-state nodes are kept as their own rows (not merged onto P), so the node table
    and the edge table use the same keys as the saved runs.

    Args:
      graphs: Cell line -> selected nx.DiGraph.
      gene_map: Accession -> gene symbol for kinase / adaptor labels.

    Returns:
      DataFrame with node, label, node_type, protein_id, gene, phosphosite, core_group,
      n_networks, cell_lines, in_{line} (0/1) per line, activation_time (per line, assigned by
      the solver), peak_log2FC (per line, sites only), union in/out degree. Sorted by
      n_networks (descending), node_type, label.
    """
    gene_map = gene_map or {}
    lines = list(graphs)
    records: Dict[str, dict] = {}
    for line, graph in graphs.items():
        for node, data in graph.nodes(data=True):
            rec = records.setdefault(node, {"node": node, "data": dict(data), "lines": [], "time": {}, "peak": {}})
            rec["lines"].append(line)
            rec["time"][line] = data.get("assigned_activation_time", data.get("activation_time"))
            if data.get("node_type") == "phosphosite":
                rec["peak"][line] = data.get("peak_log2_fc_vs_starve")
    in_deg, out_deg = {}, {}
    for graph in graphs.values():
        for u, v in graph.edges():
            out_deg.setdefault(u, set()).add(v)
            in_deg.setdefault(v, set()).add(u)
    rows = []
    for node, rec in records.items():
        data = rec["data"]
        node_type = data.get("node_type")
        if node_type == "phosphosite":
            protein = data.get("protein_id") or str(node).split("_")[0]
        elif node_type == "feedback_state":
            protein = data.get("feedback_of") or str(node).rstrip("*")
        else:
            protein = node
        row = {"node": node,
               "label": _node_label(data, node, gene_map),
               "node_type": node_type,
               "protein_id": protein,
               "gene": gene_map.get(str(protein), data.get("gene") or data.get("protein_name")),
               "phosphosite": data.get("phosphosite") if node_type == "phosphosite" else np.nan,
               "core_group": data.get("core_group"),
               "n_networks": len(rec["lines"]),
               "cell_lines": ";".join(rec["lines"]),}
        for line in lines:
            row[f"in_{line}"] = int(line in rec["lines"])
        row["activation_time"] = _per_line(rec["time"])
        row["peak_log2FC"] = _per_line({k: round(float(v), 3) for k, v in rec["peak"].items() if v is not None})
        row["union_in_degree"] = len(in_deg.get(node, ()))
        row["union_out_degree"] = len(out_deg.get(node, ()))
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values(["n_networks", "node_type", "label"], ascending=[False, True, True]).reset_index(drop=True)


def network_edge_union(graphs: dict,
                       gene_map: Optional[Dict[str, str]] = None,
                       prior_relations: Optional[pd.DataFrame] = None,) -> pd.DataFrame:
    """
    Union of the edges of several selected networks, one row per (source, target, edge_type).

    Evidence comes from classify_edge_evidence. The sign is the one annotate_edge_effects stored
    on the run's edge (kinase -> site: SIGNOR effect of that kinase on that residue; site ->
    protein / P*: SIGNOR effect of the residue on its own protein). Prior-knowledge backbone
    edges carry no sign in the runs and are signed here from `prior_relations` (SIGNOR protein
    -> protein, matched on the UniProt pair); an unmatched pair is 'unknown'.

    Args:
      graphs: Cell line -> selected nx.DiGraph.
      gene_map: Accession -> gene symbol for labels.
      prior_relations: Output of signor_protein_relations, or None (backbone stays 'unknown').

    Returns:
      DataFrame: source, target, source_label, target_label, source_type, target_type,
      edge_type, knowledge, evidence, predictors, resources, weight (max over lines),
      weight_min, edge_cost (1 - weight, what the solver pays), effect_sign, effect_source,
      signor_effect, signor_mechanism, via_residues, n_networks, cell_lines, in_{line} (0/1),
      target_activation_time (per line). Sorted by n_networks (descending), edge_type, labels.
    """
    gene_map = gene_map or {}
    lines = list(graphs)
    prior_lookup: Dict[tuple, list] = {}
    if prior_relations is not None and not prior_relations.empty:
        for rec in prior_relations.itertuples(index=False):
            prior_lookup.setdefault((rec.source, rec.target), []).append((rec.signor_effect, rec.signor_mechanism))
    records: Dict[tuple, dict] = {}
    for line, graph in graphs.items():
        for u, v, data in graph.edges(data=True):
            key = (u, v, data.get("edge_type"))
            rec = records.setdefault(key, {"data": dict(data), "lines": [], "weights": [], "time": {},
                                           "u": dict(graph.nodes[u]), "v": dict(graph.nodes[v]),
                                           "signs": set(), "effects": set(), "via": set(), "resources": set()})
            rec["lines"].append(line)
            if data.get("weight") is not None:
                rec["weights"].append(float(data["weight"]))
            rec["time"][line] = graph.nodes[v].get("assigned_activation_time", graph.nodes[v].get("activation_time"))
            if data.get("effect_sign"):
                rec["signs"].add(str(data["effect_sign"]))
            for effect in str(data.get("signor_effect") or "").split(";"):
                if effect and effect != "nan":
                    rec["effects"].add(effect)
            if isinstance(data.get("via_residues"), str) and data["via_residues"]:
                rec["via"].add(data["via_residues"])
            for token in str(data.get("resources") or "").split(";"):
                if token and token != "nan":
                    rec["resources"].add(token)
    rows = []
    for (u, v, edge_type), rec in records.items():
        resources = ";".join(sorted(rec["resources"]))
        knowledge, evidence, predictors = classify_edge_evidence(edge_type, resources)
        mechanism = ""
        if edge_type == "prior_knowledge":
            hits = prior_lookup.get((str(u), str(v)), [])
            effects = sorted({e for e, _ in hits if isinstance(e, str)})
            mechanism = ";".join(sorted({m for _, m in hits if isinstance(m, str)}))
            sign = signor_effect_sign(effects) if effects else "unknown"
            effect_source = "SIGNOR protein relation" if effects else "no SIGNOR relation found"
        else:
            effects = sorted(rec["effects"])
            signs = rec["signs"] - {"unknown"}
            sign = signs.pop() if len(signs) == 1 else ("mixed" if len(signs) > 1 else "unknown")
            if edge_type == "kinase_to_phosphosite":
                effect_source = "SIGNOR: this kinase on this residue" if effects else "no SIGNOR entry"
            else:
                effect_source = "SIGNOR: residue on its own protein" if effects else "no SIGNOR entry"
        weight = max(rec["weights"]) if rec["weights"] else np.nan
        row = {"source": u,
               "target": v,
               "source_label": _node_label(rec["u"], u, gene_map),
               "target_label": _node_label(rec["v"], v, gene_map),
               "source_type": rec["u"].get("node_type"),
               "target_type": rec["v"].get("node_type"),
               "edge_type": edge_type,
               "knowledge": knowledge,
               "evidence": evidence,
               "predictors": predictors,
               "resources": resources,
               "weight": weight,
               "weight_min": min(rec["weights"]) if rec["weights"] else np.nan,
               "edge_cost": 1.0 - weight if not np.isnan(weight) else np.nan,
               "effect_sign": sign,
               "effect_source": effect_source,
               "signor_effect": ";".join(effects),
               "signor_mechanism": mechanism,
               "via_residues": ";".join(sorted(rec["via"])),
               "n_networks": len(rec["lines"]),
               "cell_lines": ";".join(rec["lines"]),}
        for line in lines:
            row[f"in_{line}"] = int(line in rec["lines"])
        row["target_activation_time"] = _per_line(rec["time"])
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.sort_values(["n_networks", "edge_type", "source_label", "target_label"],
                             ascending=[False, True, True, True]).reset_index(drop=True)


def network_loop_union(loops: dict,) -> pd.DataFrame:
    """
    Union of the feedback loops (negative_feedback tables) of several runs, one row per site.

    Args:
      loops: Cell line -> negative_feedback DataFrame (from load_network_run_outputs).

    Returns:
      DataFrame: site, protein, writers (union), loop_type, annotated_sign, n_networks,
      cell_lines, call (per line), median_drop (per line), t_close (per line). Empty when no
      run has a loop table.
    """
    frames = [df.assign(cell_line=line) for line, df in loops.items() if not df.empty]
    if not frames:
        return pd.DataFrame()
    long = pd.concat(frames, ignore_index=True)
    rows = []
    for site, group in long.groupby("site", sort=False):
        writers = sorted({w for ws in group["writers"].dropna().astype(str) for w in ws.split(";") if w})
        rows.append({"site": site,
                     "protein": group["protein"].iloc[0],
                     "writers": ";".join(writers),
                     "loop_type": ";".join(sorted(group["loop_type"].dropna().astype(str).unique())),
                     "annotated_sign": ";".join(sorted(group["annotated_sign"].dropna().astype(str).unique())),
                     "n_networks": group["cell_line"].nunique(),
                     "cell_lines": ";".join(group["cell_line"]),
                     "call": _per_line(dict(zip(group["cell_line"], group["call"]))),
                     "median_drop": _per_line(dict(zip(group["cell_line"],
                                                       pd.to_numeric(group["median_drop"], errors="coerce").round(3)))),
                     "t_close": _per_line(dict(zip(group["cell_line"], group["t_close"]))),})
    return pd.DataFrame(rows).sort_values(["n_networks", "site"], ascending=[False, True]).reset_index(drop=True)


def network_site_subset(tsv_path: Path,
                        node_union: pd.DataFrame,
                        graphs: Optional[dict] = None,
                        condition: str = "EGF",
                        prize_metric: str = "FC",
                        chunksize: int = 5000,) -> pd.DataFrame:
    """
    The rows of a processed table (all columns) behind the phosphosite nodes of the networks.

    A site node key is '{accession}_{PhosSites}' ('P28482_T185;Y187'); each table row gets the
    same key from its `site` string (add_site_localization), and every row whose key is a
    network site is kept — i.e. every peptide form of that site, not only the one a run used.
    The table is read in chunks, so the 1 GB diaPASEF file never sits in memory whole.

    With `graphs`, the row each run actually used is flagged: a run keeps, per site, the row
    with the largest |prize|, and stores that value on the node (peak_log2_fc_vs_starve). The
    row whose {line}_log2:{prize_metric}_{condition}_{t} equals it (|diff| < 1e-6) at some t is
    that line's row.

    Args:
      tsv_path: Processed table the runs were built from (summary['dataset_tsv']).
      node_union: Output of network_node_union.
      graphs: Cell line -> selected network, to flag the rows each run used; None skips it.
      condition: Condition of the runs, without underscores.
      prize_metric: 'FC' or 'step', the runs' prize metric (summary['prize_metric']).
      chunksize: Rows per chunk.

    Returns:
      DataFrame: network_site_id, network_site_label, n_networks, cell_lines, used_by_run (lines
      whose run used this row; '' when another form was used), then every column of the table.
      Sorted by network_site_id.
    """
    sites = node_union[node_union["node_type"] == "phosphosite"].set_index("node")
    wanted = set(sites.index)
    kept = []
    for chunk in pd.read_csv(tsv_path, sep="\t", chunksize=chunksize, low_memory=False):
        keys = add_site_localization(chunk[["site", "protein_Id"]])
        key = keys["protein_Id"].astype(str) + "_" + keys["PhosSites"].astype(str)
        mask = key.isin(wanted) & keys["PhosSites"].notna()
        if mask.any():
            kept.append(chunk.loc[mask].assign(network_site_id=key[mask].values))
    subset = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=["network_site_id"])
    subset["network_site_label"] = subset["network_site_id"].map(sites["label"])
    subset["n_networks"] = subset["network_site_id"].map(sites["n_networks"])
    subset["cell_lines"] = subset["network_site_id"].map(sites["cell_lines"])
    used = pd.Series("", index=subset.index)
    if graphs is not None:
        condition = str(condition).strip("_")
        for line, graph in graphs.items():
            columns = [c for c in ColumnSpec.select(subset,
                                                    cell_lines=[line],
                                                    data_type=f"log2:{prize_metric}",
                                                    conditions=[f"_{condition}_"],)
                       if c.split("_")[0] == line]
            for node, data in graph.nodes(data=True):
                if data.get("node_type") != "phosphosite" or data.get("peak_log2_fc_vs_starve") is None:
                    continue
                rows = subset.index[subset["network_site_id"] == node]
                if len(rows) == 0 or not columns:
                    continue
                diff = (subset.loc[rows, columns] - float(data["peak_log2_fc_vs_starve"])).abs()
                hit = rows[(diff < 1e-6).any(axis=1).values]
                for r in hit[:1]:
                    used[r] = f"{used[r]};{line}" if used[r] else line
    subset["used_by_run"] = used
    front = ["network_site_id", "network_site_label", "n_networks", "cell_lines", "used_by_run"]
    subset = subset[front + [c for c in subset.columns if c not in front]]
    return subset.sort_values(["network_site_id", "used_by_run"], ascending=[True, False]).reset_index(drop=True)
