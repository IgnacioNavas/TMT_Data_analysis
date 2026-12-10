"""
Deconvolution of multiply-phosphorylated peptides into single phosphosites, and a
site x kinase percentile matrix from kinase_library.

Used by `notebooks/05_downstream/kinase_matrix_deconvoluted_sites.ipynb`.

Module layout
─────────────
1. Column / row selection — select_condition_columns(), load_condition_table(),
                           drop_unquantified(), filter_fully_localized()
   diaPASEF adapters       — add_localization_from_index(), mark_phosphosites(),
                           rebuild_site_keys()
2. Deconvolution          — deconvolute_multisite_rows(), deconvolution_summary()
3. Kinase matrix          — kinase_percentile_matrix(), unscorable_sites()

Design notes
────────────
* TMT `site` keys look like `{protein}_{startModSite}_{endModSite}_{NumPhos}_{LocalizedNumPhos}_{sites}~{seq}`
  with phospho residues in lowercase. `startModSite` / `endModSite` are the first and last
  S/T/Y of the peptide, so they do not depend on the phospho state. A deconvoluted row is
  therefore named exactly like the singly-phosphorylated form of the same peptide would be,
  plus a suffix (default "_dec"):
      A0FGR8_753_766_2_2_S755S758~EPTPsIAsDISLPIATQELR
        -> A0FGR8_753_766_1_1_S755~EPTPsIASDISLPIATQELR_dec
        -> A0FGR8_753_766_1_1_S758~EPTPSIAsDISLPIATQELR_dec
  When the same residue comes out of several parents the key gets the parent's pattern
  appended (`..._dec_S755S758`, `..._dec_S755S758S761`) so every key stays unique.
* Deconvoluted rows copy every value (abundances, FC, ...) of their parent peptide.
* Window building and UniProt lookup are reused from `src/kinase_prediction.py`.
"""
import re

import numpy as np
import pandas as pd
import kinase_library as kl

from src.column_spec import ColumnSpec
from src.kinase_prediction import (add_kinase_windows,
                                   parse_single_phosphosite,)


# ---------------------------------------------------------------------------
# 1. Column / row selection
# ---------------------------------------------------------------------------
def _is_data_column(col,):
    """
    Tell whether a column follows the `{CellLine}_{DataType}_...` data scheme.

    A data column has a second "_"-field containing ":" (e.g. "log2:FC", "raw:abs",
    "peak:FC"). Metadata such as `n:reps`, `ON_FUNCTION` or
    `ANYLINEC_n_cell_lines_tested_EGF` does not.

    Args:
        col: column name.

    Returns:
        True for a data column, False for a metadata column.
    """
    parts = col.split("_")
    return len(parts) > 1 and ":" in parts[1]


def select_condition_columns(df,
                             cell_lines,
                             conditions,):
    """
    Keep the metadata columns plus every data column of the given cell lines and conditions.

    Data columns are found with `ColumnSpec.select()` for every data type present in the
    frame (raw:abs, log2:FC, log2:FDR, ...). Data columns of other cell lines, other
    conditions, the `_ALL_omnibus` limma columns and the flat `peak:` annotations are
    dropped; metadata columns are kept untouched. Works on the single-cell-line TMT tables
    and on the 8-cell-line diaPASEF table alike.

    Args:
        df: dataframe following the `{CellLine}_{DataType}_{Treatment}_...` scheme (an
            empty frame with only the header is fine — see load_condition_table()).
        cell_lines: list of cell lines to keep, e.g. ["WT"].
        conditions: list of condition tokens with delimiters, e.g. ["_EGF_"].

    Returns:
        Copy of df restricted to metadata + the selected data columns (original order).
    """
    data_cols = [c for c in df.columns if _is_data_column(c)]
    own_cols = [c for c in data_cols if any(c.startswith(f"{cl}_") for cl in cell_lines)]
    data_types = sorted({c.split("_")[1] for c in own_cols})
    selected = set()
    for data_type in data_types:
        selected.update(ColumnSpec.select(df,
                                          cell_lines=cell_lines,
                                          data_type=data_type,
                                          conditions=conditions,))
    keep = [c for c in df.columns if c in selected or not _is_data_column(c)]
    return df[keep].copy()


def load_condition_table(path,
                         cell_lines,
                         conditions,
                         sep="\t",):
    """
    Read only the metadata and the selected cell lines' / conditions' data columns.

    The header is read first and passed through select_condition_columns(), so the large
    diaPASEF table (~1 GB, 8 cell lines) is never loaded in full.

    Args:
        path: TSV file.
        cell_lines: list of cell lines to keep, e.g. ["WT"].
        conditions: list of condition tokens with delimiters, e.g. ["_EGF_"].
        sep: field separator (default tab).

    Returns:
        (df, n_columns_on_disk): the reduced dataframe and the number of columns in the file.
    """
    header = pd.read_csv(path,
                         sep=sep,
                         nrows=0,)
    keep = list(select_condition_columns(header,
                                         cell_lines=cell_lines,
                                         conditions=conditions,).columns)
    df = pd.read_csv(path,
                     sep=sep,
                     usecols=keep,
                     low_memory=False,)
    return df[keep], header.shape[1]


def drop_unquantified(df,
                      cell_line,
                      condition,
                      data_type="log2:FC",):
    """
    Drop rows with no value in any fold-change column of one cell line and condition.

    On diaPASEF ~30% of rows have no profile at all in a given cell line; they would be
    scored by kinase_library and then ignored by KSEA. On TMT almost nothing is dropped.

    Args:
        df: dataframe with {cell_line}_{data_type}_{_condition_}_{tp} columns.
        cell_line: cell line token, e.g. "WT".
        condition: condition token without underscores, e.g. "EGF".
        data_type: data type to check (default "log2:FC").

    Returns:
        (kept_df, n_dropped).
    """
    cols = ColumnSpec.select(df,
                             cell_lines=[cell_line],
                             data_type=data_type,
                             conditions=[f"_{condition}_"],)
    if not cols:
        raise ValueError(f"No {cell_line}_{data_type}_{condition} columns in the table.")
    mask = df[cols].notna().any(axis=1)
    return df[mask].copy(), int((~mask).sum())


def add_localization_from_index(df,
                                index_col="peptide_index",):
    """
    Add `NumPhos`, `LocalizedNumPhos` and `PhosSites` parsed from the diaPASEF `peptide_index`.

    `peptide_index` is `{protein}_{start}_{end}_{n_phospho}_{n_localized}[_{positions}]`,
    e.g. 'Q9H2G2_565_571_2_2_S565T569'. `PhosSites` reuses
    `dynamic_rpcst.phossites_from_peptide_index` ('S565;T569', the TMT format). The TMT
    tables already carry these three columns and do not need this step.
    A few diaPASEF rows list more localized positions than phosphorylations (3_4); they
    fail filter_fully_localized(), which requires the two counts to be equal.

    Args:
        df: dataframe with a peptide_index column.
        index_col: column name (default "peptide_index").

    Returns:
        Copy of df with the three columns added (PhosSites "0" when nothing is localized,
        as in the TMT tables).
    """
    from src.dynamic_rpcst import phossites_from_peptide_index  # lazy: pulls in cvxpy

    result = df.copy()
    parts = result[index_col].astype(str).str.split("_")
    result["NumPhos"] = pd.to_numeric(parts.str[3], errors="coerce")
    result["LocalizedNumPhos"] = pd.to_numeric(parts.str[4], errors="coerce")
    result["PhosSites"] = result[index_col].map(phossites_from_peptide_index).fillna("0")
    return result


def mark_phosphosites(peptide_seq,
                      start,
                      phos_sites,
                      protein_seq,):
    """
    Write the localized phosphosites as lowercase residues into a peptide sequence.

    Each ";"-joined variant is placed on the protein: among its occurrences in the UniProt
    sequence, the one closest to `start` that contains every site with the right residue is
    used; `start` itself is always a candidate too (UniProt may hold another isoform), and
    the residue check decides. Variants that cannot
    carry every site are left out.

    Args:
        peptide_seq: unmodified peptide, possibly "VARIANT1;VARIANT2".
        start: 1-based protein position reported for the peptide.
        phos_sites: localized sites, e.g. "S565;T569".
        protein_seq: UniProt sequence of the protein, or None.

    Returns:
        The marked peptide ("VDEDsAEDtQSNDGK;..."), or None if no variant can carry the sites.
    """
    sites = [(r, int(p)) for r, p in re.findall(r"([STY])(\d+)", str(phos_sites))]
    if not sites or not isinstance(peptide_seq, str):
        return None
    marked = []
    for variant in peptide_seq.upper().split(";"):
        candidates = []
        if isinstance(protein_seq, str):
            hit = protein_seq.find(variant)
            while hit >= 0:
                candidates.append(hit + 1)
                hit = protein_seq.find(variant, hit + 1)
        if pd.notna(start) and int(start) not in candidates:
            candidates.append(int(start))  # fallback when UniProt has another isoform
        for pos0 in sorted(candidates, key=lambda c: abs(c - (start if pd.notna(start) else c))):
            offsets = [p - pos0 for _, p in sites]
            if all(0 <= o < len(variant) and variant[o] == r for (r, _), o in zip(sites, offsets)):
                chars = list(variant)
                for o in offsets:
                    chars[o] = chars[o].lower()
                marked.append("".join(chars))
                break
    return ";".join(marked) if marked else None


def rebuild_site_keys(df,
                      seq_lookup,
                      site_col="site",
                      index_col="peptide_index",
                      peptide_col="peptide_seq",
                      start_col="Start",
                      sites_col="PhosSites",
                      protein_col="protein_Id",):
    """
    Rebuild TMT-style `site` keys (`{peptide_index}~{marked peptide}`) for diaPASEF rows.

    The diaPASEF `site` cannot be deconvoluted as it is: in the artefact-corrected table the
    peptide after "~" is uppercase (no phospho marks), and in the uncorrected table it
    carries UniMod tags ("C(UniMod:4)") whose lowercase letters would be miscounted as
    phosphosites. The marked peptide is rebuilt with mark_phosphosites() from the localized
    positions in `peptide_index` and the UniProt sequence. The old key is kept in
    `site_original`; join back to the table on disk with `peptide_index`.

    Args:
        df: fully-localized diaPASEF dataframe with PhosSites (add_localization_from_index()).
        seq_lookup: {accession: sequence} from load_uniprot_sequences().
        site_col / index_col / peptide_col / start_col / sites_col / protein_col: column names.

    Returns:
        (rebuilt_df, failed_df): rows with a new key, and rows whose sites could not be
        placed on any peptide variant (their `site` is left as it was).
    """
    result = df.copy()
    result[f"{site_col}_original"] = result[site_col]
    marked = [mark_phosphosites(row[peptide_col],
                                row[start_col],
                                row[sites_col],
                                seq_lookup.get(row[protein_col]),)
              for _, row in result.iterrows()]
    marked = pd.Series(marked, index=result.index)
    ok = marked.notna()
    result.loc[ok, site_col] = result.loc[ok, index_col].astype(str) + "~" + marked[ok]
    return result[ok].copy(), result[~ok].copy()


def filter_fully_localized(df,
                           numphos_col="NumPhos",
                           localized_col="LocalizedNumPhos",):
    """
    Keep peptides whose every detected phosphorylation is localized.

    A row passes when `LocalizedNumPhos == NumPhos` and `NumPhos >= 1`, i.e. one detected
    and one localized, two and two, three and three, ...

    Args:
        df: TMT site-level dataframe.
        numphos_col: column with the number of detected phosphorylations.
        localized_col: column with the number of localized phosphorylations.

    Returns:
        Filtered copy of df.
    """
    mask = (df[localized_col] == df[numphos_col]) & (df[numphos_col] >= 1)
    return df[mask].copy()


# ---------------------------------------------------------------------------
# 2. Deconvolution
# ---------------------------------------------------------------------------
def _single_site_sequence(modified_seq,
                          site_rank,):
    """
    Rewrite a modified peptide so that only one of its phospho residues stays marked.

    Phospho residues are lowercase. The site to keep is given by its rank among the
    lowercase residues (0 = first), which works for every variant of a ";"-joined peptide
    string ("SASsPsPR;SASsPsPRR"), even when the variants start at different positions.

    Args:
        modified_seq: peptide with phospho residues in lowercase; may hold several
            ";"-joined variants.
        site_rank: 0-based rank of the phosphosite to keep, in sequence order.

    Returns:
        The peptide string in uppercase except the kept residue, lowercase in every variant.
    """
    variants = []
    for variant in modified_seq.split(";"):
        lower_idx = [i for i, ch in enumerate(variant) if ch.islower()]
        if site_rank >= len(lower_idx):
            raise ValueError(f"site rank {site_rank} not found in {modified_seq}")
        chars = list(variant.upper())
        chars[lower_idx[site_rank]] = chars[lower_idx[site_rank]].lower()
        variants.append("".join(chars))
    return ";".join(variants)


def deconvolute_multisite_rows(df,
                               suffix="_dec",
                               keep_parent_rows=False,
                               site_col="site",
                               sites_col="PhosSites",
                               numphos_col="NumPhos",
                               localized_col="LocalizedNumPhos",
                               start_col="Start",
                               unique_keys=True,):
    """
    Split every multiply-localized peptide into one row per phosphosite.

    Rows with a single localized site are kept as they are. A row with N localized sites
    (`PhosSites` = "S755;S758") becomes N rows. Each new row copies all values of its
    parent (abundances per timepoint and condition included) and gets:
      - `site`       : `{protein}_{startModSite}_{endModSite}_1_1_{R}{pos}~{seq}{suffix}`,
                       where only that residue is lowercase in `seq`
      - `PhosSites`  : the single site, e.g. "S755" (so `add_kinase_windows` can parse it)
      - `parent_site`: the original multi-site `site` key
      - `deconvoluted`: True
    `NumPhos` / `LocalizedNumPhos` keep the parent's values (they describe the measured
    peptide).

    The same residue can come out of several parents (e.g. S755 from the S755S758 and the
    S755S758S761 forms of one peptide), which gives identical keys with different
    abundances. With `unique_keys=True` those keys (and only those) get the parent's
    phosphosite pattern appended: `..._dec_S755S758` and `..._dec_S755S758S761`.

    Input rows that were not split get `parent_site = site`, `deconvoluted = False`.

    Args:
        df: fully-localized TMT dataframe (see filter_fully_localized()).
        suffix: string appended to the new site keys (default "_dec").
        keep_parent_rows: if True the original multi-site rows are kept besides their
            deconvoluted children (default False: they are replaced).
        site_col: composite site key column.
        sites_col: localized-site string column ("S755;S758").
        numphos_col: number of detected phosphorylations.
        localized_col: number of localized phosphorylations.
        start_col: kept for backwards compatibility; no longer used.
        unique_keys: if True (default), append the parent pattern to duplicated child keys.

    Returns:
        Expanded dataframe with a fresh RangeIndex.
    """
    multi_mask = df[localized_col] > 1
    single = df[~multi_mask].copy()
    single["parent_site"] = single[site_col]
    single["deconvoluted"] = False

    multi = df[multi_mask]
    new_rows = []
    for _, row in multi.iterrows():
        prefix, modified_seq = row[site_col].split("~", 1)
        protein, start_mod, end_mod = prefix.split("_")[:3]
        found = re.findall(r"([STY])(\d+)", str(row[sites_col]))
        found = sorted(found, key=lambda rp: int(rp[1]))
        for rank, (residue, position) in enumerate(found):
            child = row.copy()
            child_seq = _single_site_sequence(modified_seq,
                                              rank,)
            # Consistency check: the spacing between the localized positions must equal the
            # spacing between the lowercase residues in at least one variant. (`Start` is
            # not used: in 58 hme1_2 parents it is 1-5 residues off the peptide string.)
            spacing = [int(p) - int(found[0][1]) for _, p in found]
            if not any([i - lower[0] for i in lower] == spacing
                       for lower in ([j for j, ch in enumerate(v) if ch.islower()]
                                     for v in modified_seq.split(";"))):
                raise ValueError(f"{row[site_col]}: lowercase residues do not match {row[sites_col]}")
            child[site_col] = (f"{protein}_{start_mod}_{end_mod}_1_1_{residue}{position}"
                               f"~{child_seq}{suffix}")
            child[sites_col] = f"{residue}{position}"
            child["parent_site"] = row[site_col]
            child["deconvoluted"] = True
            new_rows.append(child)
    children = pd.DataFrame(new_rows, columns=single.columns)

    if unique_keys and len(children):
        dup_mask = children[site_col].duplicated(keep=False)
        parent_pattern = (children.loc[dup_mask, "parent_site"]
                          .str.split("~").str[0]
                          .str.split("_").str[-1])
        children.loc[dup_mask, site_col] = children.loc[dup_mask, site_col] + "_" + parent_pattern

    parts = [single, children]
    if keep_parent_rows:
        parents = multi.copy()
        parents["parent_site"] = parents[site_col]
        parents["deconvoluted"] = False
        parts.append(parents)
    return pd.concat(parts, ignore_index=True)


def deconvolution_summary(original,
                          expanded,
                          suffix="_dec",
                          site_col="site",
                          localized_col="LocalizedNumPhos",):
    """
    Count what the deconvolution did.

    Args:
        original: fully-localized dataframe before deconvolution.
        expanded: output of deconvolute_multisite_rows().
        suffix: suffix used for the deconvoluted keys.
        site_col: composite site key column.
        localized_col: number of localized phosphorylations.

    Returns:
        dict with: rows before / after, rows per localized count (1, 2, 3, ...),
        number of deconvoluted parent rows and child rows, children whose key without
        the suffix (and parent pattern) equals an existing single-site entry, and duplicated keys after
        expansion.
    """
    counts = original[localized_col].value_counts().sort_index()
    dec = expanded[expanded["deconvoluted"]]
    single_keys = set(original.loc[original[localized_col] == 1, site_col])
    # Strip the suffix and any appended parent pattern ("_dec" or "_dec_S755S758").
    stripped = dec[site_col].str.replace(rf"{re.escape(suffix)}(_[STY0-9]+)?$",
                                         "",
                                         regex=True,)
    summary = {"rows_before": len(original),
               "rows_after": len(expanded),
               "parent_rows_deconvoluted": int((original[localized_col] > 1).sum()),
               "new_dec_rows": len(dec),
               "dec_rows_matching_existing_single_site_entry": int(stripped.isin(single_keys).sum()),
               "duplicated_site_keys_after": int(expanded[site_col].duplicated().sum()),}
    for n_loc, n_rows in counts.items():
        summary[f"rows_with_{int(n_loc)}_localized"] = int(n_rows)
    return summary


# ---------------------------------------------------------------------------
# 3. Kinase matrix
# ---------------------------------------------------------------------------
def kinase_percentile_matrix(windows_df,
                             id_col="site",
                             seq_col="kinase_window",
                             residue_col="kinase_residue",):
    """
    Build a site x kinase matrix of kinase_library percentiles (S/T and Y kinomes).

    Every site is scored against both kinomes' column sets: S/T sites get their ser_thr
    percentiles and 0 for every tyrosine kinase; Y sites get their tyrosine percentiles
    and 0 for every ser_thr kinase. Values are percentiles (0-100) of the site's score
    against the reference phosphoproteome, the same measure as `predict_top_kinases()` —
    rows do not sum to 1.

    Args:
        windows_df: output of `add_kinase_windows()` (one 15-mer window per row).
        id_col: column used as the matrix index (default "site").
        seq_col: window column.
        residue_col: central-residue column (S/T/Y).

    Returns:
        (matrix, n_unscored):
            matrix — DataFrame indexed by `id_col`, columns = ser_thr kinases followed by
                tyrosine kinases. Sites kinase_library rejected are absent.
            n_unscored — number of rows that received no percentiles.
    """
    pps = kl.PhosphoProteomics(windows_df,
                               seq_col=seq_col,
                               pp=True,)
    st_kinases = kl.get_kinase_list("ser_thr")
    y_kinases = kl.get_kinase_list("tyrosine")

    blocks = {}
    for kin_type in ("ser_thr", "tyrosine",):
        perc = pps.percentile(kin_type=kin_type,
                              values_only=True,)
        if len(perc):
            blocks[kin_type] = perc[~perc.index.duplicated(keep="first")]

    rows = {}
    for orig_idx, substrate in pps.data["Sequence"].items():
        residue = windows_df.at[orig_idx, residue_col]
        kin_type = "tyrosine" if residue == "Y" else "ser_thr"
        block = blocks.get(kin_type)
        if block is None or substrate not in block.index:
            continue
        rows[orig_idx] = block.loc[substrate]

    matrix = pd.DataFrame.from_dict(rows, orient="index")
    matrix = matrix.reindex(columns=list(st_kinases) + list(y_kinases))
    # The other kinome is structurally 0 for every site; the own kinome must be complete.
    is_y = windows_df.loc[matrix.index, residue_col].eq("Y").values
    own_cols = np.where(is_y[:, None],
                        matrix.columns.isin(y_kinases)[None, :],
                        matrix.columns.isin(st_kinases)[None, :],)
    if matrix.where(own_cols).isna().where(own_cols, False).any().any():
        raise ValueError("Missing percentiles inside a site's own kinome.")
    matrix = matrix.fillna(0.0)
    matrix.index = windows_df.loc[matrix.index, id_col].values
    matrix.index.name = id_col
    n_unscored = len(windows_df) - len(matrix)
    return matrix, n_unscored


def unscorable_sites(df,
                     seq_lookup,
                     columns,
                     site_col="site",):
    """
    List the rows `add_kinase_windows()` cannot build a window for, and why.

    Mirrors the checks of `add_kinase_windows()` row by row, so the two always agree on
    which rows are dropped.

    Args:
        df: dataframe with one localized site per row (e.g. after deconvolute_multisite_rows()).
        seq_lookup: {accession: sequence} from load_uniprot_sequences().
        columns: column bundle from default_columns() (keys 'protein_id', 'position').
        site_col: composite site key column.

    Returns:
        DataFrame indexed like `df` (only the failing rows) with columns: site key,
        protein, localized site, `reason` (bad_or_multi_site / protein_not_found /
        position_out_of_range / residue_mismatch), `protein_length` from UniProt and
        `uniprot_residue` (the residue UniProt has at that position).
    """
    records = {}
    for idx, row in df.iterrows():
        parsed = parse_single_phosphosite(row[columns["position"]],)
        sequence = seq_lookup.get(row[columns["protein_id"]])
        reason, uni_residue = None, None
        if parsed is None:
            reason = "bad_or_multi_site"
        elif not isinstance(sequence, str):
            reason = "protein_not_found"
        elif parsed[1] > len(sequence):
            reason = "position_out_of_range"
        elif sequence[parsed[1] - 1] != parsed[0]:
            reason = "residue_mismatch"
            uni_residue = sequence[parsed[1] - 1]
        if reason is None:
            continue
        records[idx] = {site_col: row[site_col],
                        columns["protein_id"]: row[columns["protein_id"]],
                        columns["position"]: row[columns["position"]],
                        "reason": reason,
                        "uniprot_protein_length": len(sequence) if isinstance(sequence, str) else None,
                        "uniprot_residue": uni_residue,}
    return pd.DataFrame.from_dict(records, orient="index")
