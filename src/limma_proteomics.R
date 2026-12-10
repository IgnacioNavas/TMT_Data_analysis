# ─────────────────────────────────────────────────────────────────────────────────────────
# limma helpers for the proteome (protein-level) diaPASEF dataset.
#
#   notebooks/01_preprocessing/limma_for_pvalues_proteomics.rmd
#
# One joint model over every run (group = cell line x timepoint), from which two families of
# contrasts are read:
#   1. each timepoint against the starve control of the SAME cell line
#   2. each mutant cell line against WT at the SAME timepoint
#
# Every function is prefixed `prot_`, so this file can be sourced next to limma_common.R
# without masking anything. It does not depend on limma_tmt.R or limma_diapasef.R.
#
# Requires: limma (called with the limma:: prefix), and add_test_columns() / sort_timepoints()
# from src/limma_common.R.
#
#   source(file.path(PROJECT_ROOT, "src", "r_utils.R"))
#   source(file.path(PROJECT_ROOT, "src", "limma_common.R"))
#   source(file.path(PROJECT_ROOT, "src", "limma_proteomics.R"))
# ─────────────────────────────────────────────────────────────────────────────────────────


prot_read_dataset <- function(file_path,
                              key = "protein_name") {
  # Read the transformed proteome table, keeping the column names exactly as on disk.
  #
  # Args:
  #   file_path: path of the transformed .tsv written by Proteomics.ipynb.
  #   key: name of the identifier column; must be present, non-missing and unique.
  #
  # Returns:
  #   data.frame with the original column names (check.names = FALSE).

  df <- read.delim(file_path,
                   check.names = FALSE,
                   stringsAsFactors = FALSE,
                   na.strings = c("NA", "NaN", ""))
  if (!key %in% colnames(df)) {
    stop("prot_read_dataset: key column '", key, "' not found in ", file_path)
  }
  if (anyNA(df[[key]]) || anyDuplicated(df[[key]]) > 0) {
    stop("prot_read_dataset: key column '", key, "' has missing or duplicated values.")
  }
  df
}


prot_parse_abs_columns <- function(column_names,
                                   cell_lines,
                                   condition = "EGF",
                                   data_type = "log2:abs") {
  # Find the replicate columns of one data type and split their names into fields.
  #
  # Column names follow {CellLine}_{DataType}_{Treatment}_{TimePoint}_{Replicate}. The cell
  # line is matched on the exact first field, so 'BRAFS151A1' never matches 'BRAFS151A2'.
  #
  # Args:
  #   column_names: character vector of all column names of the table.
  #   cell_lines: cell lines to keep, in the order they should appear.
  #   condition: treatment field to keep, default "EGF".
  #   data_type: data type field to keep, default "log2:abs".
  #
  # Returns:
  #   data.frame with one row per run: column, cell_line, timepoint, replicate and group
  #   ("{cell_line}.{timepoint}"), ordered by cell line, timepoint and replicate.

  fields <- strsplit(column_names, "_", fixed = TRUE)
  keep   <- vapply(fields,
                   function(parts) {
                     length(parts) == 5 && parts[1] %in% cell_lines &&
                       parts[2] == data_type && parts[3] == condition
                   },
                   logical(1))
  if (!any(keep)) {
    stop("prot_parse_abs_columns: no '", data_type, "' replicate columns found for condition '",
         condition, "'.")
  }

  samples <- data.frame(column    = column_names[keep],
                        cell_line = vapply(fields[keep], `[`, character(1), 1),
                        timepoint = vapply(fields[keep], `[`, character(1), 4),
                        replicate = vapply(fields[keep], `[`, character(1), 5),
                        stringsAsFactors = FALSE)
  samples$group <- paste(samples$cell_line, samples$timepoint, sep = ".")

  timepoint_order <- sort_timepoints(unique(samples$timepoint))
  samples <- samples[order(match(samples$cell_line, cell_lines),
                           match(samples$timepoint, timepoint_order),
                           samples$replicate), ]
  rownames(samples) <- NULL
  samples
}


prot_normalize_matrix <- function(M,
                                  method = "median") {
  # Apply between-run normalisation to the log2 intensity matrix.
  #
  # "median" centres every run on the median of the proteins quantified in ALL runs. The
  # complete-case set is essential here: runs differ in depth by more than 20x in missing
  # values, and a shallow run loses its low-abundance proteins first, so its all-protein
  # median is high for a reason that has nothing to do with loading.
  #
  # Args:
  #   M: numeric matrix, proteins in rows and runs in columns, on the log2 scale.
  #   method: "none" (unchanged), "median" (complete-case median centring), "cyclicloess"
  #     (limma::normalizeCyclicLoess, method "fast": every run is loess-fitted against the
  #     average run, which removes an abundance-dependent distortion that a single offset
  #     per run cannot) or "quantile" (limma::normalizeBetweenArrays).
  #
  # Returns:
  #   The normalised matrix, same dimensions and dimnames as the input.

  if (method == "none") {
    return(M)
  }
  if (method == "median") {
    complete <- stats::complete.cases(M)
    if (sum(complete) < 100) {
      stop("prot_normalize_matrix: only ", sum(complete),
           " proteins are quantified in every run — too few for median centring.")
    }
    run_medians <- apply(M[complete, , drop = FALSE], 2, stats::median)
    return(sweep(M, 2, run_medians - mean(run_medians)))
  }
  if (method == "cyclicloess") {
    return(limma::normalizeCyclicLoess(M, method = "fast"))
  }
  if (method == "quantile") {
    return(limma::normalizeBetweenArrays(M, method = "quantile"))
  }
  stop("prot_normalize_matrix: unknown method '", method, "'.")
}


prot_run_summary <- function(M,
                             samples) {
  # Summarise every run: missing values and its median over the complete-case proteins.
  #
  # Args:
  #   M: numeric log2 matrix, proteins in rows and runs in columns.
  #   samples: run table returned by prot_parse_abs_columns().
  #
  # Returns:
  #   data.frame with one row per run: column, group, n_missing and complete_median (the
  #   median over proteins quantified in all runs, relative to the mean of those medians).

  complete    <- stats::complete.cases(M)
  run_medians <- apply(M[complete, , drop = FALSE], 2, stats::median)
  data.frame(column          = samples$column,
             group           = samples$group,
             n_missing       = colSums(is.na(M)),
             complete_median = round(run_medians - mean(run_medians), 3),
             row.names       = NULL,
             stringsAsFactors = FALSE)
}


prot_group_counts <- function(M,
                              samples) {
  # Count, per protein, the runs of every group in which it was quantified.
  #
  # Args:
  #   M: numeric log2 matrix, proteins in rows and runs in columns (same order as `samples`).
  #   samples: run table returned by prot_parse_abs_columns().
  #
  # Returns:
  #   Integer matrix, proteins in rows and groups in columns.

  groups <- unique(samples$group)
  counts <- vapply(groups,
                   function(group) {
                     rowSums(!is.na(M[, samples$group == group, drop = FALSE]))
                   },
                   numeric(nrow(M)))
  colnames(counts) <- groups
  counts
}


prot_fit_groups <- function(M,
                            samples) {
  # Fit the joint group-means model `~ 0 + group` over every run.
  #
  # group = cell line x timepoint, so each coefficient is the mean log2 intensity of one
  # group and the residual variance of a protein is pooled over all groups. A group in
  # which a protein was never quantified gives an NA coefficient for that protein.
  #
  # Args:
  #   M: numeric log2 matrix, proteins in rows and runs in columns (same order as `samples`).
  #   samples: run table returned by prot_parse_abs_columns().
  #
  # Returns:
  #   limma MArrayLM fit whose coefficients are named after the groups.

  group  <- factor(samples$group, levels = unique(samples$group))
  design <- stats::model.matrix(~ 0 + group)
  colnames(design) <- levels(group)
  limma::lmFit(M, design)
}


prot_contrast_spec <- function(samples,
                               cell_lines,
                               control = "starve",
                               reference_line = "WT",
                               omnibus_exclude = c("full")) {
  # List every contrast of the two families as "plus group minus minus group".
  #
  # Family "vs_control": every non-control timepoint of a cell line against the control of
  # the same cell line. Family "vs_reference": every timepoint of a non-reference cell line
  # against the same timepoint of the reference cell line.
  #
  # Args:
  #   samples: run table returned by prot_parse_abs_columns().
  #   cell_lines: cell lines in output order.
  #   control: control timepoint of the first family, default "starve".
  #   reference_line: reference cell line of the second family, default "WT".
  #   omnibus_exclude: timepoints left out of the vs-control omnibus F (default "full": a
  #     media control, not a stimulation timepoint). The vs-reference omnibus uses them all.
  #
  # Returns:
  #   data.frame with one row per contrast: family, cell_line, timepoint, plus, minus and
  #   in_omnibus (whether the contrast enters its family's per-cell-line omnibus F).

  timepoints <- sort_timepoints(unique(samples$timepoint))
  groups     <- unique(samples$group)
  rows       <- list()

  for (cell_line in cell_lines) {
    for (timepoint in setdiff(timepoints, control)) {
      rows[[length(rows) + 1]] <- data.frame(family     = "vs_control",
                                             cell_line  = cell_line,
                                             timepoint  = timepoint,
                                             plus       = paste(cell_line, timepoint, sep = "."),
                                             minus      = paste(cell_line, control, sep = "."),
                                             in_omnibus = !timepoint %in% omnibus_exclude,
                                             stringsAsFactors = FALSE)
    }
  }
  for (cell_line in setdiff(cell_lines, reference_line)) {
    for (timepoint in timepoints) {
      rows[[length(rows) + 1]] <- data.frame(family     = "vs_reference",
                                             cell_line  = cell_line,
                                             timepoint  = timepoint,
                                             plus       = paste(cell_line, timepoint, sep = "."),
                                             minus      = paste(reference_line, timepoint, sep = "."),
                                             in_omnibus = TRUE,
                                             stringsAsFactors = FALSE)
    }
  }

  spec <- do.call(rbind, rows)
  spec <- spec[spec$plus %in% groups & spec$minus %in% groups, ]
  rownames(spec) <- NULL
  spec
}


prot_contrast_matrix <- function(spec,
                                 groups) {
  # Turn a contrast specification into a numeric contrast matrix.
  #
  # Built by hand rather than with makeContrasts() so group names need not be syntactic R
  # names ("WT.15" is fine).
  #
  # Args:
  #   spec: rows of the data.frame returned by prot_contrast_spec().
  #   groups: coefficient names of the fit, in order.
  #
  # Returns:
  #   Matrix with one row per group and one column per contrast (+1 plus, -1 minus).

  contrast_matrix <- matrix(0,
                            nrow = length(groups),
                            ncol = nrow(spec),
                            dimnames = list(groups, paste(spec$plus, spec$minus, sep = "-")))
  for (index in seq_len(nrow(spec))) {
    contrast_matrix[spec$plus[index], index]  <- 1
    contrast_matrix[spec$minus[index], index] <- -1
  }
  contrast_matrix
}


prot_moderate <- function(fit,
                          spec,
                          trend = TRUE,
                          robust = TRUE) {
  # Apply a set of contrasts to the group-means fit and moderate the variances.
  #
  # Args:
  #   fit: MArrayLM returned by prot_fit_groups().
  #   spec: rows of the data.frame returned by prot_contrast_spec().
  #   trend: eBayes `trend` — let the prior variance depend on mean intensity (limma-trend).
  #   robust: eBayes `robust` — protect the prior against outlier variances.
  #
  # Returns:
  #   MArrayLM after contrasts.fit() and eBayes(), one coefficient per row of `spec`.

  contrast_matrix <- prot_contrast_matrix(spec,
                                          colnames(fit$coefficients))
  fit2 <- limma::contrasts.fit(fit, contrast_matrix)
  limma::eBayes(fit2,
                trend = trend,
                robust = robust)
}


prot_column_names <- function(cell_line,
                              family,
                              condition,
                              label) {
  # Build the output column names of one test.
  #
  # The vs-control family keeps the project's limma names (limmaFC / pvalue / FDR /
  # adjustedFDR, Fpvalue / FFDR / adjustedFFDR). The vs-reference family appends "vsWT" to
  # the quantity, so the two families can never be confused or selected together.
  #
  # Args:
  #   cell_line: cell line prefix of the column.
  #   family: "vs_control" or "vs_reference".
  #   condition: treatment field, e.g. "EGF".
  #   label: timepoint label, or "omnibus" for the F-test.
  #
  # Returns:
  #   Named list: fc (NULL for the omnibus), pvalue, fdr, adjustedfdr.

  tag     <- if (family == "vs_reference") "vsWT" else ""
  omnibus <- identical(label, "omnibus")
  stem    <- function(quantity) {
    paste0(cell_line, "_log2:", quantity, tag, "_", condition, "_", label)
  }
  list(fc          = if (omnibus) NULL else stem("limmaFC"),
       pvalue      = stem(if (omnibus) "Fpvalue" else "pvalue"),
       fdr         = stem(if (omnibus) "FFDR" else "FDR"),
       adjustedfdr = stem(if (omnibus) "adjustedFFDR" else "adjustedFDR"))
}


prot_run_limma <- function(df,
                           cell_lines,
                           key = "protein_name",
                           condition = "EGF",
                           control = "starve",
                           reference_line = "WT",
                           normalize = "cyclicloess",
                           exclude_runs = character(0),
                           max_run_missing = Inf,
                           min_obs = 2,
                           trend = TRUE,
                           robust = TRUE,
                           omnibus_exclude = c("full")) {
  # Run the joint limma analysis and assemble the statistics table.
  #
  # One model `~ 0 + group` (group = cell line x timepoint) is fitted to all runs. For every
  # contrast a protein is tested only if BOTH groups of the contrast have at least `min_obs`
  # quantified runs; otherwise its statistics are NA ("not tested"). BH-FDR is applied within
  # each contrast over the tested proteins. The omnibus F of a cell line is NA unless every
  # contrast entering it was tested.
  #
  # Args:
  #   df: transformed table returned by prot_read_dataset().
  #   cell_lines: cell lines to analyse, in output order; must include `reference_line`.
  #   key: identifier column, default "protein_name".
  #   condition: treatment field of the columns, default "EGF".
  #   control: control timepoint for the vs-control family, default "starve".
  #   reference_line: reference cell line for the vs-reference family, default "WT".
  #   normalize: "none", "median" (complete-case), "cyclicloess" or "quantile"; see
  #     prot_normalize_matrix().
  #   exclude_runs: log2:abs column names of runs to leave out of the model.
  #   max_run_missing: runs with more missing proteins than this are left out as well
  #     (Inf keeps every run). A group left with fewer than `min_obs` runs is not tested.
  #   min_obs: minimum quantified runs required in each of the two groups of a contrast.
  #   trend, robust: passed to limma::eBayes().
  #   omnibus_exclude: timepoints left out of the vs-control omnibus F.
  #
  # Returns:
  #   List with `results` (data.frame keyed by `key`, one block of columns per test),
  #   `summary` (one row per test: tested / FDR < 0.05 / |FC| >= 1 counts), `samples` (the
  #   table of the runs that were fitted), `excluded` (names of the runs left out),
  #   `runs_before` / `runs_after` (prot_run_summary() around the normalisation) and `matrix`
  #   (the normalised log2 matrix that was fitted).

  samples <- prot_parse_abs_columns(colnames(df),
                                    cell_lines = cell_lines,
                                    condition = condition)
  M <- as.matrix(df[, samples$column])
  rownames(M) <- df[[key]]

  unknown <- setdiff(exclude_runs, samples$column)
  if (length(unknown) > 0) {
    stop("prot_run_limma: exclude_runs not found: ", paste(unknown, collapse = ", "))
  }
  dropped  <- samples$column %in% exclude_runs | colSums(is.na(M)) > max_run_missing
  excluded <- samples$column[dropped]
  samples  <- samples[!dropped, ]
  rownames(samples) <- NULL
  M        <- M[, !dropped, drop = FALSE]
  if (any(M == 0, na.rm = TRUE)) {
    stop("prot_run_limma: the log2 matrix contains exact zeros — missing values must be NA.")
  }

  runs_before <- prot_run_summary(M, samples)
  M           <- prot_normalize_matrix(M, method = normalize)
  runs_after  <- prot_run_summary(M, samples)

  counts <- prot_group_counts(M, samples)
  spec   <- prot_contrast_spec(samples,
                               cell_lines = cell_lines,
                               control = control,
                               reference_line = reference_line,
                               omnibus_exclude = omnibus_exclude)

  # A protein with no residual degree of freedom has no variance estimate of its own and
  # cannot be fitted; it is left out of the fit and comes back NA in every column.
  fittable <- rowSums(!is.na(M)) - rowSums(counts > 0) >= 1
  expand   <- function(values) {
    full <- rep(NA_real_, nrow(M))
    full[fittable] <- values
    full
  }
  fit <- muffle_warnings(prot_fit_groups(M[fittable, , drop = FALSE], samples),
                         label = "lmFit")

  fit2    <- prot_moderate(fit,
                           spec,
                           trend = trend,
                           robust = robust)
  tested  <- counts[, spec$plus, drop = FALSE] >= min_obs &
             counts[, spec$minus, drop = FALSE] >= min_obs
  results <- data.frame(df[[key]], stringsAsFactors = FALSE)
  colnames(results) <- key
  summary_rows <- list()

  for (index in seq_len(nrow(spec))) {
    names_i  <- prot_column_names(spec$cell_line[index],
                                  spec$family[index],
                                  condition,
                                  spec$timepoint[index])
    p_all    <- expand(fit2$p.value[, index])
    usable   <- tested[, index] & !is.na(p_all)
    log_fc   <- ifelse(usable, expand(fit2$coefficients[, index]), NA_real_)
    p_values <- ifelse(usable, p_all, NA_real_)

    results[[names_i$fc]] <- log_fc
    results <- add_test_columns(results,
                                p_values,
                                names_i)
    fdr <- results[[names_i$fdr]]
    summary_rows[[length(summary_rows) + 1]] <- data.frame(
      family    = spec$family[index],
      cell_line = spec$cell_line[index],
      test      = spec$timepoint[index],
      n_tested  = sum(usable),
      n_fdr05   = sum(fdr < 0.05, na.rm = TRUE),
      n_fdr05_fc1 = sum(fdr < 0.05 & abs(log_fc) >= 1, na.rm = TRUE),
      stringsAsFactors = FALSE)
  }

  # omnibus F per family x cell line, over the contrasts flagged in_omnibus
  for (family in unique(spec$family)) {
    for (cell_line in unique(spec$cell_line[spec$family == family])) {
      rows <- which(spec$family == family & spec$cell_line == cell_line & spec$in_omnibus)
      if (length(rows) == 0) next
      fit_f   <- prot_moderate(fit,
                               spec[rows, , drop = FALSE],
                               trend = trend,
                               robust = robust)
      f_all   <- expand(fit_f$F.p.value)
      usable  <- rowSums(!tested[, rows, drop = FALSE]) == 0 & !is.na(f_all)
      names_f <- prot_column_names(cell_line,
                                   family,
                                   condition,
                                   "omnibus")
      results <- add_test_columns(results,
                                  ifelse(usable, f_all, NA_real_),
                                  names_f)
      summary_rows[[length(summary_rows) + 1]] <- data.frame(
        family    = family,
        cell_line = cell_line,
        test      = "omnibus",
        n_tested  = sum(usable),
        n_fdr05   = sum(results[[names_f$fdr]] < 0.05, na.rm = TRUE),
        n_fdr05_fc1 = NA_integer_,
        stringsAsFactors = FALSE)
    }
  }

  list(results     = results,
       summary     = do.call(rbind, summary_rows),
       samples     = samples,
       excluded    = excluded,
       runs_before = runs_before,
       runs_after  = runs_after,
       matrix      = M)
}
