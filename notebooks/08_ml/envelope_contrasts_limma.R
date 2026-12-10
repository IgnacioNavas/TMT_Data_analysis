#!/usr/bin/env Rscript
# Envelope contrasts for step 1.1 of the condition-prediction work (hme1_2, WT).
#
# Is the co-stimulation response above / below BOTH single stimuli at time t? That is a comparison
# between conditions measured in the SAME plex, so the starve channel cancels and the shared-starve
# noise of step 1 cannot enter. The model is the project's TMT model, unchanged:
#   log2:abs ~ 0 + group + plex,  eBayes(trend = TRUE, robust = TRUE)
# fitted exactly as in limma_for_pvalues.rmd (NORMALIZE = "none", MIN_PLEX = 2, controls
# de-duplicated per plex). run_limma_dataset() only builds contrasts against starve, so the design
# is rebuilt here from the same helpers and the 10 condition-vs-condition contrasts are made with
# makeContrasts:
#   EGFnINS_t - EGF_t   and   EGFnINS_t - INS_t,   t in {2, 5, 10, 15, 90}
#
# Output, one row per tested site: per contrast logFC, t, df.total, SE (= sqrt(s2.post) *
# stdev.unscaled), the per-plex differences (EGFnINS - other, same plex) and the number of plexes
# where both were observed.
#
# Run (from the repo root):
#   Rscript notebooks/08_ml/envelope_contrasts_limma.R [input.tsv] [output.tsv]
# Defaults: the step-1 input table, and
#   notebooks/08_ml/Results/{YYYYMMDD}_condition_prediction_1_1_files/
#       {YYYYMMDD}_condition_prediction_1_1_envelope_contrasts_limma.tsv
# An existing output file is never overwritten.

suppressPackageStartupMessages({library(limma)})

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
         grep("--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
if (!dir.exists(file.path(ROOT, "src"))) ROOT <- normalizePath(".")
source(file.path(ROOT, "src", "r_utils.R"))
source(file.path(ROOT, "src", "limma_common.R"))
source(file.path(ROOT, "src", "limma_tmt.R"))
options(tmt.verbose = 1)

args <- commandArgs(trailingOnly = TRUE)
RUN_DATE   <- format(Sys.Date(), "%Y%m%d")
INPUT_FILE <- if (length(args) >= 1) args[1] else
  file.path(ROOT, "Experiment/hme1_2/Data/Processed/20261009_hTERT_HEM1_2_not_corrected_complete_signor.tsv")
OUT_FILE   <- if (length(args) >= 2) args[2] else
  file.path(ROOT, "notebooks/08_ml/Results", paste0(RUN_DATE, "_condition_prediction_1_1_files"),
            paste0(RUN_DATE, "_condition_prediction_1_1_envelope_contrasts_limma.tsv"))
CELL_LINE  <- "WT"
CONDITIONS <- c("EGF", "INS", "EGFnINS")      # EGF first: its control copies are kept
TARGET     <- "EGFnINS"
OTHERS     <- c("EGF", "INS")
CONTROL    <- "starve"
MIN_PLEX   <- 2                               # as limma_for_pvalues.rmd
NORMALIZE  <- "none"                          # as limma_for_pvalues.rmd

cat("input :", INPUT_FILE, "\noutput:", OUT_FILE, "\n")
stopifnot(file.exists(INPUT_FILE))
if (file.exists(OUT_FILE)) stop("Refusing to overwrite ", OUT_FILE)
dir.create(dirname(OUT_FILE), recursive = TRUE, showWarnings = FALSE)

df <- read_dataset(INPUT_FILE, "hme1_2")
stopifnot(!anyDuplicated(df$site))

# --- design: identical construction to run_limma_dataset() -------------------------------
column_info <- parse_abs_columns(colnames(df), CELL_LINE, CONDITIONS)
samples <- deduplicate_controls(df, column_info, CONDITIONS)
timepoints <- sort_timepoints(unique(column_info$timepoint))
stim <- setdiff(timepoints, c("full", "starve"))
group_levels <- c(CONTROL, setdiff(c("full", "starve"), CONTROL),
                  unlist(lapply(CONDITIONS, function(condition) paste(condition, stim, sep = "_"))))
group_levels <- group_levels[group_levels %in% samples$group]
samples$group <- factor(samples$group, levels = group_levels)
samples$plex  <- factor(samples$plex)

tested <- df[["n:reps"]] >= MIN_PLEX
tested[is.na(tested)] <- FALSE
M <- as.matrix(df[tested, samples$column, drop = FALSE])
rownames(M) <- df$site[tested]
storage.mode(M) <- "double"
M <- normalize_matrix(M, NORMALIZE)
cat("matrix:", nrow(M), "sites x", ncol(M), "samples\n")

design <- model.matrix(~ 0 + group + plex, data = samples)
colnames(design) <- make.names(colnames(design))
stopifnot(qr(design)$rank == ncol(design))
fit <- stage("lmFit", muffle_warnings(lmFit(M, design), "lmFit"))

# --- the 10 envelope contrasts -----------------------------------------------------------
labels <- character(0)
expressions <- character(0)
for (t in stim) {
  for (other in OTHERS) {
    labels <- c(labels, paste0(TARGET, "_vs_", other, "_", t))
    expressions <- c(expressions, paste0("group", TARGET, "_", t, " - group", other, "_", t))
  }
}
contrast_matrix <- makeContrasts(contrasts = expressions, levels = design)
colnames(contrast_matrix) <- labels
fit_c <- stage("contrasts + eBayes",
               muffle_warnings(eBayes(contrasts.fit(fit, contrast_matrix),
                                      trend = TRUE,
                                      robust = TRUE),
                               "envelope contrasts"))

# --- assemble ----------------------------------------------------------------------------
plexes <- levels(samples$plex)
out <- data.frame(site = rownames(M), stringsAsFactors = FALSE)
for (label in labels) {
  parts <- strsplit(label, "_")[[1]]                # EGFnINS vs OTHER t
  other <- parts[3]
  t <- parts[4]
  se <- sqrt(fit_c$s2.post) * fit_c$stdev.unscaled[, label]
  out[[paste0(label, "_logFC")]] <- fit_c$coefficients[, label]
  out[[paste0(label, "_t")]]     <- fit_c$t[, label]
  out[[paste0(label, "_df")]]    <- fit_c$df.total
  out[[paste0(label, "_SE")]]    <- se
  n_obs <- rep(0L, nrow(M))
  for (plex in plexes) {
    target_col <- paste0(CELL_LINE, "_log2:abs_", TARGET, "_", t, "_", plex)
    other_col  <- paste0(CELL_LINE, "_log2:abs_", other, "_", t, "_", plex)
    diff <- M[, target_col] - M[, other_col]
    out[[paste0(label, "_plex_", plex)]] <- diff
    n_obs <- n_obs + as.integer(!is.na(diff))
  }
  out[[paste0(label, "_nplex")]] <- n_obs
}

# sanity: with complete plexes the contrast equals the mean of the per-plex differences
plex_cols <- grep(paste0("^", labels[1], "_plex_"), colnames(out), value = TRUE)
complete <- out[[paste0(labels[1], "_nplex")]] == length(plexes)
gap <- max(abs(out[complete, paste0(labels[1], "_logFC")] -
               rowMeans(out[complete, plex_cols])), na.rm = TRUE)
cat(sprintf("check: |limma logFC - mean per-plex difference| on complete sites, max %.2e\n", gap))
stopifnot(gap < 1e-8)

write.table(out, OUT_FILE, sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
cat("wrote", OUT_FILE, "-", nrow(out), "sites x", ncol(out), "columns\n")
