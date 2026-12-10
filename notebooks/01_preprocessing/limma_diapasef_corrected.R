#!/usr/bin/env Rscript
# limma on the artefact-corrected hme1_diaPASEF table.
#
# Same statistics as limma_for_pvalues_diapasef.rmd, with two differences:
#   1. the input is notebooks/01_preprocessing/Data_corrected/..._artefact_corrected_transformed.tsv
#      rather than the delivered table, so the fit matches the data every downstream notebook now
#      reads. Because limma is run ON that table, its `site` key is that table's own key and the
#      merge cannot silently fail the way it did in
#      20260824_..._batchCorrected_transformed_limma_phPlus.tsv (100% NA statistics columns).
#   2. it produces THREE families of omnibus F, not one:
#        {cell_line}_..._omnibus   per cell line   — does this site respond in THIS line?
#        ANYLINE_..._omnibus       joint model     — does it respond in ANY line? (one fit,
#                                                    all 216 runs, group = line x timepoint)
#        ANYLINEC_..._omnibus      combined        — the same question via Sidak-combined
#                                                    per-line p-values, which keeps sites the
#                                                    joint fit must drop for missingness.
#
# Run: Rscript notebooks/01_preprocessing/limma_diapasef_corrected.R

suppressPackageStartupMessages({library(limma)})

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
         grep("--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
if (!dir.exists(file.path(ROOT, "src"))) ROOT <- normalizePath(".")
source(file.path(ROOT, "src", "r_utils.R"))
source(file.path(ROOT, "src", "limma_common.R"))
source(file.path(ROOT, "src", "limma_diapasef.R"))

options(tmt.verbose = 1)

# LIMMA_INPUT / LIMMA_OUTPUT (environment variables, file names inside Data_corrected/) override
# the defaults, e.g. for the 2026-10-20 re-fit without the BRAFS151A1 2-min r3 run:
#   LIMMA_INPUT=20261020_diaPASEF_artefact_corrected_dropBRAFS151A1_2r3_abs.tsv \
#   LIMMA_OUTPUT=20261020_diaPASEF_corrected_dropBRAFS151A1_2r3_limma_pvalues.tsv \
#   Rscript notebooks/01_preprocessing/limma_diapasef_corrected.R
INPUT_FILE  <- file.path(ROOT, "notebooks/01_preprocessing/Data_corrected",
                         Sys.getenv("LIMMA_INPUT", "20260919_diaPASEF_artefact_corrected_transformed.tsv"))
OUT_FILE    <- file.path(ROOT, "notebooks/01_preprocessing/Data_corrected",
                         Sys.getenv("LIMMA_OUTPUT", "20260920_diaPASEF_corrected_limma_pvalues.tsv"))
CELL_LINES  <- c("WT", "EGFRT693A", "BRAFS151A1", "SOS1S1178A",
                 "SHOC2T71A", "BRAFS151A2", "GAB1Y259A", "RPS6KA3S375A")
CONDITIONS  <- c("EGF")
CONTROL     <- "starve"
NORMALIZE   <- "none"
BLOCK_ON_REPLICATE <- FALSE
MIN_RESIDUAL_DF <- 2
MIN_CONTROL_OBS <- 2
MAX_SITES   <- Inf

cat("input :", INPUT_FILE, "\noutput:", OUT_FILE, "\n")
stopifnot(file.exists(INPUT_FILE))

df <- read_dataset(INPUT_FILE, dataset_name = "hme1_diaPASEF_corrected", cell_lines = CELL_LINES)
cat("dataset:", nrow(df), "sites\n")

# --- 1. per cell line ---------------------------------------------------------------------
per_line <- list()
for (cell_line in CELL_LINES) {
  per_line[[cell_line]] <- run_limma_cell_line(df,
                                               cell_line       = cell_line,
                                               conditions      = CONDITIONS,
                                               control         = CONTROL,
                                               min_residual_df = MIN_RESIDUAL_DF,
                                               min_control_obs = MIN_CONTROL_OBS,
                                               normalize       = NORMALIZE,
                                               block_on_replicate = BLOCK_ON_REPLICATE,
                                               max_sites       = MAX_SITES)
}
per_line <- Filter(Negate(is.null), per_line)

merged <- data.frame(site = df$site, stringsAsFactors = FALSE)
for (result in per_line) merged <- merge(merged, result, by = "site", all.x = TRUE, sort = FALSE)

# --- 2. joint fit across all cell lines ---------------------------------------------------
joint <- run_limma_all_cell_lines(df,
                                  cell_lines      = CELL_LINES,
                                  conditions      = CONDITIONS,
                                  control         = CONTROL,
                                  min_residual_df = MIN_RESIDUAL_DF,
                                  min_control_obs = MIN_CONTROL_OBS,
                                  normalize       = NORMALIZE,
                                  label           = "ANYLINE",
                                  max_sites       = MAX_SITES)
if (!is.null(joint)) merged <- merge(merged, joint, by = "site", all.x = TRUE, sort = FALSE)

# --- 3. combined across cell lines --------------------------------------------------------
cat("\n===== combined cross-cell-line omnibus =====\n")
merged <- add_any_cell_line_omnibus(merged, CELL_LINES, CONDITIONS, label = "ANYLINEC")

# keep peptide_index so downstream merges can use a key that cannot drift
if ("peptide_index" %in% colnames(df)) {
  merged <- merge(data.frame(site = df$site, peptide_index = df$peptide_index,
                             stringsAsFactors = FALSE),
                  merged, by = "site", all.y = TRUE, sort = FALSE)
}

# --- 4. NA audit --------------------------------------------------------------------------
cat("\n===== NA audit: fraction of sites with a usable value =====\n")
audit <- function(pattern) {
  columns <- grep(pattern, colnames(merged), value = TRUE)
  for (column in columns) {
    values <- merged[[column]]
    cat(sprintf("  %-46s non-NA %6d / %6d (%5.1f%%)  sig<0.05 %6d\n",
                column, sum(!is.na(values)), nrow(merged),
                100 * mean(!is.na(values)), sum(values < 0.05, na.rm = TRUE)))
  }
}
audit("_log2:FFDR_.*_omnibus$")
stopifnot(any(!is.na(merged[["WT_log2:FFDR_EGF_omnibus"]])))

write.table(merged, OUT_FILE, sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
cat("\nwrote", OUT_FILE, "-", nrow(merged), "rows x", ncol(merged), "columns\n")
