# Dataset Documentation — NASA KC1

## Primary dataset (used by this project)

| Item | Value |
|---|---|
| File | `data/raw/kc1.csv` |
| Original filename | `kc1.csv` |
| Source (human-facing) | <https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository/blob/main/kc1.csv> |
| Direct download URL used | <https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/kc1.csv> |
| Repository README | <https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository#readme> |
| Original data origin | NASA PROMISE Software Engineering Repository, University of Ottawa |
| Official PROMISE reference | <http://promise.site.uottawa.ca/SERepository/datasets-page.html> |
| Download date | 2026-11-24 |
| HTTP status at download | 200 (`text/plain; charset=utf-8`) |
| File size | 153,640 bytes |
| SHA-256 | `bdc2221d5490243bd033baaf35a1a906a460cd88a54444dfe8be92aba430e798` |
| Raw row count | 2,109 data rows (+ 1 header row) |
| Raw column count | 22 (21 software metrics + 1 target) |
| Target column | `defects` |
| Raw target values | `false` (Non-Buggy), `true` (Buggy) |
| Target normalisation | `false` → 0 → **Non-Buggy**; `true` → 1 → **Buggy** |
| Raw class distribution | 1,783 Non-Buggy (84.54%) · 326 Buggy (15.46%) |

The original file is preserved byte-for-byte in `data/raw/kc1.csv`. All cleaning
happens in memory and the cleaned copy is written to `data/processed/`.

## Feature columns (21 metrics, in file order)

`loc`, `v(g)`, `ev(g)`, `iv(g)`, `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`,
`lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`, `uniq_Op`, `uniq_Opnd`,
`total_Op`, `total_Opnd`, `branchCount`.

Metric families: McCabe complexity (`v(g)`, `ev(g)`, `iv(g)`, `branchCount`),
Halstead complexity (`n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `uniq_Op`,
`uniq_Opnd`, `total_Op`, `total_Opnd`), and lines-of-code counts (`loc`,
`lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`).

**No row identifier is used as a predictive feature.** The first column `loc`
is the genuine "lines of code" metric, not an index. An automated check in
`src/data_loader.find_index_like_column` confirms there is no monotonically
increasing identifier column in this file.

## Alternative sources inspected (NOT mixed into the primary dataset)

These were checked only to understand version differences. No rows from them
were combined with the primary CSV.

| Source | Rows | Target values | Note |
|---|---|---|---|
| `klainfo/NASADefectDataset` — `OriginalData/MDP/KC1.arff` | 2,107 | 1,782 N / 325 Y | Different row count and column order |
| `klainfo/NASADefectDataset` — `CleanedData/MDP/D''/KC1.arff` | 1,162 | — | Aggressively cleaned; different version |
| OpenML dataset 1067 | — | — | Listed as an alternative in the project brief; not used |

Because the versions disagree, the project uses **only** the primary CSV and
does not perform any cross-version merging.

## Licence and acknowledgement

- The GitHub mirror repository does **not** contain an explicit `LICENSE` file.
- The mirror's README states the datasets were "obtained from the NASA promise
  dataset repository" and links to
  <http://promise.site.uottawa.ca/SERepository/datasets-page.html>.
- The PROMISE repository is a public research data repository maintained at the
  University of Ottawa. **No additional licence claim is made here.** If you
  publish or deploy this project, acknowledge both the NASA KC1 dataset and the
  PROMISE Software Engineering Repository and verify the current terms on the
  PROMISE website.

### Suggested acknowledgement text

> This work used the KC1 software defect dataset from the NASA data sets
> archive distributed through the PROMISE Software Engineering Repository,
> University of Ottawa. The CSV mirror by ApoorvaKrisna
> (<https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository>) was used
> for convenience.

## Known data-quality observations (documented, not silently changed)

- The first data row has small fractional values in metrics that are normally
  integers (e.g. `loc = 1.1`, `v(g) = 1.4`); it is the only row with a fractional
  `loc`. The second row is all `1`s. These are part of the downloaded source
  file and are **left unchanged** in `data/raw/`. They are inspected during EDA.
- **Heavy exact duplication:** the file contains 173 distinct duplicated row
  patterns accounting for **897 extra rows** (42.5% of all 2,109 rows). Some
  patterns repeat over 100 times. All 897 duplicates are removed **in memory**
  during preprocessing (first occurrence kept) so identical modules cannot
  leak across train/test splits. The exact count is recorded in
  `reports/evaluation/cleaning_report.json`. The raw file remains untouched.
  After deduplication, 1,212 unique modules remain: 315 Buggy (26.0%) and
  897 Non-Buggy (74.0%) — the duplication disproportionately affected the
  Non-Buggy class (886 of the 897 removed rows were Non-Buggy).
- **Why the duplicates exist (verified, not guessed):** a row-by-row numeric
  comparison with the `klainfo/NASADefectDataset` `OriginalData/MDP/KC1.arff`
  (2,107 rows, 1,782 N / 325 Y) shows that the ARFF source **already contains
  the same 897 extra duplicate rows**. The primary CSV contains exactly those
  2,107 ARFF records plus two additional rows: the fractional `loc = 1.1` row
  (Non-Buggy) and the all-ones row (Buggy). No rows were synthesised by this
  project; the two versions were compared but never mixed.
- **Conflicting labels after deduplication:** 20 pairs of rows (40 modules) have
  identical 21 metric values but opposite `defects` labels. These are kept as
  genuine historical records instead of being silently relabelled or removed;
  they are a documented source of label noise and help explain modest
  achievable recall on this dataset.
- No missing metric cells were observed in the raw file; nevertheless the
  sklearn pipeline includes median imputation (fit on training folds only) so
  uploaded prediction files with missing cells are handled safely.
