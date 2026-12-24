# Zenodo record: what to enter in the upload form

Create the record by hand at <https://zenodo.org/uploads/new>, not through the GitHub integration, so that
code, data and results go into one record.

## Files

Upload the contents of `$WORK/zenodo` written by `export_zenodo.py`:
`homoglyph-embedding-reruns-v1.0.zip`, `datasets-v1.0.zip`, `results-v1.0.zip`, `scores-v1.0.zip` (optional),
`itau-model-code-4f93925.zip` (the paper's model code, included with Seton Liu's permission),
`README.md`, `NOTICE.md`, `LICENSES/AGPL-3.0.txt`, `LICENSES/MIT.txt`, `SHA256SUMS.txt`.

## Basic information

- **Digital Object Identifier:** "No" (let Zenodo assign one), then press **Get a DOI now!** to reserve
  it before publishing. Put the reserved DOI in the manuscript.
- **Resource type:** Dataset. Zenodo allows one type, and Dataset suits a record with data and code.
  Software is the alternative.
- **Title:** Code and data for: Embedding Models for Fine-Grained Visual Homoglyph Detection
- **Publication date:** the day of publishing.
- **Creators** (type: Personal; role not required for creators):

| Name | ORCID | Affiliation |
|---|---|---|
| Liu, Seton | 0000-0002-8452-1131 | Massachusetts Institute of Technology |
| Boriel, Hailey | 0000-0003-2014-002X | Massachusetts Institute of Technology |
| Xin, Valerie | 0009-0000-7658-870X | Massachusetts Institute of Technology |
| Palacios, Rafael | 0000-0002-8963-5074 | Massachusetts Institute of Technology; Universidad Pontificia Comillas |
| Wanderley, Miguel Domingos de Santana | 0009-0003-0039-9875 | Instituto de Ciência e Tecnologia Itaú (ICTi) |
| Rinaldo, Guilherme | 0000-0002-0758-9802 | Instituto de Ciência e Tecnologia Itaú (ICTi) |
| Gupta, Amar | 0000-0001-9306-1256 | Massachusetts Institute of Technology; The University of Texas at El Paso |

- **Description:**

> Code, datasets and results for the paper "Embedding Models for Fine-Grained Visual Homoglyph Detection"
> (S. Liu, H. Boriel, V. Xin, R. Palacios, M. D. de Santana Wanderley, G. Rinaldo and A. Gupta), submitted
> to Machine Learning and Knowledge Extraction (MDPI).
>
> The paper compares rendered-name models for pairwise homoglyph detection (sliced sequence encoders,
> cross-attention, an interaction CNN, a CRNN, whole-image CNNs, an ImageNet-pretrained ResNet-18 and the
> published detectors of Woodbridge et al. and GlyphNet) and shows that the candidate's character set
> largely reveals the class in the Woodbridge benchmark.
>
> The record contains: (1) the scripts that build every dataset, train and evaluate every model and
> produce the tables and figures, with the frozen configurations; (2) all datasets as CSV files: the
> Woodbridge domain-name benchmark in three partitions, its shortcut-controlled versions, three folds with
> substitutions held out from training, the synthetic substitution benchmark and the process-name test
> split; (3) the aggregated results and per-run test scores. See README.md for the file list and
> NOTICE.md for licenses. The datasets are derived from the data of Woodbridge et al. (2018),
> https://github.com/endgameinc/homoglyph, and are distributed under the GNU AGPL v3.0; the scripts and
> results are under the MIT License.

- **Licenses:** add both: *GNU Affero General Public License v3.0 only* and *MIT License*.

## Recommended information

- **Keywords:** homoglyph detection; Unicode spoofing; shortcut learning; visual similarity; Siamese
  networks; benchmark
- **Languages:** English
- **Funding:** Itaú Unibanco (enter as a custom funder, without an award number).
- **Version:** 1.0

## Related works

| Relation | Identifier | Resource type |
|---|---|---|
| Is supplement to | the paper's DOI (add after publication) | Publication / Journal article |
| Is derived from | 10.1109/SPW.2018.00012 (Woodbridge et al. 2018) | Publication / Conference paper |
| Is derived from | https://github.com/endgameinc/homoglyph | Dataset |
| Is supplemented by | https://github.com/rafael-palacios/homoglyph-embedding-reruns | Software |
| Is supplemented by | https://github.com/setliu22/Itau | Software |

## After publication of the paper

Edit the record (metadata only, without a new version) to add the paper's DOI under "Is supplement to".
