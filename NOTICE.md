# Notices and licenses

This package accompanies the paper *Embedding Models for Fine-Grained Visual Homoglyph Detection*
(Liu, Boriel, Xin, Palacios, Wanderley, Rinaldo and Gupta). It contains material under two licenses.

## MIT License (`LICENSES/MIT.txt`)

- The scripts of this repository (data preparation, job lists, evaluation, statistics, figures), except
  `woodbridge_original.py`.
- The aggregated result tables (`results/`) and the per-run scores (`runs/`, if included).

## GNU Affero General Public License v3.0 (`LICENSES/AGPL-3.0.txt`)

- `woodbridge_original.py`: a PyTorch re-implementation of the Siamese network of Woodbridge et al.,
  derived from `run_siamese.py` in <https://github.com/endgameinc/homoglyph> (Copyright Endgame, Inc.,
  AGPL-3.0).
- All datasets in `data/`. They are derived from `data/domains_spoof.pkl` and `data/process_spoof.pkl` of
  the same repository (AGPL-3.0):
  - `woodbridge_p*`: the domain-name pairs, re-partitioned (p0 is the original split);
  - `woodbridge_ctrl_p*`, `woodbridge_hosrc*_p0`: the same pairs with substituted negative candidates;
  - `synthetic_p*`, `synthetic_ctrl_p*`: pairs generated from the reference names of the domain-name data;
  - `process`: the process-name test split, converted.

  The original data are by J. Woodbridge, H.S. Anderson, A. Ahuja and D. Grant, *Detecting Homoglyph
  Attacks with a Siamese Neural Network*, IEEE Security and Privacy Workshops 2018,
  <https://doi.org/10.1109/SPW.2018.00012>. Please cite that paper when you use these datasets.

## Included with permission

- The model and training code of the paper (<https://github.com/setliu22/Itau>, commit `4f93925`), in
  `itau-model-code-4f93925.zip`, is included with the permission of its authors; it is not covered by the
  licenses above; contact its authors for reuse beyond reproducing the paper.

## Not included

- Fonts and the Unicode `confusables.txt` data file are not redistributed. DejaVu and STIX come with
  matplotlib, GNU Unifont is in the paper's model repository, and `confusables.txt` is downloaded from
  unicode.org, as described in `README.md` of the code.
