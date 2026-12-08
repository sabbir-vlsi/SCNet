# SCNet: Fixed-period Fourier contrasts under routine shifts

Research reproduction materials for the SCNet controlled methodological study by Md Sabbir Hossain and Md. Tanvir Hasan (RUET EEE).

## Scope and key findings

The dataset consists of 2,000 synthetic communication-count records. No private messages, actual relationship labels or personal data were collected. The detector operates offline on synthetic interventions, not on real-world relationship outcomes. The clock-aligned Fourier candidate (`Coherent`) improves ordinary-test average precision relative to the raw CNN, but does not outperform the matched temporal baseline `Time20`; `SingleEMA` also performs better under the joint distribution shift. No external validation of this candidate is reported.

| Model | Ordinary AP | Shift AP |
|---|---:|---:|
| Coherent | 0.6142 | 0.4347 |
| Time20 | 0.6184 | 0.4812 |
| SingleEMA | 0.5557 | 0.4897 |
| CNN | 0.4528 | 0.4480 |

## Repository layout

- `03_Dataset/`: all four synthetic split archives, generator, metadata, split manifest, dataset description and integrity hashes.
- `04_Training/`: standalone notebook, Python model/training/evaluation scripts, configuration and pinned environment.
- `05_Experimental_Results/`: current synthetic-study tables, per-record results, calibration and statistical analysis.
- `06_Model_Checkpoints/Prediction_Manifest.csv`: 444 expected score-file hashes and archived inclusion flags.
- `08_Scientific_Audit/independent_preflight.py`: independent archived-data and metric check.
- `SHA256SUMS`: integrity hashes of the repository payload and companion release assets (after extraction).

## 1. Download the companion release assets

Download `SCNet_Release_Assets.zip` from the repository Releases page (the recommended tag is `v1.0.0`). Extract it directly into the repository root, merging its `06_Model_Checkpoints/` directory with the existing one. It contains 96 trained model files, training logs, 236 archived prediction arrays and the ten figure sets with plotting scripts. Preserve the paths. This is needed for the archived-output checks below; the notebook can regenerate the outputs without the release assets.

The release omits 208 of the 444 generated auxiliary validation/noise score arrays, not any ordinary or shifted test scores. The manifest records all hashes. These auxiliary scores can be regenerated from the supplied weights without retraining. Exact hashes may depend on the numerical environment. The prior restoration test reported matching all 444 hashes; the latest independent preflight checked the 236 included arrays without rerunning restoration. Historical public-benchmark materials from earlier SCNet versions are excluded from this repository because they are not validation of the current candidate.

## 2. Environment

The recorded environment is Linux CPU, Python 3.12. See `04_Training/Configuration_Files/environment.txt` for the recorded versions. Install from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r 04_Training/requirements.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps TSB-AD==1.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SC_WORKERS=4
```

TSB-AD is used for its metric code only; it is installed without dependencies because the archived workflow uses the specified numerical environment. GPU execution and other dependency combinations have not been independently validated. Use fewer workers on low-memory machines.

## 3. Check archived results without training

From the repository root, after extracting the release assets:

```bash
sha256sum -c SHA256SUMS
python 08_Scientific_Audit/independent_preflight.py
```

The previous independent preflight regenerated all 2,000 records and checked 236 supplied score hashes, 226 available result rows and 10 available validation cutoffs. It did not independently rerun training, checkpoint inference, timing, bootstrap tests or VUS-PR. The audit script expects the original inclusion flags; run it before restoring additional score arrays.

To restore the 208 auxiliary arrays and then run the original verification script:

```bash
python 04_Training/Complete_Python_Source/restore_predictions.py
python 04_Training/Complete_Python_Source/verify.py
```

Only deserialize trusted PyTorch/joblib files. The independent preflight above does not deserialize model weights.

## 4. Reproduce the experiments from scratch

Open `04_Training/SCNet_Final_Training.ipynb` and run all cells in a fresh Linux CPU notebook session, or use the following Python workflow from a fresh working directory outside the downloaded repository. Copy all Python files from `04_Training/Complete_Python_Source/` into that directory, then execute:

```bash
python Dataset_Generation.py
python research.py
python evaluate.py
python summarize.py
python operating_point.py
python figures.py
python verify.py
```

Do not overwrite the original archived outputs. The notebook includes original executed outputs, source cells and an export step. Internet access may be needed for dependencies. The notebook ran in the original local IPython environment; Kaggle compatibility has not been independently tested.

## Experimental protocol

The four splits use distinct seeds and distinct count hashes. Training statistics are fitted on training data. Validation rows 0–149 select epochs and compare variants, while rows 150–299 determine the F1 threshold. Test and OOD scores use the frozen threshold. Centered windows and full-record medians make the method offline. OOD combines period change, noise and drift; individual causal effects cannot be inferred from this joint stress condition. See `03_Dataset/Dataset_Description.md` for generator details and `04_Training/Configuration_Files/protocol.json` for the protocol. The secondary drift-specific calibration is exploratory and does not replace primary thresholds.

## Citation and permissions

Cite the associated manuscript and the versioned repository/release used in your experiments. The repository is a research snapshot, not a claim of journal acceptance. No publication DOI or acceptance status is asserted. No reuse license has been assigned in this package; the authors must agree on distribution rights and licensing before public release. Dependencies retain their respective licenses.
