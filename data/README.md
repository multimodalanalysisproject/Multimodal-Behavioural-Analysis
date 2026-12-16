# Data folder

Raw datasets are **never committed**. Only `splits/` (ID lists) and `metadata/` (official facts and aggregate verification results) are tracked by Git.

## Where to put the data

The repository is at `~/Projects/Multimodal-Behavioural-Analysis`. Large data (`raw/`, `interim/`, `processed/`) is kept outside it, in **`~/mba-data`**. The tools read this location from `MBA_DATA_DIR` in the git-ignored `.env` file. On a new machine, create that file from the template (this overwrites an existing `.env`):

```bash
cp .env.example .env        # contains MBA_DATA_DIR=~/mba-data
```

An `MBA_DATA_DIR` environment variable takes priority over `.env`. If neither is set, the tools use this `data/` folder. Don't put the data in a cloud-synced folder, because the raw datasets would then be uploaded.

## Manual download (scripted downloads are blocked or need terms acceptance)

| Dataset | Download from | Save as (inside `~/mba-data`) |
|---|---|---|
| MPIIFaceGaze | https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-3240 (accept the terms) | `raw/mpiifacegaze/Data.zip`, `raw/mpiifacegaze/readme.txt`, `raw/mpiifacegaze/changelog.txt` |
| RAVDESS | https://zenodo.org/records/1188976: **only** `Audio_Speech_Actors_01-24.zip` | `raw/ravdess/Audio_Speech_Actors_01-24.zip` |
| Multi-TPC | https://zenodo.org/records/17935560: `Dataset.zip` (5.5 GB) | `raw/multi_tpc/Dataset.zip` |

Then, from the repository root:

```bash
uv run python -m mba_ml.data.verify --extract
```

This checks every archive's MD5 against the official value, extracts verified archives into `~/mba-data/raw/<dataset>/extracted/` (originals untouched), and writes aggregate checks to `data/metadata/verification/<dataset>.json` in the repository.

## Layout

```
~/mba-data/
raw/{mpiifacegaze,ravdess,multi_tpc}/     original archives + extracted/  (read-only)
interim/{eye,speech,combined}/            aligned intermediate arrays
processed/{eye,speech,fusion}/            model-ready features and window indices

<repo>/data/
splits/{eye,speech,fusion}/               participant/actor/session split files  (committed)
metadata/dataset_manifest.json            official facts, checksums, licences    (committed)
metadata/verification/*.json              aggregate verification results
```

Licences and required citations: [documentation/DATASET_LICENSING_AND_ATTRIBUTION.md](../documentation/DATASET_LICENSING_AND_ATTRIBUTION.md).
