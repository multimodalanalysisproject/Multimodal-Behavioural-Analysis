"""Official facts about the three datasets, recorded once and used by every tool.

Every value here was read from the dataset's official page or the authors' public
repository on 2026-12-16 (see documentation/DATASET_INSPECTION_REPORT.md). Values
that could not be verified are marked as such and never filled in by guesswork.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class ArchiveFile:
    name: str
    size_bytes: int | None  # None = exact byte count not published
    size_display: str  # as displayed on the official page
    md5: str


@dataclass(frozen=True)
class DatasetInfo:
    key: str  # folder name under data/raw/
    title: str
    doi: str
    url: str
    version: str
    licence: str
    licence_url: str
    usage_terms: str
    archives: tuple[ArchiveFile, ...]
    citations: tuple[str, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)


MPIIFACEGAZE = DatasetInfo(
    key="mpiifacegaze",
    title="MPIIFaceGaze",
    doi="10.18419/DARUS-3240",
    url="https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-3240",
    version="1.0 (published 2023-03-14)",
    licence="CC BY-NC-SA 4.0",
    licence_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
    usage_terms="The data is only to be used for non-commercial scientific purposes.",
    archives=(
        ArchiveFile("Data.zip", 957_192_215, "912.8 MB", "dcd051b577c55701e143957edac8be51"),
        ArchiveFile("readme.txt", 3_765, "3.7 KB", "99f2509e79e4032943310f790a05f510"),
        ArchiveFile("changelog.txt", 134, "134 B", "7c3a54cdc9512a630f679a8aeb9d5c58"),
    ),
    citations=(
        'Bulling, Andreas, 2023, "MPIIFaceGaze", https://doi.org/10.18419/DARUS-3240, DaRUS, V1.',
        "Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017). It's Written All Over Your Face: "
        "Full-Face Appearance-Based Gaze Estimation. CVPRW, pp. 2299-2308. "
        "doi:10.1109/CVPRW.2017.284",
        "Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2019). MPIIGaze: Real-World Dataset and "
        "Deep Appearance-Based Gaze Estimation. IEEE TPAMI 41(1), pp. 162-175. "
        "doi:10.1109/TPAMI.2017.2778103",
    ),
    notes=("Download requires accepting the dataset terms on DaRUS (manual download only).",),
)

RAVDESS = DatasetInfo(
    key="ravdess",
    title="The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)",
    doi="10.5281/zenodo.1188976",
    url="https://zenodo.org/records/1188976",
    version="1.0.0 (published 2018-04-05)",
    licence="CC BY-NC-SA 4.0",
    licence_url="https://creativecommons.org/licenses/by-nc-sa/4.0/",
    usage_terms="Non-commercial use; commercial licences are sold separately by the authors.",
    archives=(
        ArchiveFile(
            "Audio_Speech_Actors_01-24.zip", None, "208.5 MB", "bc696df654c87fed845eb13823edef8a"
        ),
    ),
    citations=(
        "Livingstone, S.R., Russo, F.A. (2018). The Ryerson Audio-Visual Database of Emotional "
        "Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in "
        "North American English. PLoS ONE 13(5): e0196391. doi:10.1371/journal.pone.0196391",
    ),
    notes=(
        "Only the speech audio archive is used; the video and song archives are not needed.",
        "The record description says 215 MB; the file table says 208.5 MB. "
        "The MD5 is authoritative.",
    ),
)

MULTI_TPC = DatasetInfo(
    key="multi_tpc",
    title="Multi-TPC: A Multimodal Dataset for Three-Party Conversations with Speech, Motion, "
    "and Gaze",
    doi="10.5281/zenodo.17935560",
    url="https://zenodo.org/records/17935560",
    version="v1 (published 2025-12-24)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    usage_terms="Attribution required. Processing scripts "
    "(https://github.com/MCMartinLee/Multi-TPC) are MIT-licensed.",
    archives=(ArchiveFile("Dataset.zip", None, "5.5 GB", "e4493b9e97f2046550220672cef2e4ad"),),
    citations=(
        "Lee, Meng-Chen; Deng, Zhigang (2025). Multi-TPC: A Multimodal Dataset for Three-Party "
        "Conversations with Speech, Motion, and Gaze (v1). Zenodo. "
        "doi:10.5281/zenodo.17935560",
    ),
    notes=(
        "The authors' README links a data paper, but the link is empty (not yet published).",
        "Funding: U.S. NSF award IIS-2005430.",
    ),
)

DATASETS: dict[str, DatasetInfo] = {d.key: d for d in (MPIIFACEGAZE, RAVDESS, MULTI_TPC)}


def write_manifest(path: Path) -> dict:
    """Write data/metadata/dataset_manifest.json from the registry."""
    manifest = {
        "generated": date.today().isoformat(),
        "note": "Official dataset facts. Raw data lives in data/raw/<key>/ and is never committed.",
        "datasets": {key: asdict(info) for key, info in DATASETS.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
