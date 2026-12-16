# Dataset Licensing and Attribution

Checked on 2026-12-16 against the official pages. The machine-readable copy is `data/metadata/dataset_manifest.json`, generated from `ml/src/mba_ml/data/registry.py`.

## 1. Summary

| Dataset | Licence | Commercial use | Share-alike | Notes |
|---|---|---|---|---|
| MPIIFaceGaze | CC BY-NC-SA 4.0 | **No.** "Only to be used for non-commercial scientific purposes." | Yes | The download requires accepting the terms on DaRUS. Personal data is pseudonymised and was collected with consent. |
| RAVDESS | CC BY-NC-SA 4.0 | **No** (commercial licences are sold separately by the authors) | Yes | The record asks users to cite the paper "if it is used in your work in any form" |
| Multi-TPC (data) | CC BY 4.0 | Yes, with attribution | No | — |
| Multi-TPC (processing scripts) | MIT | Yes | No | We read the code. We have not copied any of it into this repository. |

## 2. What this means for the project

1. The project, its trained models and its demo are **non-commercial academic work**. This is required because two datasets are NC.
2. Raw data is **never committed or redistributed**. `data/raw/`, `interim/` and `processed/` are git-ignored, and the repository is private.
3. Models trained on MPIIFaceGaze or RAVDESS are treated as **derived from NC-SA material**. If they are ever shared, it will be under CC BY-NC-SA 4.0 terms with attribution.
4. The README, the final report and the app's "About / Credits" page carry the attributions below.
5. No dataset images, audio or transcripts appear in the app, reports or presentations, except where a licence allows it and the use is needed. For example, an MPIIFaceGaze sample figure in the report must be credited, and it is preferably avoided because it shows faces.
6. If any Multi-TPC code is reused later, its MIT licence notice must be kept in the copied files.

## 3. Required citations

**MPIIFaceGaze**
- Bulling, A. (2023). *MPIIFaceGaze* (V1). DaRUS. https://doi.org/10.18419/DARUS-3240
- Zhang, X., Sugano, Y., Fritz, M., & Bulling, A. (2017). It's written all over your face: Full-face appearance-based gaze estimation. *CVPR Workshops*, 2299–2308. https://doi.org/10.1109/CVPRW.2017.284
- Zhang, X., Sugano, Y., Fritz, M., & Bulling, A. (2019). MPIIGaze: Real-world dataset and deep appearance-based gaze estimation. *IEEE TPAMI*, 41(1), 162–175. https://doi.org/10.1109/TPAMI.2017.2778103

**RAVDESS**
- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English. *PLoS ONE*, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- Dataset: https://doi.org/10.5281/zenodo.1188976

**Multi-TPC**
- Lee, M.-C., & Deng, Z. (2025). *Multi-TPC: A Multimodal Dataset for Three-Party Conversations with Speech, Motion, and Gaze* (v1). Zenodo. https://doi.org/10.5281/zenodo.17935560
- The authors' README refers to a data paper whose link is empty. Add it when it is published.
- Processing code: https://github.com/MCMartinLee/Multi-TPC (MIT)

## 4. Licence texts

- CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
