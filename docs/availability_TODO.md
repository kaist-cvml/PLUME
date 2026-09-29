# Availability statements — what still needs filling in

`availability_statements.tex` has every link that could be resolved from the
published artefacts. Four values cannot be, and are marked `[[LIKE_THIS]]` so a
stray placeholder cannot slip into a submission. None of them were guessed.

| Placeholder | How to get it |
|---|---|
| `[[HF_DOI]]` | Hugging Face mints a DOI on request: open the dataset → **Settings** → **DOI** → *Generate DOI*. It returns a `10.57967/hf/XXXXXXX` string. Note that generating a DOI **freezes** the repository against further destructive edits, so do it only once the upload is complete. |
| `[[ZENODO_CODE_DOI]]` | Log in to [zenodo.org](https://zenodo.org) with the GitHub account, enable the hook for `kaist-cvml/PLUME` under **Account → GitHub**, then publish a tagged release (`git tag v1.0.0 && git push --tags`, then draft a GitHub Release). Zenodo archives the tarball and returns a concept DOI plus a version DOI — cite the **concept** DOI so it always resolves to the latest version. |
| `[[CN_PROVIDER]]` | The provider of the Chinese surface observations. Not recorded anywhere in the code or data tree — the preprocessing scripts read already-gridded arrays, so the upstream source is not recoverable from the repository. Whoever obtained the data will know. |
| `[[CN_URL]]` | Its URL, same caveat. |

## What was verified rather than assumed

- **Dataset URL** — `https://huggingface.co/datasets/2na-97/PLUME`, public, upload confirmed.
- **Code URL** — `https://github.com/kaist-cvml/PLUME`, public, push confirmed.
- **Licence** — MIT, matching `LICENSE` in the code repository and the `license: mit` field on the dataset card. If NIER's permission carries conditions beyond MIT for the derived reanalysis fields, the dataset licence should say so and this statement should follow it.
- **Grid and coverage** — 2016–2024, hourly, 117 × 222, 19.6–48.0 °N, 104.8–159.6 °E, read from `cams_grid_meta.json` and the dataset loader.
- **Checkpoints** — the deployed configuration at the four seeds the paper reports, published under `checkpoints/` in the same deposit.

## Naming

The model is **PLUME** everywhere: the paper, the code repository, the dataset
and the README. An earlier draft of the availability statements used
*PlumeWAM*; that has been changed. If any *PlumeWAM* survives elsewhere in the
manuscript, change it too — a reviewer following the link should land on
something carrying the same name as the paper.
