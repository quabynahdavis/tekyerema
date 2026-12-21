# Tekyerema Documentation Changelog

All notable changes to the Tekyerema project and its documentation are recorded here.

## [2026-12-21] — Documentation link fixes and v0.2.0 roadmap

### Added

* Added [`05-roadmap.md`](training/05-roadmap.md) outlining the v0.2.0 roadmap: Dagbani/Ga conversational domain shift, real code-switch detection beyond the confidence proxy, in-the-wild evaluation on noisy messaging/social-media text, and proposed acceptance criteria.
* Linked the new roadmap from the training domain table and file index in [`OVERVIEW.md`](OVERVIEW.md).

### Fixed

* Replaced the six removed-link placeholders in [`01-system-design.md`](architecture/01-system-design.md) (Key Modules) with working relative links to `src/tekyerema/{config,data,model,export,train,benchmark}.py`, preserving the module descriptions.
* Corrected the repository clone URL owner in [`01-setup.md`](env/01-setup.md) to `quabynahdavis`, matching the remote and [`README.md`](../../README.md).
* Replaced the Google-search `LICENSE` placeholder link in [`README.md`](../../README.md) with a relative `LICENSE` link, and updated the project tree's documentation entry from `docs/` to the actual `docs/en/{architecture,config,env,training}/` layout.
* Corrected the malformed `DataConfig.url` example in [`02-dataclass-reference.md`](config/02-dataclass-reference.md) (markdown link syntax inside a Python code block) to a plain valid URL string.
* Clarified in [`04-benchmark.md`](training/04-benchmark.md) that the `UNCERTAIN / CODE-SWITCH` label is a low-confidence proxy signal rather than true code-switch detection, and documented the configurable `ConfidenceConfig.threshold` setting in `src/tekyerema/config.py`.

## [2026-12-20] — Documentation migration to `/docs/en/` i18n layout

### Changed

* Migrated all documentation from the legacy top-level `docs/OVERVIEW.md`, `docs/CHANGELOG.md`, and `docs/{architecture,config,training,env}/` layout into the language-scoped `/docs/en/{domain}/` structure, with English (`docs/en/`) as the language root and sequentially numbered topic files per domain.
* Consolidated the per-domain `OVERVIEW.md` file indexes and domain scope descriptions into [`OVERVIEW.md`](OVERVIEW.md), and consolidated the per-domain `CHANGELOG.md` histories into this changelog.
* Removed the obsolete per-domain `OVERVIEW.md`/`CHANGELOG.md` duplicates and the old top-level `docs/OVERVIEW.md` and `docs/CHANGELOG.md` paths so no stale duplicate documentation tree remains.
* Replaced the Google-search placeholder links in the former `docs/OVERVIEW.md` (now [`OVERVIEW.md`](OVERVIEW.md)) with working relative links to the migrated domain directories and topic files, and updated the README documentation links to the new paths.

### Fixed

* Aligned all release version claims in documentation with the current package version **v0.1.0**; the release changelog heading previously carried a stale pre-v0.1.0 version label while the package, `README.md`, and the training report all described v0.1.0.
* Replaced stale relative links in the former per-domain changelogs and file indexes with links valid from the consolidated `docs/en/` root.

## [2026-12-12] — v0.1.0 Release

### Project

* Expanded coverage to 7 languages: Twi, Ewe, Ga, Dagbani, Hausa, English, and Ghanaian Pidgin.
* Added `LICENSE` and `NOTICE.md` documenting MIT code licensing and CC BY-NC 4.0 / CC BY-SA 4.0 dataset & weight terms.
* Updated `README.md` and `docs/` with actual Core i3 v0.1.0 benchmark metrics (0.99 macro F1, 0.34–0.68 ms latency, 1.74 MB ONNX + 2.12 MB vocab) and known domain-shift limitations.

### Documentation

* **Architecture:** Created the architecture documentation covering system design, data flow, and component diagram; updated the component diagram and system design to reflect the modular codebase (`data.py`, `model.py`, `export.py`).
* **Configuration:** Created the configuration documentation covering the config module overview and usage, the complete dataclass reference, and configuration customization.
* **Training:** Created the training documentation covering the pipeline overview, parameters, and modular breakdown across the `data`, `model`, and `export` modules; FLORES-200 dataset details, splits, and preprocessing; ONNX export, INT8 dynamic quantization, and inference code; and the benchmark CLI usage, examples, and programmatic API.
* **Environment:** Created the environment documentation covering project setup and installation, the `uv` package manager workflow, and the dependency reference and graph.
