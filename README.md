> **Repository import status: incomplete (17 November 2026).** Only this README has been committed to `main`. The documents and supporting project files linked below are part of the prepared project package but are not yet present in this GitHub repository. Do not treat the repository as a complete project checkout until those files have been uploaded.

# WasteSort — Waste Sorting by Visual Classification

WasteSort is an academic project proposal for classifying a photograph of a single waste item and returning a suggested waste category and bin. The project is intended to demonstrate the complete deep-learning workflow: dataset preparation, model training and evaluation, inference optimisation, API serving, and a small browser demo.

> **Project status: documentation and tooling scaffold.** The current repository does not yet contain the data pipeline, training/evaluation/export modules, inference API implementation, or browser demo. The only current test is a placeholder. Commands for those future components are documented as design targets, not as working features.

## Project context

| Field | Value |
| :-- | :-- |
| Course | Deep Learning with Accelerated Computing (25CS3112E) |
| Academic year | 2026–2027 |
| Institution | KL Deemed to be University, Hyderabad |
| Team / section | Team 9 / Section 10 |
| Guide | Mrs. Ch. Anitha, Assistant Professor, CS&IT |

| Team member | Roll number |
| :-- | :-- |
| Sai Ram Pragney Murikipudi | 2520090081 |
| Tejaswin Amara | 2520090104 |
| Uppala Vinay Sampath | 2520090140 |

## Intended scope

The initial baseline uses six single-label classes: `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`. Organic waste is not part of the baseline taxonomy because the proposed TrashNet dataset does not provide that class. An additional class requires a separately licensed dataset, documented label mapping, adequate evaluation support, and an accepted architecture decision.

The application is an educational decision-support demo. Its output is a suggestion, not authoritative recycling advice: local waste rules differ, and users must follow their municipality's guidance. Hazardous, medical, electronic, chemical, and multi-item sorting are outside the initial scope.

## Repository status

| Area | Current state |
| :-- | :-- |
| Project charter, requirements, architecture and plans | Present as design documents |
| ADRs | ADR-0001 accepted; ADR-0002 to ADR-0006 proposed |
| Python package | Only `src/wastesort/__init__.py` is present |
| Tests | One placeholder test; no functional coverage yet |
| Dataset / trained weights | Not included; no dataset has been acquired or approved in this repository |
| DVC pipeline | Skeleton only; referenced modules and data are not present |
| Inference API / browser UI | Contract and design only; not implemented |
| Container stack | Draft only; Dockerfile, model repository and Prometheus config are not present |
| Dependency lockfile | `uv.lock` has not yet been generated |

## Getting started

The repository is currently a scaffold, so there is no end-to-end application to run. To prepare a local development environment:

```bash
# Requires Python 3.12 and uv; see mise.toml and pyproject.toml.
uv sync --extra dev
uv run pytest
```

At this stage, the test command only verifies the placeholder test. It does not validate training, inference, data handling, API behaviour, or model quality. Commit the generated `uv.lock` after reviewing the resolved dependency versions.

Do not run the planned training, export, API, or Docker commands until the corresponding implementation and configuration files exist. The implementation sequence and acceptance evidence are defined in [the project plan](docs/09_PROJECT_PLAN.md).

## Documentation

| Document | Purpose |
| :-- | :-- |
| [00 — Project charter](docs/00_PROJECT_CHARTER.md) | Problem, scope, course mapping, roles and success criteria |
| [01 — Requirements](docs/01_REQUIREMENTS.md) | Functional and measurable non-functional requirements |
| [02 — Architecture](docs/02_ARCHITECTURE.md) | Current scaffold, target design, data flow and boundaries |
| [03 — FOSS stack and licenses](docs/03_FOSS_STACK_AND_LICENSES.md) | Dependency register, license checks and dataset policy |
| [04 — Datacard](docs/04_DATACARD.md) | Dataset provenance, composition, quality and limitations |
| [05 — Model card](docs/05_MODEL_CARD.md) | Intended use, evaluation results and model limitations |
| [06 — Experiment plan](docs/06_EXPERIMENT_PLAN.md) | Training, selection, optimisation and statistical protocol |
| [07 — Test strategy](docs/07_TEST_STRATEGY.md) | Test layers, gates and release evidence |
| [08 — Threat model](docs/08_THREAT_MODEL.md) | STRIDE risks and required controls |
| [09 — Project plan](docs/09_PROJECT_PLAN.md) | Eight-week milestones, ownership and definition of done |
| [10 — Runbook](docs/10_RUNBOOK.md) | Environment setup, currently available commands and future operations |
| [11 — Web demo guidance](docs/11_WEB_DEMO_GUIDANCE.md) | Accessible, secure and performant browser-demo requirements |
| [Architecture decisions](docs/architecture/adr/) | Accepted and proposed technical decisions |

Supporting project files include `AGENTS.md`, `openapi.yaml`, `slo.yml`, `dvc.yaml`, `configs/`, and the vendored engineering-pipeline material under `skills/`.

## Quality checks

Currently available baseline checks:

```bash
uv run pytest
python skills/pipeline/scripts/check_docs.py .
```

The broader engineering-pipeline gate is intended to be enabled incrementally as its prerequisites and application modules are implemented. A passing placeholder test or documentation check must not be described as proof that the application is production-ready.

## Licensing

The project code is licensed under MIT; see [LICENSE](LICENSE). Dataset files, pretrained weights, dependencies, container images and vendored tools retain their own terms. No dataset or third-party weight may be added until its provenance and license are recorded in [the license register](docs/03_FOSS_STACK_AND_LICENSES.md).