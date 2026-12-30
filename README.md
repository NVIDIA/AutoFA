<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/autofa-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/autofa-logo.svg" alt="NVIDIA AutoFA" width="300">
  </picture>
</h1>

### Find out why your AI agents fail

[![NVIDIA](https://img.shields.io/badge/NVIDIA-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%7C%20CC--BY--4.0-blue)](https://github.com/NVIDIA/AutoFA/blob/main/LICENSE)
[![Agents](https://img.shields.io/badge/runs%20with-Claude%20Code%20%7C%20Codex-76B900)](#quick-start)
[![Reads](https://img.shields.io/badge/reads-NeMo%20Gym%20%7C%20Harbor%20%7C%20Remote%20runs-76B900)](https://github.com/NVIDIA/AutoFA/blob/main/docs/datasets.md)

[Quick start](#quick-start) · [Demo](https://nvidia.github.io/AutoFA/#demo) · [Tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md) · [Workflows](#workflows) · [Documentation](#documentation) · [Contributing](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/0bdfd47720e23df411223e5fb91d96d387735a6e/img/autofa-causes-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/0bdfd47720e23df411223e5fb91d96d387735a6e/img/autofa-causes.svg" alt="Illustrative example: 500 failed rollouts separated into six taxonomy categories, led by reasoning (30%), instructions (24%) and context (18%), and 19 sub-categories. The model is at fault for 78%, the task or grader for 13%, and the harness or environment for 9%." width="900">
  </picture>
</p>

A reward tells you *that* an AI agent failed, not *why*. **AutoFA is automated failure analysis for
models and agent harnesses.** It reads the traces of completed evaluation runs, from local **NeMo Gym**
and **Harbor** folders or **remote runs** on an evaluation server, and lets you:

- **Screen first:** flag coding rollouts where the agent gamed the evaluation.
- **Discover (bottom-up):** Claude Code or Codex mines the traces for recurring causes and writes
  reusable Python detectors for them.
- **Classify (top-down):** a judge gives each failed rollout one mode from a fixed taxonomy, or
  abstains, and names who is at fault, as in the illustrative example above.
- **Measure:** compare tokens, context, turns, tool use and cost between correct and incorrect rollouts.
- **Explore and share:** browse failure cards and source traces, reuse detectors on new runs, and
  publish them to a shared library.
- **Delegate:** describe the goal; your coding agent picks the workflow, runs and monitors it, and
  explains the findings.

### Two lenses, one picture

| | Failure discovery | Taxonomy classification |
|---|---|---|
| **Direction** | Bottom-up: patterns emerge from the data | Top-down: failures map onto known categories |
| **Question** | *What keeps going wrong in this run?* | *How are failures distributed across known modes?* |
| **Output** | Reusable Python detectors with coverage and evidence | One failure mode per rollout, with cited events |
| **Best for** | New benchmarks, unknown causes, regression detectors | Comparing models, harnesses and runs |

They work best together: discovery finds causes no taxonomy anticipated, and you can
[start it from one failure mode](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#continue-with-failure-discovery) to dig deeper.

## Quick start

You need macOS or Linux, [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and a signed-in
[Claude Code](https://code.claude.com/docs/en/quickstart) or
[Codex CLI](https://developers.openai.com/codex/cli/). By default, discovery and
classification also need an OpenAI-compatible [endpoint](https://github.com/NVIDIA/AutoFA/blob/main/docs/llm-endpoints.md): set it under **Settings > LLM endpoints** and
store any key as `LLM_API_KEY` in the project `.env`.

### Option A: ask your coding agent (recommended)

Paste this into Claude Code or Codex:

```text
Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
and analyze these runs: <NeMo Gym or Harbor folders, or remote run links>.
Aim for eight supported failure modes with high combined recall by end of day.
```

Leave out the runs and goal to set up only. Later, call `/autofa-driver` in Claude Code or
`$autofa-driver` in Codex. See [agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) and
[driver supervision](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) for monitoring, stopping and cost reporting.

> [!TIP]
> **No logs yet? Test drive AutoFA on ours:**
>
> ```text
> Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
> and classify five failures from the example Nemotron 3.5 Super VL run in eval_data.
> ```
>
> Or browse the [finished reports and tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md).

### Option B: run it yourself

Install AutoFA, then choose **New analysis** in its home menu:

```bash
git clone https://github.com/NVIDIA/AutoFA.git
cd AutoFA
uv sync --python 3.12 --inexact
uv run --no-sync autofa
```

Or go straight to a task:

```bash
# Discover causes
uv run --no-sync autofa new --input ./eval-results
# Label up to 10 random failures per run (add --all for every failure)
uv run --no-sync autofa classify --input ./eval-results
```

For [remote runs](https://github.com/NVIDIA/AutoFA/blob/main/docs/datasets.md), add your evaluation server under **Settings**, then use
`--api-run RUN_ID` instead of `--input`.

### See the results

While open, discovery and the home menu serve a local dashboard (default <http://127.0.0.1:8765>)
with failure cards, source traces and reports. Classification and the cheating check write an HTML report
([example](https://nvidia.github.io/AutoFA/#dashboard)). Results persist under `~/.autofa/`; see the
[failure library guide](https://github.com/NVIDIA/AutoFA/blob/main/docs/library.md) for saving, publishing and reusing them.

## Workflows

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/0bdfd47720e23df411223e5fb91d96d387735a6e/img/autofa-overview-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/0bdfd47720e23df411223e5fb91d96d387735a6e/img/autofa-overview.svg" alt="AutoFA overview: local NeMo Gym and Harbor folders and remote runs pass optional preflight cheating checks, then two complementary workflows run in parallel: top-down taxonomy classification and bottom-up failure discovery (with optional efficiency metrics); optionally, one taxonomy failure mode can be explored further with failure discovery. Results land in a browsable failure library, and a coding agent can drive every workflow." width="900">
  </picture>
</p>

| Workflow | What it answers | Start it with | Guide |
|---|---|---|---|
| **Preflight check: cheating** (optional, coding tasks) | Did the agent look up the answer or tamper with the grader? | `autofa preflight cheating` | [Preflight cheating checks](https://github.com/NVIDIA/AutoFA/blob/main/docs/cheating-check.md) |
| **Failure discovery** | Which recurring mechanisms cause failures, and how many rollouts does each explain? | **New analysis**, `autofa new` | [Running an analysis](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md) · [Detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/detectors.md) |
| **Efficiency metrics** (alone or with discovery) | How do correct and incorrect rollouts differ in tokens, context, turns, tools and estimated cost? | **Analysis settings > Analyses to run** | [Efficiency metrics](https://github.com/NVIDIA/AutoFA/blob/main/docs/efficiency.md) |
| **Taxonomy classification** | Which known failure mode does each failed rollout belong to? | **Classify failures by taxonomy**, `autofa classify` | [Taxonomy classification](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md) |
| **Rubric detection** | Is a versioned behavior criterion visibly present, independent of the evaluation outcome? | `autofa detect PT --input ./eval-results` | [Rubric detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/modular-detectors.md) |

For unattended discovery or classification, describe the job in YAML and use
[batch mode](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md#batch-runs): `autofa run --config my-analysis.yaml`.

## Documentation

| Topic | Guide |
|---|---|
| Terms used throughout AutoFA | [Glossary](https://github.com/NVIDIA/AutoFA/blob/main/docs/glossary.md) |
| Agent-driven setup and operation | [AGENTS.md](https://github.com/NVIDIA/AutoFA/blob/main/AGENTS.md) · [Agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) · [Driver supervision](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) · [Driver skill](https://github.com/NVIDIA/AutoFA/blob/main/agent-skills/autofa-driver/SKILL.md) |
| Sessions, resume, batch runs and unattended discovery | [Running an analysis](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md) |
| Inputs: local NeMo Gym and Harbor folders, remote runs | [Datasets and rollout selection](https://github.com/NVIDIA/AutoFA/blob/main/docs/datasets.md) · [Local imports and traces](https://github.com/NVIDIA/AutoFA/blob/main/docs/local-traces.md) |
| Models, endpoints, analysis settings and skills | [Configuration](https://github.com/NVIDIA/AutoFA/blob/main/docs/configuration.md) · [LLM endpoints](https://github.com/NVIDIA/AutoFA/blob/main/docs/llm-endpoints.md) |
| Writing, validating and scoring detectors | [Detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/detectors.md) · [Metrics and feedback](https://github.com/NVIDIA/AutoFA/blob/main/docs/metrics.md) |
| Measuring versioned trace behaviors | [Rubric detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/modular-detectors.md) |
| Office rendering, audio, video and speech readers | [Artifact inspection dependencies](https://github.com/NVIDIA/AutoFA/blob/main/docs/artifact-dependencies.md) |
| Reports, saved libraries, publishing and storage | [Failure library and saved results](https://github.com/NVIDIA/AutoFA/blob/main/docs/library.md) |
| Token usage, spend and projections | [Usage and cost accounting](https://github.com/NVIDIA/AutoFA/blob/main/docs/usage-accounting.md) |

## Known limitations

> [!IMPORTANT]
> **Research preview**
>
> AutoFA is in research preview and is not yet ready for production use. Its code,
> configuration and output formats may change without backward compatibility.
> Findings are produced by AI agents and may be incomplete or inaccurate; review them
> before acting on them.

- Discovery and model-based judging need your own model access, and the selected trace
  content is sent to the providers you configure.
- The Library server uses a shared profile: anyone holding its token can read and modify
  that profile's libraries. Detector execution is not an operating-system sandbox.
  See [SECURITY.md](https://github.com/NVIDIA/AutoFA/blob/main/SECURITY.md).

<details>
<summary><b>Large local runs and optional readers</b></summary>

- Initial reading of local runs holds the run in memory, so very large rollouts or expanded
  request histories can exceed the hydration batch budget. Supplying missing metadata
  labels currently rereads the original logs.
- AutoFA installs no audio or video codecs, FFmpeg, PyAV or LibreOffice. Its dependencies
  do include image codecs: Pillow and pypdfium2 read formats such as JPEG, PNG, GIF, TIFF,
  WebP, AVIF and JPEG 2000. Office rendering and audio and video inspection need readers
  that you install as described in
  [artifact inspection dependencies](https://github.com/NVIDIA/AutoFA/blob/main/docs/artifact-dependencies.md); a setup agent asks
  before installing them. Without them, Office page images and audio and video content are
  reported unavailable.

</details>

## Support and contributing

Report bugs, feature requests and documentation questions through
[GitHub Issues](https://github.com/NVIDIA/AutoFA/issues), with a minimal reproduction using
synthetic or otherwise authorized data. Release notes are published on
[GitHub Releases](https://github.com/NVIDIA/AutoFA/releases).

Bug fixes, documentation corrections and tests are welcome; for anything else, open an issue
and agree the approach with a maintainer first. Read [CONTRIBUTING.md](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md) for the
[contribution scope](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md#contribution-scope),
[DCO sign-off](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md#developer-certificate-of-origin) and
[maintainers](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md#maintainers-and-code-ownership). Participation follows the
[Code of Conduct](https://github.com/NVIDIA/AutoFA/blob/main/CODE_OF_CONDUCT.md).

## Security

Report vulnerabilities privately through the channels in [SECURITY.md](https://github.com/NVIDIA/AutoFA/blob/main/SECURITY.md). Keep
credentials, private traces and personal information out of public issues and pull requests.

## License

AutoFA is released under **CC-BY-4.0 AND Apache-2.0**: code-only files are Apache-2.0, while
documentation, prompts, skills and assets follow the dual-license terms in [LICENSE](https://github.com/NVIDIA/AutoFA/blob/main/LICENSE).
Third-party material keeps its own terms, recorded in
[THIRD_PARTY_NOTICES.md](https://github.com/NVIDIA/AutoFA/blob/main/THIRD_PARTY_NOTICES.md).
