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
[![Reads](https://img.shields.io/badge/reads-NeMo%20Gym%20%7C%20Harbor%20%7C%20EvalRDL-76B900)](https://github.com/NVIDIA/AutoFA/blob/main/docs/datasets.md)

[Quick start](#quick-start) · [Demo](https://nvidia.github.io/AutoFA/#demo) · [Example report](https://nvidia.github.io/AutoFA/#dashboard) · [Tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md) · [Workflows](#workflows) · [Documentation](#documentation) · [Blog](https://huggingface.co/blog/nvidia/autofa) · [Contributing](https://github.com/NVIDIA/AutoFA/blob/main/CONTRIBUTING.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/4cb95a5d9b7b8d0b4fcbf1a0bad1d640ec85f0cd/img/autofa-causes-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/4cb95a5d9b7b8d0b4fcbf1a0bad1d640ec85f0cd/img/autofa-causes.svg" alt="Example run: 500 failed rollouts separated into six taxonomy categories, led by reasoning (30%), instructions (24%) and context (18%), and 19 sub-categories. The model is at fault for 78%, the task or grader for 13%, and the harness or environment for 9%." width="900">
  </picture>
</p>

A reward tells you *that* an agent failed, not *why*. **AutoFA is automated failure analysis for
models and agent harnesses.** It reads completed **NeMo Gym**, **Harbor** or **EvalRDL** runs and
explains the failures in two ways:

- **Bottom-up: failure discovery (default).** Claude Code or Codex mines the traces for recurring
  causes, including ones no taxonomy lists, and writes reusable Python detectors for them. Best for
  new benchmarks and unknown causes.
- **Top-down: taxonomy classification.** A judge gives each failed rollout the best-supported failure
  mode from a fixed taxonomy and names who is at fault, as in the illustrative example above. It
  abstains when the evidence supports none. Best for comparing models, harnesses and runs.

Use either one, or combine them:
[run discovery on one taxonomy category](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#continue-with-failure-discovery)
to find the reasons behind it.

## Quick start

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/), a signed-in
[Claude Code](https://code.claude.com/docs/en/quickstart) or
[Codex CLI](https://developers.openai.com/codex/cli/) and, by default, an
[LLM endpoint](#llm-endpoint). Then choose **one** way to start.

### Option A: ask your coding agent (recommended)

Paste this into Claude Code or Codex:

```text
Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
and analyze these runs: <links or paths>.
Aim for eight supported failure modes with high combined recall by end of day.
```

Your agent installs AutoFA and registers its driver skill, asks before adding optional readers such as
LibreOffice, helps choose models and effort, picks the right workflow, monitors progress and
summarizes the findings. Leave out the goal to set up only. Later, call it with `/autofa-driver` in Claude Code or `$autofa-driver` in
Codex. See [agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) and
[driver supervision](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) for monitoring, stopping and cost reporting.

> [!TIP]
> **No logs yet? Test drive AutoFA on ours.** Paste this instead:
>
> ```text
> Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
> and classify five failures from the example Nemotron 3.5 Super VL run in eval_data.
> ```
>
> Or [open a finished report](https://nvidia.github.io/AutoFA/#dashboard), or follow the
> [tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md) for all the bundled runs.

### Option B: run it yourself

Install AutoFA and open its home menu:

```bash
git clone https://github.com/NVIDIA/AutoFA.git
cd AutoFA
uv sync --python 3.12 --inexact
uv run --no-sync autofa
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/welcome_screen-dark.png">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/welcome_screen.png" alt="AutoFA home menu in the terminal" width="520">
  </picture>
</p>

Or go straight to a task:

```bash
# Discover causes
uv run --no-sync autofa new --input ./eval-results
# Label up to 10 random failures per run (add --all for every failure)
uv run --no-sync autofa classify --input ./eval-results
```

### LLM endpoint

LLM detectors and the default classification and cheating-check judges use an OpenAI-compatible
endpoint that you configure under **Settings > LLM endpoints**. If it needs a key, store it as
`LLM_API_KEY` in the project `.env`. See [LLM endpoints](https://github.com/NVIDIA/AutoFA/blob/main/docs/llm-endpoints.md) and
[configuration](https://github.com/NVIDIA/AutoFA/blob/main/docs/configuration.md). To go without one:

- **Discovery:** set `require_llm_detectors = false` and `classifier_profiles = []` in `autofa.toml`.
- **Classification:** add `--first-pass agentic --second-pass off`.
- **Cheating check:** add `--screen-only` (no LLM review).

### See the results

The home menu and discovery start a local dashboard while AutoFA is open. Open the link it prints
(default <http://127.0.0.1:8765>) to browse failure cards, source traces and reports. Classification
and the cheating check write a standalone HTML report instead. **Explore failure library** in the menu
reopens saved results. See the [failure library guide](https://github.com/NVIDIA/AutoFA/blob/main/docs/library.md)
for saving, publishing and reusing them. Results persist under `~/.autofa/`.

## Workflows

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/4cb95a5d9b7b8d0b4fcbf1a0bad1d640ec85f0cd/img/autofa-overview-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/4cb95a5d9b7b8d0b4fcbf1a0bad1d640ec85f0cd/img/autofa-overview.svg" alt="AutoFA overview: NeMo Gym, Harbor and EvalRDL runs pass optional preflight cheating checks, then two complementary workflows follow: top-down taxonomy classification and bottom-up failure discovery (with optional efficiency metrics); optionally, one taxonomy category can be explored further with failure discovery. Results are saved as reports and a browsable failure library, and a coding agent can drive every workflow." width="900">
  </picture>
</p>

| Workflow | What it answers | Start it with | Guide |
|---|---|---|---|
| **Preflight check: cheating** (optional, runs first) | Did the agent look up the answer or tamper with the grader? | `autofa preflight cheating` | [Preflight cheating checks](https://github.com/NVIDIA/AutoFA/blob/main/docs/cheating-check.md) |
| **Failure discovery** (default) | Which recurring mechanisms cause failures, and how many rollouts does each explain? | **New analysis**, `autofa new` | [Running an analysis](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md) · [Detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/detectors.md) |
| **Efficiency metrics** (alongside or after discovery) | How do correct and incorrect rollouts differ in tokens, context, turns, tools and estimated cost? | **Analysis settings > Analyses to run** | [Efficiency metrics](https://github.com/NVIDIA/AutoFA/blob/main/docs/efficiency.md) |
| **Taxonomy classification** | Which known failure mode does each failed rollout belong to? | **Classify failures by taxonomy**, `autofa classify` | [Taxonomy classification](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md) |
| **Rubric detection** | Is a versioned behavior criterion visibly present, independent of the evaluation outcome? | `autofa detect` | [Rubric detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/modular-detectors.md) |

For unattended or reproducible discovery and classification, describe the job in a YAML file and use
[batch mode](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md#batch-runs). Replace the placeholder `evalrdl_url` in this example first:

```bash
uv run --no-sync autofa run --config examples/run-configs/frontier-23859c40d27a4c84.yaml
```

Classifications cite the evidence behind them, and detectors are
[scored](https://github.com/NVIDIA/AutoFA/blob/main/docs/metrics.md) on precision, coverage and whether flagged rollouts really show the
claimed cause. See [what AutoFA found](https://huggingface.co/blog/nvidia/autofa) in the launch evaluation.

## Documentation

| Topic | Guide |
|---|---|
| Terms used throughout AutoFA | [Glossary](https://github.com/NVIDIA/AutoFA/blob/main/docs/glossary.md) |
| Agent-driven setup and operation | [AGENTS.md](https://github.com/NVIDIA/AutoFA/blob/main/AGENTS.md) · [Agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) · [Driver supervision](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) · [Driver skill](https://github.com/NVIDIA/AutoFA/blob/main/agent-skills/autofa-driver/SKILL.md) |
| Sessions, resume, batch runs and unattended discovery | [Running an analysis](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md) |
| Inputs: local NeMo Gym / Harbor and remote EvalRDL | [Datasets and rollout selection](https://github.com/NVIDIA/AutoFA/blob/main/docs/datasets.md) · [Local imports and traces](https://github.com/NVIDIA/AutoFA/blob/main/docs/local-traces.md) |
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
