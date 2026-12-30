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
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/1b413ee879c3a8b0a9df350eaae8f739ba02483d/img/autofa-causes-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/1b413ee879c3a8b0a9df350eaae8f739ba02483d/img/autofa-causes.svg" alt="Example numbers for 500 failed rollouts, using the categories and failure modes in AutoFA taxonomy v1. Reasoning, 30% of failures. Of these: Invalid inference 41%, Correct rule, wrong scope 27%, Unsupported premise or constraint 19%, Rule or quantity substituted 13%. Instructions, 24% of failures. Of these: Instruction-following failure 43%, Satisficing 31%, Instruction-grader mismatch 17%, Over-initiative 9%. Context, 18% of failures. Of these: State tracking failure 53%, Goal drift 28%, Context rationale erosion 19%. Tool use, 15% of failures. Of these: Tool feedback neglect 42%, Suboptimal arguments 30%, Incorrect tool selection 18%, Tool mistranslation 10%. Incorrect grading, 9% of failures. Of these: Valid equivalent answer rejected 70%, Incorrect reference 30%. External environment, 4% of failures. Of these: Service failure 71%, Stale state delivery 29%. The task or its grader is at fault for instruction-grader mismatch and incorrect grading. The harness or environment is at fault for context rationale erosion, tool mistranslation, service failure and stale state delivery. The model is at fault for the rest. Overall: model 77%, task or grader 14%, harness or environment 9%." width="900">
  </picture>
</p>

A reward tells you *that* an agent failed, not *why*. **AutoFA is automated failure analysis for
models and agent harnesses.** It reads completed **NeMo Gym**, **Harbor** or **EvalRDL** runs and
separates the failures by cause. The chart above is an illustrative example that follows AutoFA's
[built-in taxonomy](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md).

There are two ways to find causes. Use one, or run both on the same data:

- **Bottom-up: failure discovery (default).** An agent reads the traces, finds recurring causes,
  including new ones, and writes reusable detectors for them.
- **Top-down: taxonomy classification.** A judge gives each failed rollout the best-supported cause
  from a fixed taxonomy and names who is at fault, or abstains when the evidence supports none.

They also combine. [Run discovery on one taxonomy cause](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#continue-with-failure-discovery)
to find the reasons behind it, then add them to a
[custom taxonomy](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#proposing-a-failure-mode).

## Quick start

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/), a signed-in
[Claude Code](https://code.claude.com/docs/en/quickstart) or
[Codex CLI](https://developers.openai.com/codex/cli/) and, by default, an
[LLM endpoint](#models-and-endpoints) ([or go without](#no-llm-endpoint)). Then choose **one** way to start.

### Option A: ask your coding agent (recommended)

Paste this into Claude Code or Codex:

```text
Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
and analyze these runs: <links or paths>.
Aim for eight supported failure modes with high combined recall by end of day.
```

Your agent installs AutoFA, picks the right workflow, monitors progress and summarizes the findings.

> [!TIP]
> **No logs yet? Test drive AutoFA on ours.** Paste this instead:
>
> ```text
> Clone https://github.com/NVIDIA/AutoFA, read its AGENTS.md, set up AutoFA,
> and classify five failures from the example Nemotron 3.5 Super VL run in eval_data.
> ```
>
> The repo includes LiveCodeBench runs for Nemotron 3.5 Super VL, GLM-5.3-Flash and Inkling-Small.
> Prefer the command line? Follow the [tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md). Just looking?
> [Open a finished report](https://nvidia.github.io/AutoFA/#dashboard) in your browser.

### Option B: run it yourself

Install AutoFA and open its home menu:

```bash
git clone https://github.com/NVIDIA/AutoFA.git
cd AutoFA
uv sync --python 3.12 --inexact
uv run --no-sync autofa
```

Choose **New analysis** for discovery (with optional efficiency metrics and preflight
checks), **Classify failures by taxonomy** for top-down labelling, or
**Explore failure library** to browse saved results.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/welcome_screen-dark.png">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/main/img/welcome_screen.png" alt="AutoFA home menu in the terminal" width="520">
  </picture>
</p>

Or skip the menu and go straight to a task:

| Goal | Command |
|---|---|
| Discover causes, bottom-up (default) | `uv run --no-sync autofa new --input ./eval-results` |
| Label known causes, top-down | `uv run --no-sync autofa classify --input ./eval-results` |
| Check for cheating | `uv run --no-sync autofa preflight cheating --input ./eval-results` |

`classify` takes up to 10 random failures per run. Add `--all` to label every one.

#### No LLM endpoint?

AutoFA ships without one. By default, discovery and `classify` stop if none is configured, and
`preflight cheating` stops when it flags a rollout to review. To go without:

- **Discovery:** set `require_llm_detectors = false` in [`autofa.toml`](https://github.com/NVIDIA/AutoFA/blob/main/docs/configuration.md). Detectors
  that need no LLM still run.
- **`classify`:** add `--first-pass agentic --second-pass off` to use your signed-in Claude Code or Codex.
- **`preflight cheating`:** add `--screen-only` to run the pattern checks without the LLM review.

## See the results

The home menu and discovery start a local dashboard while AutoFA is open. Open the link it prints
(default <http://127.0.0.1:8765>) to browse failure cards, source traces and reports, or run
`autofa serve` to keep it available. `classify` and `preflight cheating` write a standalone HTML report.
See the [failure library guide](https://github.com/NVIDIA/AutoFA/blob/main/docs/library.md) for saving, publishing and reusing results.
Results persist under `~/.autofa/`.

<p align="center">
  <a href="https://nvidia.github.io/AutoFA/#dashboard"><img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/1b413ee879c3a8b0a9df350eaae8f739ba02483d/img/autofa-report.png" alt="An AutoFA report open on one failed rollout. It names the failure mode and the side at fault, describes the observed failure, and points to event 2 in the trace, where the unrecovered error first appears." width="820"></a>
</p>

## What it does

- **Screen first:** run preflight checks that flag rollouts where the agent gamed the evaluation.
- **Discover (bottom-up):** let Claude Code or Codex mine the traces for recurring failure
  mechanisms, write reusable Python detectors, and measure their coverage and supporting evidence.
- **Classify (top-down):** label failed rollouts with the best-supported mode from a fixed taxonomy
  using an LLM or agentic judge, separating model faults from faults in the harness (such as context
  or tools), the grader, the task or the environment.
- **Measure:** alongside or after discovery, compare tokens, context, turns, tool use and estimated
  cost between correct and incorrect rollouts.
- **Explore and share:** browse failure cards, source traces and highlighted evidence in a local
  library, then reuse detectors on new runs or publish them to a library server you configure.
- **Delegate:** describe the goal to your coding agent and let the bundled
  [driver skill](https://github.com/NVIDIA/AutoFA/blob/main/agent-skills/autofa-driver/SKILL.md) set up, launch, monitor and explain the work.

## What it finds

The cause decides the fix: better training data, a different reward, a harness change or a corrected
benchmark. These results are from the [launch post](https://huggingface.co/blog/nvidia/autofa):

| Failure mode | Share of failures | What to fix |
|---|---|---|
| **Assumes every question has an answer.** When a chart gives no clean answer, the model picks one anyway. | 21% on CharXiv, 26% on BabyVision (Nemotron 3.5 Super VL) | **Training data:** add examples where the right answer is "none" or "cannot tell". |
| **Invents a rule the task never stated.** Where the spec is silent, the agent adds a stricter rule and defends it, even against its own tests. | 9 of 35 on DeepSWE (GLM-5.3) | **Training tasks:** include tasks with deliberate gaps in the spec. |
| **Penalized by a wrong reference answer.** | 11% on CharXiv (Nemotron 3.5 Super VL) | **The benchmark:** correct the answer key before trusting the score. |

Specific causes matter more than broad labels. On BabyVision, a broader taxonomy put 89% of
failures under "Observation failure". AutoFA split the same failures into misread layout or
structure (43%), objects or attributes (31%) and quantities (11%).

## Workflows

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NVIDIA/AutoFA/1b413ee879c3a8b0a9df350eaae8f739ba02483d/img/autofa-overview-dark.svg">
    <img src="https://raw.githubusercontent.com/NVIDIA/AutoFA/1b413ee879c3a8b0a9df350eaae8f739ba02483d/img/autofa-overview.svg" alt="AutoFA overview: NeMo Gym, Harbor and EvalRDL runs pass optional preflight cheating checks, then two complementary workflows follow: top-down taxonomy classification and bottom-up failure discovery (with optional efficiency metrics); optionally, one taxonomy category can be explored further with failure discovery. Results land in a browsable failure library, and a coding agent can drive every workflow." width="900">
  </picture>
</p>

| Workflow | What it answers | Start it with | Guide |
|---|---|---|---|
| **Preflight check: cheating** (runs first) | Did the agent look up the answer or tamper with the grader? | `autofa preflight cheating` | [Preflight cheating checks](https://github.com/NVIDIA/AutoFA/blob/main/docs/cheating-check.md) |
| **Failure discovery** | Which recurring mechanisms cause failures, and how many rollouts does each explain? | **New analysis**, `autofa run` | [Running an analysis](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md) · [Detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/detectors.md) |
| **Efficiency metrics** (alongside or after discovery) | How do correct and incorrect rollouts differ in tokens, context, turns, tools and estimated cost? | **Analysis settings > Analyses to run** | [Efficiency metrics](https://github.com/NVIDIA/AutoFA/blob/main/docs/efficiency.md) |
| **Taxonomy classification** | Which known failure mode does each failed rollout belong to? | **Classify failures by taxonomy**, `autofa classify` | [Taxonomy classification](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md) |
| **Rubric detection** | Is a versioned behavior criterion visibly present, independent of the evaluation outcome? | `autofa detect` | [Rubric detectors](https://github.com/NVIDIA/AutoFA/blob/main/docs/modular-detectors.md) |

Every workflow also runs from the command line. Discovery and taxonomy classification can also run
from a YAML batch config.

### Two lenses, one picture

Discovery and taxonomy classification answer different questions and work best together.

| | Failure discovery | Taxonomy classification |
|---|---|---|
| **Direction** | Bottom-up: patterns emerge from the data | Top-down: failures are mapped onto known categories |
| **Question** | *What keeps going wrong in this run?* | *How are failures distributed across known modes?* |
| **Output** | Reusable Python detectors with coverage and evidence | At most one failure mode per rollout, with cited events |
| **Best for** | New benchmarks, unknown mechanisms, regression detectors | Comparable breakdowns across models, harnesses and runs |

Use a taxonomy bucket as the starting cohort for
[discovery](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#continue-with-failure-discovery) to dig into one
category, and let discovery surface mechanisms that no taxonomy anticipated.

## Why you can check the findings

- **Labels cite evidence.** Classifications point to the trace events behind them. The judge can
  abstain, and missing evidence is recorded, never guessed.
- **Detectors are scored.** Each one is [measured](https://github.com/NVIDIA/AutoFA/blob/main/docs/metrics.md) on precision (normalized so
  benchmarks compare fairly), coverage, and adherence: whether flagged rollouts really show the
  claimed mechanism and, by default, whether it contributed to the failure. An independent agent
  session judges adherence on a sample.
- **The taxonomy is published and replaceable.** It extends Scale AI's
  [*Model or Harness?*](https://arxiv.org/abs/2607.28802) taxonomy, and you can
  [bring your own](https://github.com/NVIDIA/AutoFA/blob/main/docs/taxonomy-classification.md#judge-setup).
- **It has been compared with a simpler approach.** On the same 4,110 failed rollouts, separate
  runs on four benchmarks found 31 failure modes that met the quality bar; a one-pass coding agent
  held to the same criteria found 1. In one run pooling all four, the two tied overall: the
  one-pass agent covered more failures (63% against 53%), while AutoFA's claims held up better on
  review (0.88 against 0.75). [Read the evaluation](https://huggingface.co/blog/nvidia/autofa).

Treat diagnoses as well-supported hypotheses, not gold labels.

## Setup and configuration

### Working with your agent

Your agent asks before installing optional readers such as LibreOffice or audio and video support,
registers the `autofa-driver` skill and continues as your analysis driver: it helps choose models and
effort, picks the right workflow, monitors progress, and summarizes findings with suggested next
steps. Leave out the analysis goal to set up only. Later, invoke the skill directly with
`/autofa-driver` in Claude Code or `$autofa-driver` in Codex. See
[agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) and
[operating AutoFA through the driver](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) for monitoring, stopping
and cost reporting.

### Batch runs

For unattended or reproducible runs, describe the whole job in a YAML file and use
[batch mode](https://github.com/NVIDIA/AutoFA/blob/main/docs/workflows.md#batch-runs). The example's `evalrdl_url` is a placeholder, so point
it at your own run and set up an LLM endpoint first:

```bash
uv run --no-sync autofa run --config examples/run-configs/frontier-23859c40d27a4c84.yaml
```

### Models and endpoints

Bring your own models: Claude Code or Codex for agents, and any OpenAI-compatible endpoint for LLM
judges and LLM detectors. Configure the endpoint under **Settings > LLM endpoints**; if it needs a
key, store it as `LLM_API_KEY` in the project `.env`.
See [LLM endpoints](https://github.com/NVIDIA/AutoFA/blob/main/docs/llm-endpoints.md) and [configuration](https://github.com/NVIDIA/AutoFA/blob/main/docs/configuration.md).

## For AI agents

- **Setting up or operating AutoFA:** read [AGENTS.md](https://github.com/NVIDIA/AutoFA/blob/main/AGENTS.md), then the
  [driver skill](https://github.com/NVIDIA/AutoFA/blob/main/agent-skills/autofa-driver/SKILL.md).
- **Inputs:** local NeMo Gym and Harbor folders, or remote EvalRDL runs, with their traces, rewards
  and grader evidence. AutoFA analyzes completed evaluations; it does not run them.
- **Outputs:** at most one failure mode per classified rollout with cited events, reusable Python detectors
  with scores, and HTML reports.
- **Before running:** analysis makes model calls and sends selected trace content to the configured
  providers.

## Documentation

| Topic | Guide |
|---|---|
| Terms used throughout AutoFA | [Glossary](https://github.com/NVIDIA/AutoFA/blob/main/docs/glossary.md) |
| Example runs, ready-made reports and how to run them | [Tutorial](https://github.com/NVIDIA/AutoFA/blob/main/eval_data/README.md) |
| Agent-driven setup and operation | [Agent setup](https://github.com/NVIDIA/AutoFA/blob/main/docs/agent-setup.md) · [Driver supervision](https://github.com/NVIDIA/AutoFA/blob/main/docs/driver-supervision.md) · [Driver skill](https://github.com/NVIDIA/AutoFA/blob/main/agent-skills/autofa-driver/SKILL.md) |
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
