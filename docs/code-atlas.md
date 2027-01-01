# sft-diffusion-rl · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `b6bd73a629`](https://github.com/33modeling/sft-diffusion-rl/tree/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74)

Selected 105 of 105 candidate files. Links open that exact revision. This is a static analysis.

![sft-diffusion-rl · Source evidence](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/sdrl/cli.py:70`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L70) · `read_json` [`src/sdrl/train.py:49`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py#L49)
- **Process** · `process` [`src/sdrl/cli.py:4`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L4) · `updates` [`src/sdrl/train.py:31`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py#L31)
- **Storage** · `write_text` [`src/sdrl/cli.py:129`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L129) · `write_text` [`src/sdrl/v10.py:1130`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/v10.py#L1130)
- **Output** · `print` [`src/sdrl/cli.py:15`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L15) · `print` [`scripts/run.sh:105`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/scripts/run.sh#L105)

## 02 · Call sequence

[`src/sdrl/cli.py:44`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L44) · `main` · Call sites

1. [`ArgumentParser:45`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L45)
2. [`add_argument:46`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L46)
3. [`add_subparsers:48`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L48)
4. [`add_parser:49`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L49)
5. [`parse_args:70`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L70)
6. [`dumps:74`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L74)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/sdrl/util.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/util.py)** · Dependents 70 · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/analysis.py), [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py), [`src/sdrl/judge.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/judge.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py) …
- **[`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py)** · Dependents 62 · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/analysis.py), [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py), [`src/sdrl/operations.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/operations.py), [`src/sdrl/paperdata.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/paperdata.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py) …
- **[`src/sdrl/__init__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/__init__.py)** · Dependents 32 · [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_broken_gpu.py), [`tests/test_cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py) …
  - Tests · [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_broken_gpu.py) …
- **[`src/sdrl/lease.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/lease.py)** · Dependents 67 · [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py), [`src/sdrl/models.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/models.py), [`src/sdrl/status.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/status.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py) …
- **[`src/sdrl/measure.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/measure.py)** · Dependents 62 · [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py), [`src/sdrl/operations.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/operations.py), [`src/sdrl/v04.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/v04.py), [`src/sdrl/v05.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/v05.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `fetch` [`src/sdrl/data.py:65`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py#L65)

- [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py) → imports [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py) · imports [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py) · imports [`src/sdrl/lease.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/lease.py)
- [`src/sdrl/train.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/train.py) → imports [`src/sdrl/h100_ops.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/h100_ops.py) · imports [`src/sdrl/operations.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/operations.py) · imports [`src/sdrl/recovery.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/recovery.py)
- [`src/sdrl/__main__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/__main__.py) → imports [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py)
- [`main:44`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L44) → calls [`status_text:39`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L39) · calls [`visible_gpus:28`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L28) · calls [`say:174`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L174)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/sdrl/cli.py:129`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L129) · `write_text` [`src/sdrl/v10.py:1130`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/v10.py#L1130)

## 07 · Build and release

No recognized build or release configuration. See the [README](../README.md) for manual steps.

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

51 candidate test files · 33 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`tests/conftest.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py), [`tests/fake_gpu/torch/__init__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/fake_gpu/torch/__init__.py), [`tests/fake_gpu/torch/distributed/__init__.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/fake_gpu/torch/distributed/__init__.py), [`tests/paper_fixture.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/paper_fixture.py), [`tests/test_analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_analysis.py), [`tests/test_broken_gpu.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_broken_gpu.py), [`tests/test_cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py), [`tests/test_diffusion_loss.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_diffusion_loss.py) …

- [`tests/conftest.py:101`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py#L101) → [`src/sdrl/util.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/util.py)
- [`tests/conftest.py:103`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py#L103) → [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py)
- [`tests/conftest.py:128`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/conftest.py#L128) → [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py)
- [`tests/test_cli.py:14`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py#L14) → [`src/sdrl/cli.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py)
- [`tests/test_cli.py:29`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py#L29) → [`src/sdrl/data.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/data.py)
- [`tests/test_cli.py:30`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/tests/test_cli.py#L30) → [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py)

## 10 · Maintenance review

1 reference cycles (strongly connected groups) · 1 byte-identical file groups of at least 1 KiB.

- Cycle · [`src/sdrl/analysis.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/analysis.py), [`src/sdrl/grid.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py), [`src/sdrl/judge.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/judge.py), [`src/sdrl/measure.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/measure.py), [`src/sdrl/operations.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/operations.py), [`src/sdrl/paperdata.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/paperdata.py) …
- Identical · [`scripts/h100/gpu_check.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/scripts/h100/gpu_check.py), [`src/sdrl/gpu_check.py`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/gpu_check.py)

Of 1207 named Python and JS/TS functions, 18 exceed 80 lines and 98 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`_run_queue:1220`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py#L1220) (194) · [`main:44`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/cli.py#L44) (188) · [`text:522`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/paperdata.py#L522) (179)
- Branch score · [`task_model:220`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/status.py#L220) (90) · [`_run_queue:1220`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/grid.py#L1220) (74) · [`text:1574`](https://github.com/33modeling/sft-diffusion-rl/blob/b6bd73a62929e7a674850eb1f6e9ca3c2b4ded74/src/sdrl/v10.py#L1574) (71)
