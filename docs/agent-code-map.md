<!-- repo-navigation:begin -->
## 에이전트 작업 가이드 · sft-diffusion-rl

- 학습 단계별로 데이터 분할, 초기 체크포인트, 시드와 평가 예산을 고정한다. 작은 입력에서 마스킹과 손실 집계를 먼저 대조한다. 사전 등록 조건을 결과에 맞춰 수정하지 않는다. 그림을 바꾸면 원시 지표와 축의 단위를 함께 확인한다.
- 위의 프로젝트별 규칙을 먼저 따른다. 아래 내용은 코드 탐색과 변경 검증을 위한 보충 지침이다.
- 작업 전 읽을 문서 · `README.md`, `docs/DESIGN.md`, `docs/DESIGN-v0.3.md`, `docs/DESIGN-v0.4.md`.

### 변경 지점 찾기

- 환경·빌드 설정 · `pytest.ini`. 버전과 작업 디렉터리를 확인하고 기존 잠금 파일을 유지한다.
- 명령 진입 — `src/sdrl/cli.py` · `main`, `status_text`, `visible_gpus`, `say` · `argparse`, `torch`, `json.dump`
- 데이터 — `src/sdrl/data.py` · `fetch`, `eval_questions`, `build`, `build_calibration` · `fetch`, `json.dump`, `write_text`
- `src/sdrl/models.py` · `download`, `downloads`, `cache`, `_name` · `subprocess`, `json.dump`, `write_text`
- 학습 — `src/sdrl/train.py` · `step`, `save_adapter`, `start`, `load_adapter` · `torch`
- 작업 배정·고장 GPU 처리 — `src/sdrl/grid.py` · `_run_queue`, `next_task`, `Health`, `StallWatch`, `_rest`; `src/sdrl/lease.py` · `left_to_others` · 테스트 `tests/test_broken_gpu.py`
- sft-diffusion-v1.0 — `src/sdrl/v10.py` · `v10_tasks`, `run_decide`, `run_select`, `analysis`, `text` · 설정 `configs/v10.json`, 등록 `configs/prereg.json`의 `v10`(세 파일과 설계 문서의 sha256 포함. 고치면 해시도 갱신)
- v1.0 생성기 래퍼 — `src/sdrl/nemotron.py` · `NemotronRuntime`, `check_api`, `engine` · 대역 `tests/fixtures/fake_nemotron.py`
- 자료·설정 — `configs/main.json` · `runs`, `eval_set`, `sequences_per_update`, `updates`
- 자료·설정 — `configs/prereg.json` · `steps`, `sft_checkpoint`, `evaluation`, `problems`
- `scripts/run.sh` · `setup`, `setup_python`, `check_data`, `prefetch` · `fetch`, `torch`, `pytest`
- 명령 진입 — `src/sdrl/__main__.py`

### 함께 추적할 참조

- `src/sdrl/cli.py`에서 참조하는 경로 · `src/sdrl/grid.py`, `src/sdrl/prompts.py`, `src/sdrl/data.py`, `src/sdrl/lease.py`.
- `src/sdrl/data.py`에서 참조하는 경로 · `src/sdrl/util.py`, `src/sdrl/scoring.py`.
- `src/sdrl/train.py`에서 참조하는 경로 · `src/sdrl/util.py`, `src/sdrl/diffusion.py`, `src/sdrl/planned.py`.
- `configs/main.json`에서 참조하는 경로 · `data/processed/processed.json`, `data/processed/manifest.json`, `data/calibration/approaches.json`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `configs/h100.json`, `configs/main.json`, `configs/prereg.json`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

### 작업 순서와 회귀 기준

- `src/sdrl/cli.py`의 `main` 본문에서 `visible_gpus`, `status_text` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `src/sdrl/data.py`의 `build` 본문에서 `read_parquet`, `fetch`, `math_item`, `math500_item` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `src/sdrl/models.py`의 `download` 본문에서 `ready`, `state_dir`, `_name`, `_take` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `src/sdrl/data.py` · 느린 응답, 실패 응답, 이전 요청이 나중에 도착한 경우를 대역으로 확인한다. 외부 연결 없이 재현 가능하게 한다.
- `src/sdrl/cli.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.
- `src/sdrl/cli.py` · 장치와 자료형, 배치 축을 명시하고 작은 고정 예제에서 수치 허용 오차를 정한다.

### 검증과 인계

- `tests/test_local_models.py` 검토할 사례 · `test_local_copy`, `test_status_models`.
- `tests/test_cli.py` 검토할 사례 · `test_compile_and_cli`, `test_data_manifest_pools_and_overlap`.
- `tests/test_gem.py` 검토할 사례 · `test_hand_checked_toy`, `test_runtime_gem_losses_and_sft_step`.
- `tests/test_v10.py` 검토할 사례 · `test_gate_passes_and_the_whole_block_runs_in_order`, `test_gate_fails_no_diffusion_generation_and_negative_record`, `test_killed_generation_shard_continues_with_the_same_rows`, `test_blocked_generator_leaves_the_queue_and_is_shown`.
- 빠른 구문 검사 · `python3 -m py_compile src/sdrl/cli.py`, `python3 -m py_compile src/sdrl/data.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 검사 후보 · `tests/test_local_models.py` — `test_local_copy`, `test_status_models`.
- 검사 후보 · `tests/test_figure_export.py` — `curve`, `table`.
- 검사 후보 · `tests/test_cli.py` — `test_compile_and_cli`, `test_data_manifest_pools_and_overlap`.
- 검사 후보 · `tests/test_gem.py` — `test_hand_checked_toy`, `test_runtime_gem_losses_and_sft_step`.
- 좁은 범위로 재현할 때는 테스트의 사전 조건과 외부 의존성을 먼저 읽고 `python3 -m pytest -q tests/test_v03.py`, `python3 -m pytest -q tests/test_v04.py` 중 해당하는 명령을 선택한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
