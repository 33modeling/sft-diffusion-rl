# 다음 계획: Planned Diffusion (2026-12-05 등록, 본실험 진행 중, 트리거 판정 전)

출처: Israel et al., "Planned Diffusion", ICLR 2026, arXiv 2510.18087 (https://arxiv.org/abs/2510.18087).
공식 코드·데이터는 공개되지 않았다. 아래 구현은 논문 설명을 보고 이 레포에서 새로 짰다 (`src/sdrl/planned.py`).

## 결론 먼저

- **언제 켜지나**: 둘 중 하나가 성립하면 큐가 자동으로 PD 작업을 붙인다. 명령은 그대로다 (`bash scripts/run.sh`, `status`, `report`).
  - T1: 0단계 게이트가 Dream에서도, 정답 조건 채우기(infilling)에서도 실패 (`pilot/final`의 `final.negative = true`). 바로 PD 0단계가 시작된다.
  - T2: 1차 연구(Qwen2.5-1.5B, MATH, seed 8)의 B·D·C′ GRPO 평가가 모두 끝났고, Holm 보정 뒤 H1 또는 H2가 지지되지 않음. 판정은 `report`와 같은 함수(`analysis.primary_family`)를 같은 평가 파일에 돌려서 한다.
  - 어느 트리거였는지는 `runs/sdrl/planned/trigger.json`에 값과 함께 남는다.
- **무엇이 바뀌나**: 본실험은 하나도 안 바뀐다. 기존 작업 3,150개(게이트 실패 상태 3,339개)의 id·의존·인자·추정 시간이 작업 단위로 같다 (`tests/test_planned.py`). PD 작업은 `planned/` 아래 새 id, 새 단계(PD annotate+SFT, PD pilot, PD generation, PD students), 새 연구 이름 `primary-pd`로만 붙는다.
- **가설** (한쪽 대응 t, seed 단위, α = 0.05):
  - H5a: RL 뒤 pass@1에서 B_PD > C′ — Holm {H5a, H5b}
  - H5b: RL 뒤 pass@1에서 B_PD > D — Holm {H5a, H5b}
  - H6: RL 전 문제당 서로 다른 풀이 방법 수(LLM 판정, H3과 같은 측정)에서 B_PD > C′
  - 기록만: B_PD vs B (pass@1), pass@k AUC (B_PD vs C′, D, 그리고 B_PD − A > −1점)
- **비용** (추정, 측정 아님): 합계 약 **778 GPU-시간**. 주석 달기+생성기 SFT 3.2, PD 0단계 91.8, PD 생성+선택 562.5, 학생 120.5. H100 32장이면 약 25시간 이상 (생성이 대부분).

## 왜 Planned Diffusion인가

Dream이 내는 다양성은 토큰 단위 샘플링 잡음에 가깝다 (TAPS, arXiv 2601.22629: diffusion 자체가 다양하지는 않다). 우리가 재는 것(H3)은 풀이 *방법*의 수다. Planned Diffusion은 한 모델이 먼저 자기회귀(AR)로 짧은 계획을 쓰고 — 각 부분의 주제 라벨과 길이 — 그 부분들을 masked diffusion으로 동시에 채운다. 수학에서는 계획의 주제 라벨이 곧 풀이 방법이다 ("factor quadratic", "apply Vieta"). 그래서 계획을 다르게 뽑으면 방법 단위 다양성이 나온다. 가설: 정답률을 맞춘 상태에서 PD 생성기가 C′보다 서로 다른 방법을 더 많이 내고, 그 풀이로 SFT한 학생이 GRPO 뒤 D와 C′를 이긴다.

논문 결과는 AlpacaEval뿐이다 (PD 49.17% LCWR vs AR 50%, 1.27–1.81배 빠름). 수학 결과는 없다. 주제 라벨이 중요했다 (주제 없는 변형 23%), 일반적인 주제는 반복을 낳았다. 그래서 주석 규칙에서 "step 1" 같은 라벨을 막는다.

## 무엇을 하나 (순서대로)

1. **주석** (`planned/annotate/math/shard00..14`): Qwen3-14B(판정 모델 그대로, thinking off, greedy)가 Dream 생성기 SFT 데이터(= `gen-sft/diffusion/math`가 쓴 MATH 참고 풀이)에 태그만 끼운다. 출력 형식은 `<async topic="라벨">원문 조각</async>`, 필요한 곳에만 `<sync/>`.
   - 버리는 경우: 태그를 지운 글이 원문과 다름(공백 정규화 비교), 태그 짝이 안 맞음, 조각 밖 글이 있음, 조각이 5단어 미만(마지막 조각만 예외), 라벨이 0개 또는 4단어 이상이거나 "step 2" 같은 일반 라벨, 조각이 Dream 토큰 200개 초과.
   - 길이 N(10토큰 단위, 1–20)은 주석기가 아니라 우리가 Dream 토크나이저 토큰 수로 계산한다.
   - 남은 비율을 기록한다. **50% 미만이면 멈추고** status에 "Planned Diffusion stopped: only … passed validation" 메시지가 뜬다.
2. **PD 생성기 학습** (`planned/gen-sft/math`): Dream 생성기와 같은 모델(Dream-v0-Instruct-7B; 논문은 Base), 같은 LoRA 설정·초기화 seed, 같은 업데이트 수. B와 공정하게 비교하려고 그렇게 했다.
   - 손실은 논문 식 10: (1/|Y|) [Σ 계획 토큰 CE + Σ 가린 본문 토큰 CE / t], t ~ U(0,1)을 시퀀스마다 하나, 계획 토큰은 가리지 않는다.
   - 주의 마스크: 계획은 causal, 본문은 같은 반복 안에서 서로 봄 (PD, 기본값; 자기 조각만 보는 PDSA도 구현), `<sync/>` 뒤는 앞의 모든 것을 본다.
   - 조각마다 0–10칸 채움 토큰을 seed 고정으로 넣고 10칸 단위로 올림한다 (논문의 stochastic PAD).
   - 태그는 새 토큰으로 추가하지 않고 기존 토큰 문자열로 쓴다. 이유: LoRA는 Linear 층만 학습·저장하므로 새 임베딩 행을 학습·저장할 수 없다. 세그먼트(계획 글, 각 태그, 각 조각)를 따로 토큰화해 이어 붙여서 학습과 샘플링의 토큰 경계가 같다.
3. **PD 0단계** (`planned/pilot/...`): 기존 예비 실험과 같은 200문제 × 16샘플, 같은 측정.
   - 격자: 계획 온도 {0.6, 1.0, 1.2} × 본문 온도 {0.2, 0.6}, top-p 0.95, 조각마다 매 스텝 한 칸(스텝 수 = 조각 길이), 조각 안에서 엔트로피 낮은 칸부터, float64 샘플링.
   - 선택 규칙도 같다: 기존 바닥(AR T=1.0 정답률 − 5점) 이상 중 방법 수 최다.
   - 게이트: C′(기존 `pilot/decide`의 AR′)보다 방법 수가 많으면 통과. **실패해도 본 비교는 돌리고 부정적 결과로 기록한다.**
4. **PD 생성** (`planned/gen/math/g1/shard000..467`): MATH 풀 전체, 문제당 16샘플, 고른 설정. 태그는 지우고 본문만 남긴다.
5. **새 교집합** (`planned/select/math/g1`): Dream, AR, AR′, PD 네 출처가 모두 검증된 서로 다른 정답 k=4개 이상인 문제. 선택 방식은 그대로.
   - 교집합에 PD를 넣으면 다른 조건의 데이터가 바뀌므로, 새 교집합에서 B, C′, D, B_PD를 **다시** 돌린다 (연구 `primary-pd`, 1차 과제·학생·seed 8개 그대로, SFT·GRPO·평가 동일).
   - B와 B_PD는 각자 2 epoch, C′와 D는 B_PD의 업데이트 수에 맞춘다.
   - A는 교집합을 쓰지 않아 다시 돌려도 똑같으므로 본실험 A를 그대로 쓴다.
   - 반복 연구(GSM8K, Qwen3, OLMo)와 25업데이트마다 추적은 다시 돌리지 않는다.

## 샘플러 (논문 Algorithm 1을 Dream에 맞춤)

- 반복마다 AR 모드: 마지막으로 쓴 위치의 hidden으로 다음 토큰을 뽑는다 (Dream은 위치 i−1이 i를 예측하는 AR shift를 유지하므로 causal 마스크에서 그대로 다음 토큰 예측이 된다).
  계획 글이 `<sync/>`나 `<eos/>`로 끝나면 계획을 파싱한다 (`<promise><topic>라벨</topic>N</promise>` 반복).
- 각 약속마다 `<async>` + 마스크 10N칸 + `</async>`를 쓰고 조각들을 동시에 채운다. 다 채우면 `<sync/>`였으면 다음 계획, `<eos/>`였으면 끝.
- 논문과 다른 점 하나: 논문은 `<sync/>`를 본문 뒤에 두는데, 여기서는 반복 종료 표시(`<sync/>` / `<eos/>`)를 계획 끝에 AR이 쓴다. 다음 계획이 있는지를 AR 부분이 정한다는 점만 다르고 의미(뒤 글은 앞 조각을 모두 본다, 조각이 끝난 뒤 계획 재개)는 같다.
- 계획이 파싱 안 되거나, 한 반복의 계획이 256토큰을 넘거나, 전체가 생성 길이(512)를 넘으면 미완성으로 기록한다 (검증 실패 → SFT에 안 씀). 계획 글은 `plans.jsonl`에 남는다.

## 비용 표 (GPU-시간, 추정)

| 단계 | 작업 수 | GPU-시간 | 근거 |
|---|---|---|---|
| 트리거·주석·PD 생성기 SFT | 17 | 3.2 | Qwen3-14B 1,000풀이당 0.2h(7B AR 속도 × 2 × 길이 1.4), Dream SFT × 1.1 |
| PD 0단계 (6설정 × 8샤드, 판정 6) | 55 | 91.8 | Dream 샘플링 속도 × 1.2 (스텝 수는 비슷, 계획 디코딩과 행별 마스크 추가) |
| PD 생성 468샤드 + 선택 | 469 | 562.5 | 7,479문제 × 16샘플 × 4.7h/1,000 |
| 학생 B·C′·D·B_PD × 8 seed (SFT, 평가 2회, 판정 2회, GRPO) | 192 | 120.5 | 본실험과 같은 공식 |
| 합계 | 733 | 778.1 | `configs/main.json` "planned.estimates_hours" |

실측이 쌓이면 status가 측정/계획 비율로 남은 시간을 고친다.

## 확인 안 된 것

- 실제 Dream-7B + PD 샘플러·손실은 GPU에서 한 번도 돌려보지 않았다 (로컬은 작은 무작위 모델 CPU 테스트만). 첫 PD 작업에서 메모리(행별 [B,1,L,L] 마스크)와 속도를 확인해야 한다.
- Qwen3-14B가 원문을 바꾸지 않고 태그를 끼우는 비율은 모른다. 50% 미만이면 등록대로 멈춘다.
- Instruct 모델에 LoRA만으로 계획 형식을 배우는지 모른다 (논문은 Base 전체 미세조정).

## 코드·등록 위치

- 설정 `configs/main.json` "planned", 등록 `configs/prereg.json` "planned_diffusion", 설계 사본 `docs/DESIGN.md` Part 5.
- 코드 `src/sdrl/planned.py`, `src/sdrl/grid.py` (Planned Diffusion 절), `src/sdrl/train.py` (objective "planned"), `src/sdrl/analysis.py` (`planned_analysis`, 보고서 절), `src/sdrl/status.py` (PD 단계 이름).
- 테스트 `tests/test_planned.py`, `tests/test_planned_e2e.py`.

## 변경 2026-12-19: 주석 프롬프트 pd-annotate-v2

- **무엇이 있었나**: H100에서 pd-annotate-v1로 MATH 6,828문제를 주석한 결과 1,743개(25.5%)만 남아 등록된 50% 기준에 못 미쳐 `planned/gen-sft/math`가 PlannedStop으로 멈췄다. 버린 이유는 원문이 바뀜(text changed) 3,795개(55%), 주제 단어 수 초과 1,081개(16%), 조각 단어 수 186개, 형식·길이 21개였다.
- **원인**: v1은 Qwen3-14B에게 풀이를 한 글자도 바꾸지 말고 베끼며 태그만 넣으라고 했다. 긴 풀이를 그대로 베끼는 일을 모델이 지키지 못했다.
- **바꾼 것**: v2는 풀이를 베끼게 하지 않는다. 코드가 풀이를 공백에서만 문장 단위로 나눠 번호를 붙이고(수식 `$..$`, `$$..$$`, `\[..\]`, `\begin..\end` 안에서는 나누지 않음), 모델은 `1-3: 라벨`과 `SYNC` 줄만 쓴다. 코드가 원문 문장으로 v1 형식 주석을 만든다. 그래서 원문이 바뀌는 일은 생길 수 없다. 거절된 주석은 거절 이유를 붙여 한 번 더 묻는다.
- **바꾸지 않은 것**: 검증 규칙(주제 1–3단어·일반 라벨 금지, 조각 5단어 이상, 조각 200 Dream 토큰 이하, N은 코드가 계산)과 50% 중단 기준, 주석 모델(Qwen3-14B, thinking off, greedy)은 등록 그대로다.
- **다시 돌리기**: 기존 `bash scripts/run.sh` 그대로. prompt_version이 v1인 `planned/annotate/*` 완료 기록은 끝나지 않은 것으로 보고 다시 만든다(옛 partial 행도 버림). 실패 기록은 run.sh 시작 때 초기화된다.
