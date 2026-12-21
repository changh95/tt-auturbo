# `tt-auturbo` — Model-Specific Bare-Metal Compiler & Formal Verifier for Low-Latency Edge AI on Tenstorrent

> **한 줄 요약**: PyTorch / ONNX 모델을 입력받아 **단일 칩 · Batch=1 · 정적 셰이프 · 최저 지연시간(Lowest Latency)**에 특화된 `tt-lab`급 베어메탈 LLK/펌웨어를 자동 컴파일·최적화하고, **Rattle + AnTT 형식 검증**과 **Bit-Exact Device Proxy + `ttsim-race`**로 칩 행(hang)·메모리 오염·수치 오차를 컴파일 타임에 차단하는 모델 전용 컴파일러.
>
> **1차 타겟**: Tenstorrent **Blackhole p150 (p150b)** 단일 카드  
> **확장 전제**: `TargetSpec` + `BackendEmitter` 하드웨어 추상화를 통해 향후 Wormhole(n150/n300), Blackhole(p100/p300), 차세대 TT ASIC으로 타겟 확장

---

## 1. 배경 및 문제 정의

### 1.1 왜 기존 범용 컴파일러(TT-Forge / 범용 TT-NN)는 한계가 명확한가
범용 AI 컴파일러가 LLM을 포함한 모든 워크로드를 단일 파이프라인으로 포괄하려 할 때 구조적 병목이 발생한다.
- **상충하는 목적함수**: LLM 서빙은 사용자마다 `TTFT` vs `TPOT`, 동적 배치 크기, 가변 시퀀스 길이, KV 캐시 페이징 요구사항이 달라 단일 최적화 기준을 세우기 어렵다.
- **탐색 공간 폭발**: `n150 / n300 / p150 / QuietBox / LoudBox / Galaxy` 등 이기종 멀티칩·이더넷 CCL 토폴로지까지 동시에 다루면 스케줄 탐색 공간이 기하급수적으로 커진다.
- **프레임워크 디스패치 오버헤드**: `tt-nn` 연산 단위 호출과 호스트↔디바이스 간 반복 디스패치, 레이어 간 DRAM 왕복이 `batch=1` 초저지연 구간에서 실행 시간의 지배적 비중을 차지한다.

### 1.2 왜 `Single Chip + Batch=1 + Lowest Latency` + `tt-lab`급 베어메탈인가
자율주행(Autoware: CenterPoint, BEVDet, YOLOX, StreamPETR, Diffusion Planner 등)과 로보틱스(VLA: Pi-0.5, ACT, Diffusion Policy 등)는 조건이 완전히 다르다.
1. **명확한 단일 목적함수**: 처리량(throughput) 타협 없이 **단일 프레임 엔드투엔드 지연시간(Critical-Path Latency) 최소화**와 **결정적 실행(Zero Runtime Allocation, Bounded Execution)** 하나만 최적화한다.
2. **컴파일 타임 정적 확정**: 입력 해상도, 토큰 수, 포인트/복셀 상한, 32×32 타일 수, L1 주소 맵, NoC 전송 경로가 컴파일 시점에 100% 정적으로 확정된다.
3. **실증된 베어메탈 성능 격차**: 실제 Blackhole p150b에서 `lerobot/pi05_base`(3.6B VLA, 2-cam, batch=1)를 측정·설계한 결과:
   - 초기 `tt-nn` fused trace: **128.9 ms**
   - 수작업 `tt-metal` `generic_op` 3-메가커널: **54.92 ms**
   - 베어메탈 `tt-lab-pi05` 펌웨어(Zero `tt-metal`, Persistent L1 KV + L1-Pinned Weights + 3-TRISC 2D-SUMMA): **29.5–36.5 ms (`default` BFP8)** / **25.0–31.0 ms (`fast` BFP4)** — `tt-nn` 대비 **4–5×**, 수작업 `tt-metal` 메가커널 대비 **1.8–2.2×** 향상.
4. **핵심 병목은 엔지니어링 생산성과 안전성**: 지금까지는 `tt-lab`급 베어메탈 펌웨어를 모델마다 수만 줄의 BRISC/NCRISC/3-TRISC/SFPU 코드와 정적 L1 맵, 호스트 프록시로 수작업 작성해야 했다. 게다가 Blackhole 실리콘은 `NIU_MST_REQS_OUTSTANDING_ID` 읽기 완료 레이스, 오버레이 `icache` 미무효화, CB/TRISC 동기화 오류 등 한 줄 실수로 카드 행이나 조용한 수치 깨짐을 일으킨다.

### 1.3 `tt-auturbo`의 해법
`tt-auturbo`는 두 축을 결합한다.
1. **`tt-lab`급 베어메탈 코드 자동 합성**: PyTorch/ONNX → 정적 Primitive IR → 단일 칩 `batch=1` 지연시간 최적화기 → 모델 전용 영속 펌웨어(BRISC/NCRISC/3-TRISC/SFPU) + Bit-Exact Host Proxy + 가중치 패커 + Zero-`tt-metal` 호스트 런타임 **4종 아티팩트 동시 생성**.
2. **Rattle + AnTT 기반 번역 검증(Translation Validation)**: Rattle 컴파일러의 O3 백엔드(`check_alloc`)와 `examples/zlib`에서 입증된 **"비신뢰 최적화 탐색기 + 형식 검증된 번역 검증기"** 구조를 도입한다. 스케줄링·메모리 패킹 휴리스틱은 자유롭게 공격적으로 탐색하고, **출력된 LLK 스케줄과 L1 맵·NoC/CB 프로토콜을 펌웨어 방출 전에 Rattle+AnTT로 수학적으로 검증**하여 칩 행과 메모리 오염을 원천 차단한다.

---

## 2. 하드웨어 추상화(`TargetSpec`) 및 1차 타겟: Blackhole p150

### 2.1 하드웨어 확장성을 위한 계층 분리
지금은 **Blackhole p150 단일 구현**에 집중하되, 추후 하드웨어 추가 시 프론트엔드·IR·최적화 엔진·핵심 검증기를 건드리지 않도록 모든 칩 종속성을 `targets/<chip>/` 아래 `TargetSpec` + `TargetRules` + `BackendEmitter`로 격리한다.

| 추상화 인터페이스 | 책임 | Blackhole p150 구현 | 향후 확장 대상 (Phase 5+) |
|---|---|---|---|
| `TargetSpec` | 물리 토폴로지·메모리·대역폭·포맷 파라미터 (정적 데이터) | 12×10=120 tiles, 1.5 MiB L1, 8 GDDR6, 1.35 GHz | Wormhole n150/n300, BH p100/p300, 차세대 TT ASIC |
| `CostModel` | FPU/SFPU/NoC/DRAM 사이클 추정식 및 실측 캘리브레이션 계수 | BH LoFi/HiFi2/HiFi3, 2D-SUMMA, NoC0/1 모델 | 칩별 사이클 테이블 교체 |
| `SiliconHazardModel` (AnTT) | 하드웨어 메모리 순서·레이스·정렬·캐시 규칙 (검증기 입력) | BH NoC read-landing race, `RISCV_IC_INVALIDATE`, SYS-1419, SFPU 인터락 | 세대별 하드웨어 제약 규칙 추가/완화 |
| `BackendEmitter` | `AT-Schedule` → 실제 RISC-V 펌웨어·`.sfpu`·링커 스크립트·KMD 런타임 방출 | BH RISC-V (`brisc`/`ncrisc`/`trisc0..2`) + SFPI 8.2.0 + `/dev/tenstorrent` | 타겟별 ISA/LLK/런타임 백엔드 플러그인 |

> **설계 원칙**: `AT-Graph`와 `AT-Schedule` 코어 IR에는 절대 `120`, `0x180000`, `12x10` 같은 p150 상수를 하드코딩하지 않는다. 모든 그리드 크기·주소 경계·하베스팅 좌표 변환은 `TargetSpec` 파라미터로 주입되며, AnTT 검증 정리도 `TargetSpec`을 매개변수로 받는다.

### 2.2 1차 타겟 상세: Blackhole p150 (p150b)

#### 물리 파라미터
- **컴퓨트 그리드**: `12 × 10 = 120` usable Tensix 타일 (하베스팅 대응: 논리 `(r, c)` ↔ 물리 NoC 좌표 매핑은 스타트업 시 동적 해석, `TTLAB_EXTRA_HARVEST` 호환)
- **클럭**: `1.35 GHz` AICLK
- **온칩 L1 SRAM**: 타일당 **`1,536 KiB` (`0x000000 .. 0x180000`)**, 칩 전체 **`180 MiB`**
- **외부 DRAM**: 8 GDDR6 채널, 피크 `512 GB/s` / 실효 `~440 GB/s`, 120타일 ↔ DRAM 엔드포인트 Hungarian 최단 거리 매핑
- **타일 내부 프로세서**: 5 RISC-V (`BRISC`, `NCRISC`, `TRISC0`(Unpack), `TRISC1`(Math), `TRISC2`(Pack)) + FPU(Matrix/Vector) + SFPU(SIMD) + Dual NoC (`NoC0` / `NoC1`)
- **지원 정밀도 및 Fidelity**: `FP32`(누적/호스트), `BF16`, `BFP8_b`, `BFP4_b` / `LoFi`(1-phase), `HiFi2`(2-phase), `HiFi3`(3-phase), `HiFi4`(4-phase)
- **호스트 인터페이스**: `tt-metal` 미사용, 직접 `/dev/tenstorrent` KMD ioctl (`PIN_PAGES`, BAR0/BAR4 WC, TLB 201 회피, 1 GiB hugepage DMA)

#### 반드시 컴파일러와 검증기에 내재화할 Blackhole 실리콘 규칙 (실전 교훈 반영)
`tt-models` / `tt-lab` 개발 중 실제 실리콘에서 칩 행과 데이터 깨짐을 유발했던 규칙을 **컴파일러 불변식**으로 승격한다.
1. **NoC 읽기 완료 레이스 (Design A 강제)**: Blackhole 실리콘에서 `NIU_MST_REQS_OUTSTANDING_ID == 0`은 읽기 응답이 L1에 완전히 착지했음을 보장하지 않는다(`3~20%` 확률로 stale 데이터 포워딩). L1으로 읽은 데이터를 소비·포워딩하기 전 반드시 `NIU_MST_RD_RESP_RECEIVED` 기반 글로벌 착지 배리어(또는 order-independent 더블 버퍼 배치 가드)를 삽입·증명한다.
2. **런타임 코드 오버레이 시 `icache` 무효화**: L1 코드 영역을 런타임에 교체할 때 점프 전 반드시 `RISCV_IC_INVALIDATE`에 기록한다.
3. **DRAM 요청 최소 크기 (SYS-1419)**: 모든 DRAM 읽기/쓰기 요청은 `>= 2 KiB` 이상으로 정렬·병합하며, 소형 페이지 ROW_MAJOR 전송을 금지한다.
4. **CB 단일 생산자 규칙**: 하나의 Circular Buffer는 정확히 하나의 생산자 RISC만 push한다(`tiles_received` 절대 카운트 덮어쓰기 행 방지).
5. **TRISC 3-코어 루프 동기화**: `TRISC0/1/2`는 스레드 로컬 조건으로 조기 탈출하지 않고 동일한 반복 횟수를 실행하며, 모든 대기 루프(BRISC/NCRISC/TRISC)에 유계 타임아웃 및 Section D fail-stop 슬롯을 배치한다.
6. **안전한 NoC 멀티캐스트**: 비확인(unacknowledged) linked multicast 및 그리드 전역 중첩 multicast all-gather를 금지하고, 검증된 단일 소스 멀티캐스트 또는 유니캐스트 루프만 생성한다.
7. **RISC-V 및 SFPU 기계 제약**: BRISC/NCRISC/TRISC 스택 상한(`<= 7,168 B`), 금지 FP 명령어(`fdiv`, `fsqrt`, `fcvt.w.s.*rtz`) 0건, Blackhole SFPU 파이프라인 인터락 해저드 0건, ARC scratch 영역(`0x10..0x1F`) 보존.

---

## 3. 전체 컴파일러 아키텍처 (5-Stage Pipeline)

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 1: Frontend Ingestion & Pre-Quantization Folding (Python 얇은 계층) │
│  • PyTorch (torch.export / FX) 또는 ONNX + ModelConfig (batch=1 고정)     │
│  • 정적 셰이프 전파, 죽은 분기/미사용 레이어 제거 (예: pi0.5 L17 MLP)       │
│  • FP32 대수적 폴딩: Norm→Linear, 1/sqrt(dh), PatchBias+PosEmb, TimeMLP  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ at_graph.bin (정적 SSA Primitive IR)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2: AT-Graph (Hardware-Agnostic Primitive Tensor IR)               │
│  • ~20개 정규화 Primitive Op + 정적 텐서 셰이프/데이터타입/정밀도 정책     │
│  • 연산 그래프 수준 퓨전 패턴 인식 (MatMul+Bias+Act, FlashAttn, AdaRMS)    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ TargetSpec(blackhole_p150)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3: AT-Turbo Optimizer (비신뢰 초저지연 탐색·스케줄링 엔진)          │
│  ① Stage 분할 & Persistent L1 메모리 플래너 (1,536 KiB/tile 정적 패킹)    │
│     - L1-Pinned Hot Weights 우선순위 배치 (재사용 횟수 × 바이트 가중치)    │
│     - Cross-Stage Persistent Handoff / KV Cache L1 상주                  │
│     - 48 KiB 런타임 코드 오버레이 슬롯 자동 분할 (필요 시)                 │
│  ② LLK 매크로 커널 템플릿 매핑 & 에필로그 퓨전                            │
│     - 2D-SUMMA GEMM / Strip GEMM / Width-Sharded GEMV / L1 FlashAttn     │
│     - Im2Col+GEMM Conv2d / Voxel-Pillar Ops / Fused SFPU Epilogues       │
│  ③ Dual-NoC (NoC0 Read / NoC1 Write) + Hungarian DRAM 뱅크 매핑          │
│  ④ 레이어별 정밀도(BF16/BFP8/BFP4)·Fidelity(LoFi/HiFi2/3) 자동 할당       │
│  ⑤ 분석적 비용 모델 + ttsim 프로파일 + p150 ab.py 피드백 탐색 루프         │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ AT-Schedule IR (코어별 스케줄 + L1 맵)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 4: AT-Verify (Rattle + AnTT 형식 검증 & 정적 안전 게이트)           │
│  • [형식 증명] L1/DRAM 생존 구간 비겹침 · ≤1,536 KiB · 정렬 · ≥2 KiB DRAM  │
│  • [형식 증명] Blackhole NoC Read-Landing Guard (Design A) 전수 검증      │
│  • [형식 증명] CB 단일 생산자 · TRISC 반복 일치 · 교차 타일 데드락 부재     │
│  • [형식 증명] 32×32 타일화·샤딩·2D-SUMMA·에필로그 퓨전 텐서 의미 동치성   │
│  • [정적 게이트] ELF 스택(≤7 KiB), TP, 금지 FP, SFPU 인터락 해저드 0건     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ 검증 통과(Verdict)된 AT-Schedule
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 5: AT-Emit (4종 Lockstep 아티팩트 자동 생성 — tt-lab 스타일)        │
│  1. Bare-Metal Firmware: BRISC + NCRISC + 3-TRISC + .sfpu + linker .ld  │
│  2. Bit-Exact Host Device Proxy: 동일 타일·양자화·누적 순서 재현 (--check) │
│  3. Weight Packer (.ttimg): 사전 폴딩 + 타일 스위즐 + Hungarian 뱅크 매핑 │
│  4. Zero-tt-metal Host Runtime & Server: KMD/ttsim/bench/HTTP/ROS2 브리지│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 핵심 모듈별 상세 설계

### 4.1 Stage 1–2: `AT-Graph` Primitive Op 세트 (자율주행·로보틱스 특화)
ONNX의 180+ 연산을 전부 직접 낮추지 않고, 프론트엔드 정규화 패스에서 **~20개 정적 Primitive Op**로 축약한다.

| 카테고리 | Primitive Ops | 커버하는 자율주행/로보틱스 패턴 |
|---|---|---|
| **행렬 / 공간** | `MatMul`, `BatchMatMul`, `Im2Col`, `Col2Im`, `DepthwiseConv2d` | Linear, MLP, Conv2d(Im2Col+MatMul 하강), PatchEmbed, Conv1d(Diffusion Policy) |
| **어텐션** | `ScaledDotProductAttn` (mask/causal/cross/MQA/GQA 속성) | SigLIP, ViT, BEVFormer, StreamPETR, PaliGemma, Pi-0.5 Action Expert |
| **정규화 / 위치** | `LayerNorm`, `RMSNorm`, `AdaRMSNorm`, `GroupNorm`, `RoPE` | Transformer, Vision Encoder, Diffusion conditioning (`time_mlp` 사전 계산) |
| **원소별 / 활성** | `Add`, `Sub`, `Mul`, `Div`, `Fma`, `GeLU`, `SiLU`, `ReLU`, `GeGLU`, `SwiGLU`, `Exp`, `Rsqrt`, `Clamp` | Residual, Fused Epilogue, Euler/DDIM step (`x_t += dt * v_t`), SFPU 합성 |
| **축소 / 확률** | `ReduceSum`, `ReduceMax`, `Softmax`, `TopK` | Attention, Argmax, Anchor/Proposal 선택, MoE 라우팅 |
| **구조 / 3D LiDAR** | `Reshape`, `Transpose`, `Concat`, `Slice`, `Pad`, `Gather`, `ScatterMax`, `ScatterMean` | PointPillars / CenterPoint / FRNet 필라 인코딩 및 BEV 스캐터 |

#### 오프라인 컴파일러 핵심 원리: 4-패밀리 직교 기저(Orthogonal Basis)
수많은 자율주행·로보틱스 모델마다 수작업 커널을 늘리는 대신, 모든 신경망 연산을 **Blackhole 하드웨어의 4개 직교 실행 패밀리**로 분해하여 오프라인 원클릭 컴파일이 수렴하도록 설계한다.
1. **Family 1 — FPU Contraction Engine (수축 엔진)**: `Linear`, `MatMul`, `BatchMatMul`, `Conv1d`/`Conv2d`(Im2Col 하강), `Q@K^T`/`P@V`를 2종의 범용 타일 수축 스케줄(`STRIP_MM` for `M <= 64`, `2D-SUMMA GEMM` for `M > 64`)로 통일한다.
2. **Family 2 — Programmable 32-Lane SFPU DAG Compiler (`emitter/sfpu_codegen.py`)**: 임의의 원소별 연산/활성화/에필로그 DAG(`GELU`, `SiLU`, `ReLU`, `HardSwish`, `LeakyReLU`, `Clamp`, `Scale`, `GeGLU`, `SwiGLU`, `Residual`)를 Blackhole 32-lane `.sfpu` 하드웨어 코드 + 비트 일치 호스트 프록시로 **자동 동시 합성**한다(새 활성화 함수에 수작업 커널 불필요).
3. **Family 3 — Reduction / Norm / Attention Engine**: `LayerNorm`/`RMSNorm`/`GroupNorm`(`BatchNorm`은 FP32 폴딩으로 소멸), `ReduceSum`/`ReduceMax`/`Softmax`, 단일 매개변수화 `L1 FlashAttention`(BiDir/Causal/Cross/MQA/GQA).
4. **Family 4 — Data Movement & 3D/BEV Sparse Primitives + Host Partitioning**: 레이아웃 변환(`Reshape`/`Transpose`/`Slice`/`Concat`/`Upsample`), 자율주행 특화 3종(`GridSample`, `ScatterMax`/`ScatterMean`, `TopK`). 진정한 동적 후처리(NMS 등)는 그래프 파티셔너가 Device Subgraph + Zero-Alloc Host C++ Epilogue 경계로 자동 분리한다.

> **확장 규칙 (Model-Driven, Primitive-Scoped)**: 새 모델을 컨버팅하다 미지원 연산이 나오면 모델 전용 커널을 만들지 않고, ① 프론트엔드 대수적 폴딩/분해 가능 여부를 먼저 확인하고, ② 불가능할 때만 위 4개 패밀리 중 가장 작은 직교 프리미티브 1개를 추가한다. Autoware 13종 + VLA 대표 5~6개 모델을 관통하면 코어 프리미티브 ~20개의 90% 이상이 수렴한다.

#### 프론트엔드 사전 폴딩 (성능 핵심, FP32 상태에서 수행)
`tt-lab-pi05`에서 검증된 모델별 대수적 단순화를 일반 패스로 자동화한다.
- **Norm-into-Linear 폴딩**: `LayerNorm`/`RMSNorm`의 `γ`, `β`를 후속 `W_qkv`/`W_fc1`/`W_gate`/`W_up` 가중치와 바이어스에 FP32로 선흡수한 뒤 양자화(런타임 곱셈·L1 트래픽 제거 및 양자화 오차 감소).
- **Attention Scale 폴딩**: `1 / sqrt(d_h)`를 `W_q`에 선흡수.
- **Static Conditioning 사전 계산**: Diffusion/Flow-matching의 고정 스텝 수 `N`에 대한 `time_mlp` 및 `adaRMS` 변조 벡터 `(s, h, g)`를 로드 타임 1회 계산하여 상수 테이블화.
- **Dead-Tail 프루닝**: 추론 출력에 기여하지 않는 헤드/레이어(예: Pi-0.5 VLM 마지막 레이어 MLP/Q/O) 자동 제거.

### 4.2 Stage 3: `AT-Turbo` 초저지연 최적화기

#### A. Static L1 Memory Planner (1,536 KiB / tile)
각 타일의 `1,536 KiB` L1 공간을 `tt-lab-pi05`에서 검증된 영속/임시 계층 구조로 자동 분할한다.

| L1 영역 | 특성 | 자동 플래너 결정 항목 |
|---|---|---|
| `Firmware (.text/.rodata/.bss)` | Persistent | BRISC/NCRISC 상주 코드 + 필요 시 **48 KiB 런타임 오버레이 슬롯** |
| `Config & Fail-Stop Slots` | Persistent | 타일 좌표, Stage Descriptor, Section D fail slots (`128×64 B`) |
| `Transient Stage Scratch` | Per-Stage 재사용 | 활성 스테이지의 SUMMA A/W/O 버퍼, FlashAttn, Norm/RoPE 스크래치 (Lifetime Interval Coloring으로 최소 확보) |
| `Persistent Handoff / KV Cache` | Cross-Stage 상주 | 스테이지 간 DRAM 왕복을 없애는 L1 직결 핸드오프 텐서 및 KV 캐시 |
| **`L1-Pinned Hot Weights`** | Persistent 상주 | 잔여 L1 전체(예: 타일당 `600~900 KiB` × 120 = **`70~105 MiB`**)에 **`재사용 횟수 × 바이트 / DRAM 대역폭`** 이득이 가장 큰 가중치(예: Diffusion N-step 반복 가중치, 소형 MLP/Expert)를 냅색(Knapsack) 패킹으로 영구 고정 |
| `Resident 3-TRISC + Mailboxes` | Persistent | `trisc0`(Unpack) / `trisc1`(Math) / `trisc2`(Pack) + 제어 메일박스 + 아레나 테이블 |

#### B. LLK 매크로 커널 레퍼토리 (모듈화된 고성능 빌딩 블록)
임의의 저수준 루프를 백지부터 생성하지 않고, Blackhole p150에서 피크 효율이 검증된 **매개변수화 LLK 템플릿** 조합 + **자동 `.sfpu` 에필로그 합성**으로 생성한다.
1. **`2D-SUMMA Dense GEMM`**: 120타일(12×10)에 걸친 64×64 출력 블록, 16-row BFP8/BFP4/BF16 스트립, `NoC0` DRAM 읽기 / `NoC1` DRAM 쓰기 분리, 더블 버퍼 Design (A) read guard, 에필로그 퓨전(bias + residual + GELU/SiLU/GeGLU/RoPE).
2. **`Per-Tile Strip GEMM` (L1-Pinned)**: 가중치가 L1에 고정된 레이어(예: Diffusion/Action Expert)에 대해 DRAM 읽기 없이 타일 로컬 스트립 연산.
3. **`Width-Sharded GEMV` (Tiny-M 특화)**: `batch=1`, `M <= 32` 구간에서 `N` 차원을 120타일로 넓게 쪼개고 입력 벡터를 단일 소스 멀티캐스트로 브로드캐스트.
4. **`L1 FlashAttention`**: BiDir / Causal / Prefix+Suffix Cross+Self Attention, MQA/GQA 지원, Persistent L1 KV 직접 참조 및 온라인 FP32 Softmax.
5. **`Tiled Im2Col + GEMM Conv2d` & `Voxel/Pillar Scatter-Gather`**: 자율주행 비전 백본(YOLOX, BEVDet)과 3D LiDAR 백본(CenterPoint, FRNet) 지원.
6. **`4-CPU + SFPU Vector Kernel`**: 기존 `tt-lab`의 `.sfpu` DSL 컴파일러(`sfpu.py`)를 내장해 융합된 비선형·정규화·Euler 스텝 SFPU 명령열을 인터락 해저드 0건으로 자동 생성.

#### C. 분석적 비용 모델 + 실측 피드백 루프
- **1차 평가 (밀리초 단위)**: 각 후보 스케줄의 `max(Compute_cycles, DRAM_bytes / sustained_bw, NoC_hops_cycles)`를 합산한 Critical-Path 비용 모델로 수천 개 배치·샤딩·L1 핀닝 조합을 빠르게 스크리닝.
- **2차 평가 (자동 캘리브레이션)**: 상위 K개 후보를 `ttsim --profile`로 실행해 스테이지별 사이클을 측정하고, 최종 후보는 p150 실리콘에서 `ab.py`(부트스트랩 신뢰구간 기반 페어드 타이밍)로 확정.

#### D. 칩 없는 순수 SW 오프라인 Auto-Tuner & Auto-Quantizer (TensorRT식 빌드 루프)
물리 Tenstorrent 카드가 없는 머신에서도 **순수 SW만으로** 정밀도 최적화·커널 퓨전·파이프라인 스케줄링·비트 일치 검증까지 완결한다.
1. **Offline Auto-Quantizer (CPU Bit-Exact Proxy 기반)**: 캘리브레이션 샘플과 정확도 목표(예: `PCC >= 0.999`)를 입력받아, 레이어별 민감도 분석을 통해 민감 레이어는 `BF16/HiFi3`, 둔감 레이어는 `BFP8/HiFi2`·`BFP4/LoFi`로 혼합 정밀도를 자동 배정한다.
2. **Offline Multi-Fidelity Auto-Tuner (수 분~수십 분 오프라인 탐색)**:
   - 후보 공간(활성 타일 수, `STRIP_MM` vs `2D-SUMMA`, L1 가중치 핀닝 조합, 퓨전 경계, 혼합 정밀도) 생성
   - → **`AT-Verify` 즉시 필터링** (불법 메모리/레이스/데드락 후보 밀리초 내 제거)
   - → **실리콘-캘리브레이션 비용 모델** (칩별 마이크로벤치마크 상수 내장; 칩 없이도 p150 실리콘 지연 랭킹 예측)
   - → **CPU Bit-Exact Proxy 정확도 게이트** (PCC/오차 미달 후보 탈락)
   - → **`ttsim-race` 기능·레이스 0-bit-diff 검증** (물리 칩 없이 120타일·360 TRISC 전수 검증; 물리 칩이 있는 경우 선택적 `--refine-silicon`으로 미세 보정)

### 4.3 Stage 4: `AT-Verify` — Rattle + AnTT 형식 검증기

`tt-auturbo`가 단순 코드 생성기를 넘어 안전 필수(자율주행·로보틱스) 도메인에서 차별화되는 핵심 계층이다.

#### 핵심 아이디어: `fwcheck`의 한계를 Rattle + AnTT 형식 증명으로 확장
`tt-lab-upstream`의 `tools/fwcheck`는 Rust 펌웨어 소스를 Python으로 리플레이해 단일 매핑의 데드락·레이스·L1 겹침을 검사하는 훌륭한 도구지만, Python 스크립트 자체를 신뢰해야 하고 모든 셰이프/하베스팅 매핑에 대한 일반 증명은 아니다. `tt-auturbo`에서는 검증 대상을 **컴파일러가 생성한 `AT-Schedule` IR**로 고정하고, Rattle + AnTT로 **검증기 자체의 건전성을 기계 검증**한다.

#### AnTT `specs/` 모델 구성 (`verifier/specs/`)
1. **`Target.antt`**: `TargetSpec` 추상화 (타일 수, L1 크기, 정렬 단위, DRAM 최소 전송 크기, 실리콘 규칙 플래그).
2. **`TensixMachine.antt`**: 추상 멀티타일 Tensix 머신 상태 (`TileState`: L1 구간 소유권, `outstanding_reads` vs `landed_reads` 분리 모델, `icache_dirty` 플래그, `CB[0..31]` 유계 FIFO + 생산자 ID, `TRISC[0..2]` 카운터, 세마포어).
   - Blackhole 실리콘의 `NIU_MST_REQS_OUTSTANDING_ID` vs `NIU_MST_RD_RESP_RECEIVED` 비동기 착지를 비결정적 전이로 직접 모델링하여, **`landed` 증명이 없는 읽기는 타입/계약 수준에서 거부**되도록 만든다.
3. **`TensorSemantics.antt`**: `AT-Graph`의 이상적 타일 텐서 의미론과 `AT-Schedule` 실행 결과 간의 동치성 명세 (`Refines schedule graph`).

#### 검증 항목 4단계 (점진적 강화)
- **Level 1 — Static L1/DRAM Memory Safety (`#[total]`)**:
  - 모든 persistent/transient/overlay L1 버퍼가 `[0, target.l1_bytes)` 내, ARC scratch 및 펌웨어 영역 침범 0건, 동일 스테이지 활성 버퍼 간 구간 비겹침, 모든 DRAM 전송 `>= 2 KiB`.
- **Level 2 — Blackhole Silicon Hazard & Protocol Soundness (`#[total]`)**:
  - 모든 Read-then-Use 지점에 Design (A) global-landed guard 존재, 오버레이 로드 후 점프 전 `RISCV_IC_INVALIDATE` 존재, CB당 단일 생산자, `TRISC0/1/2` 동일 반복 횟수, 모든 wait에 유계 타임아웃.
- **Level 3 — Cross-Tile Deadlock Freedom**:
  - Kahn Process Network 단조 카운터 규칙 및 코어 간 의존 그래프 비순환성 증명으로 모든 인터리빙에서 데드락 부재 보장.
- **Level 4 — Tensor Semantic Equivalence**:
  - 32×32 타일 패딩, 2D-SUMMA 블록 분할·누적, Width-Sharding, Norm-into-Linear 폴딩, Fused Epilogue 결과가 원본 `AT-Graph`의 수학적 텐서 연산과 동치임을 증명.

#### Rattle의 실용적 적용 전략
Rattle은 2026년 12월 기준 연구 프리뷰이며 초기 부트스트랩에 4–6시간(32 GiB RAM)이 소요된다. 개발 속도를 잃지 않기 위해 **2트랙 점진 통합**을 따른다.
- **즉시 가동 경로**: 컴파일러 탐색기(`optimizer/`)와 코드 생성기(`emitter/`)는 Rust 또는 Rattle `#![dialect(Rust)]`로 빠르게 작성해 실리콘 성능부터 검증한다.
- **핵심 검증기 승격 경로**: `verifier/`(`AT-Verify`)는 처음부터 **순수 Rattle + AnTT 크레이트(`#![total]`)**로 작성해, 컴파일 파이프라인에서 `AT-Verify`가 `Verdict = Accepted`를 반환해야만 Stage 5 코드 생성으로 넘어가도록 게이트를 건다. (`rattle` 툴체인 부트스트랩 전에도 `antt` 단독으로 `specs/`와 스케줄 검증 규칙을 즉시 개발·체크할 수 있다.)

### 4.4 Stage 5: `AT-Emit` — 4종 Lockstep 아티팩트 생성
`tt-lab`이 40레이어·수십억 파라미터 모델에서도 버그를 빠르게 잡을 수 있었던 비결은 **"펌웨어 + Bit-Exact Device Proxy + `ttsim-race` + `--check`"** 4박자다. `tt-auturbo`는 이를 수작업이 아니라 **단일 `AT-Schedule`에서 자동 동시 생성**한다.

1. **Bare-Metal Firmware**:
   - 타일 영속 `brisc.cpp` / `ncrisc.cpp` / `trisc{0,1,2}.cpp` (또는 Rust `src/fw` 백엔드 선택 가능)
   - 자동 생성 `kernels.sfpu` → 내장 `sfpu.py`로 컴파일 및 인터락 해저드 검사
   - 자동 생성 `memory_map.h` + `brisc.ld` / `trisc.ld` (`static_assert`로 `AT-Verify` 결과 이중 확인)
   - 필요 시 48 KiB 런타임 오버레이 이미지 + `RISCV_IC_INVALIDATE` 트램펄린
2. **Bit-Exact Host Device Proxy**:
   - 생성된 펌웨어와 정확히 동일한 타일 분할, BFP8/BFP4/BF16 양자화, Fidelity phase 수, 누적 순서, SFPU 근사식을 C++20 SIMD로 재현.
   - 어떤 신규 모델을 컴파일하든 `--check` 플래그 하나로 **실리콘 / `ttsim-race` 출력과 비트 단위 0 diff** 자동 검증 가능.
3. **Model Weight Packer (`.ttimg`)**:
   - FP32 사전 폴딩 → 타일 스위즐 → BFP8/BFP4/BF16 패킹 → Hungarian 120타일 DRAM 채널 인터리빙 및 L1-Pin 이미지 섹션 생성 + SHA-256 키 태깅.
4. **단일 실행 호스트 런타임 & 배포 인터페이스**:
   - Zero `tt-metal`, Zero Python 런타임, 시작 시 1회 메모리 할당 후 추론 루프 내 동적 할당 0건.
   - CLI: `check-ref` (vs PyTorch/ONNX FP32), `check-proxy` (Proxy vs FP32 PCC), `run --sim --check`, `run --device --check`, `bench`, `profile`, `serve` (HTTP / Unix Domain Socket / ROS 2 브리지).

---

## 5. 4단계 필수 검증 게이트 (CI & 실리콘 브링업 규율)

모든 컴파일된 모델 산출물은 아래 4개 게이트를 순차 통과해야 배포 가능 상태가 된다.

| 게이트 | 실행 환경 | 통과 기준 | 목적 |
|---|---|---|---|
| **Gate 0: Formal & Static** | CPU (초 단위) | `AT-Verify` (Rattle/AnTT) 통과 + `check_reads` `0 U` + `check_stack <= 7,168 B` + `check_tp` + `sfpu` `0` hazards + 금지 FP `0` | 칩 행·메모리 오염·레이스 컴파일 타임 원천 차단 |
| **Gate 1: Numerics (Proxy)** | CPU (`cpurun`) | FP32 Reference vs PyTorch/ONNX max diff `< 1e-4` (PCC `>= 0.999999`), Auto Proxy vs FP32 **PCC `>= 0.999`** (모델별 핵심 헤드/라우터/액션 별도 게이트) | 양자화·폴딩·Fidelity 선택의 정확도 보증 |
| **Gate 2: `ttsim-race`** | CPU (`cpurun`) | `TTSIM_NOC_RACE=1 TTSIM_NOC_RACE_LIFO=1 TTSIM_NOC_RACE_STEP=1` 하에 Proxy와 **0 bit diff** (1-layer → full model) | 실리콘 투입 전 NoC 비동기 착지 레이스 검출 |
| **Gate 3: Blackhole p150 Silicon** | p150 (`bin/devrun`) | 스테이지드 브링업(Boot/Ping → 1-layer → Full) **0 bit diff vs Proxy** + `ab.py` 페어드 레이턴시 측정 + 30분 soak 안정성 | 실제 하드웨어 최종 정확성·성능 확정 |

---

## 6. 저장소 디렉토리 구조 (`~/experiments/tt-auturbo/`)

```
tt-auturbo/
├── plan.md                     # 본 마스터 플랜
├── frontend/                   # Stage 1: 얇은 Python 익스포터 (torch.export / ONNX → AT-Graph)
│   ├── export_torch.py
│   ├── export_onnx.py
│   ├── fold_fp32.py            # Norm→Linear, 1/sqrt(dh), TimeMLP 사전 폴딩
│   └── schema/                 # AT-Graph 바이너리/JSON 스키마
├── ir/                         # Stage 2: AT-Graph & AT-Schedule 공용 IR 정의
├── targets/                    # 하드웨어 추상화 계층 (향후 칩 확장 지점)
│   ├── target_spec.toml        # 공용 TargetSpec 스키마
│   └── blackhole_p150/         # 1차 타겟: Blackhole p150b 스펙·비용모델·LLK 템플릿
│       ├── spec.toml           # 12×10, 1.5 MiB L1, 8 GDDR6, 1.35 GHz
│       ├── cost_model/         # 분석적 사이클 모델 + 실측 캘리브레이션 파라미터
│       ├── llk_templates/      # 2D-SUMMA, Strip GEMM, GEMV, FlashAttn, Conv2d, Vector
│       └── sfpu/               # .sfpu DSL 및 BH 인터락 검증기 (tt-lab 계승)
├── optimizer/                  # Stage 3: 비신뢰 지연시간 최적화기 (L1 플래너, 퓨전, 스케줄러, 정밀도 할당)
├── verifier/                   # Stage 4: Rattle + AnTT 형식 검증기 (AT-Verify)
│   ├── BUILD.bazel
│   ├── specs/                  # Target.antt, TensixMachine.antt, NoCRace.antt, TensorSemantics.antt
│   ├── src/                    # Rattle 검증기 구현 (L1/NoC/CB/TRISC/Tile 검증)
│   └── proofs/                 # AnTT 증명 및 변이(planted-bug) 테스트
├── emitter/                    # Stage 5: 4종 Lockstep 코드 생성기 (FW, Proxy, WeightPacker, HostRT)
├── runtime/                    # 재사용 베어메탈 호스트 런타임 (KMD ioctl, BAR0/4, Hugepage, ttsim dlopen, Serve)
├── tools/                      # 정적 ELF 게이트(check_reads/stack/tp), ab.py, 모델 평가 스크립트
└── benchmarks/                 # 자율주행/로보틱스 벤치마크 모델 사다리 & 골든 비교 스크립트
```

---

## 7. 단계별 마일스톤 & 벤치마크 모델 사다리

"컴파일러부터 완벽히 만들고 나중에 모델 돌리기"를 피하고, **작은 모델에서 큰 자율주행·로보틱스 모델로 올라가는 수직 관통(Vertical Slice) 방식**으로 진행한다.

### Phase 0: 기반 인프라 & 타겟 계약 확정 (1–2주)
- **목표**: `blackhole_p150` `TargetSpec` 확정 + `tt-lab` 호스트/시뮬레이터 재사용 레이어 분리 + Rattle/AnTT 환경 준비.
- **산출물**:
  - `targets/blackhole_p150/spec.toml` 및 `AT-Graph` / `AT-Schedule` v0.1 스키마 정의.
  - `tt-models`의 검증된 베어메탈 런타임 프리미티브(KMD ioctl, BAR0/4, TLB 201 회피, 1 GiB hugepage DMA, Hungarian 120타일 매핑, `ttsim`/`ttsim-race` `dlopen`, Section D fail-stop, `sfpu.py`, `check_reads/stack/tp`)를 독립 라이브러리(`runtime/`, `tools/`)로 정리.
  - Rattle 툴체인(`build/rattle`) 및 AnTT(`antt`, `antt-core`) 빌드 환경 구축(또는 `antt` 우선 빌드 후 `rattle` 백그라운드 부트스트랩).
- **완료 조건**: 수동 작성된 `AT-Schedule` 샘플(단일 64×64 GEMM)이 `ttsim-race`와 p150 실리콘에서 `0 bit diff`로 실행.

### Phase 1: 수직 관통 MVP — `PyTorch/ONNX → 베어메탈 p150` 자동화 (2–3주)
- **타깃 모델**: `2-Layer MLP` → `2-Layer Transformer Block` → **`Diffusion Policy (1D-UNet / 소형 Action Transformer)`**.
- **구현 내용**:
  - `frontend/`: `torch.export` / ONNX → 정적 `batch=1` `AT-Graph` + FP32 Norm-into-Linear 폴딩.
  - `optimizer/` v0: 결정적 L1 파티셔너(Persistent L1-pinned weights 우선), 2D-SUMMA GEMM + Per-Tile Strip GEMM + Vector/Norm 템플릿 선택.
  - `emitter/` v0: BRISC + NCRISC + 3-TRISC + `.sfpu` + **자동 생성 Bit-Exact Proxy** + `.ttimg` 패커 + 단일 바이너리 빌드.
- **완료 조건**: PyTorch 모델 파일 입력만으로 수작업 수정 없이 자동 생성된 바이너리가 Gate 1(PCC `>= 0.999`), Gate 2(`ttsim-race` 0 bit diff), Gate 3(p150 실리콘 0 bit diff)를 모두 통과하고, 동일 모델의 `tt-nn` 실행 대비 **2× 이상 낮은 레이턴시** 달성.

### Phase 2: `AT-Verify` v1 — Rattle + AnTT 형식 검증기 가동 (3–4주)
- **목표**: 칩 행과 메모리 오염을 일으키는 모든 스케줄 버그를 **실리콘 실행 전 컴파일 타임에 100% 차단**.
- **구현 내용**:
  - AnTT `specs/TensixMachine.antt` 및 `specs/NoCRace.antt` 작성(Blackhole `outstanding` vs `landed` 비동기 착지 모델, L1 구간, CB 단일 생산자, TRISC 반복 일치, `icache` 무효화).
  - Rattle 크레이트 `verifier/` (`#![total]`) 구현: `AT-Schedule` 입력에 대해 L1 비겹침, ≥2 KiB DRAM, Design (A) read guard, Kahn 단조 카운터 기반 데드락 부재를 검증하고 `Verdict` 출력.
  - **변이 테스트(Planted-Bug Suite)**: 의도적으로 L1 겹침, 누락된 read barrier, TRISC 불일치, CB 이중 생산자, `icache` 누락을 주입한 20+ 악성 스케줄을 `AT-Verify`가 100% 거부함을 확인.
- **완료 조건**: `AT-Verify`가 `bazel build`로 증명 판정을 획득하고, Phase 1의 모든 모델이 Gate 0 통과.

### Phase 3: 고성능 커널 레퍼토리 확장 & 자율주행/로보틱스 실전 모델 돌파 (4–6주)
- **목표**: 수작업 `tt-lab`에 육박하는 성능을 Autoware 자율주행 모델과 Robotics VLA에서 입증.
- **타깃 모델 사다리**:
  1. **비전/인식**: `YOLOX` (Im2Col+GEMM Conv2d + SiLU/Add 에필로그 퓨전) → `BEVDet` / `SceneSeg`
  2. **3D LiDAR**: `CenterPoint-tiny` (Voxel/Pillar Scatter-Gather + 2D BEV 백본)
  3. **계획/VLA (최종 리트머스 테스트)**: `Diffusion Planner` → **`Pi-0.5` (`lerobot/pi05_base`, 3-stage Vision→Prefix→Expert + L1 KV + L1-Pinned Expert + 48 KiB 오버레이)**
- **구현 내용**:
  - LLK 템플릿 확장: L1 FlashAttention(BiDir/Causal/MQA/Cross), Width-Sharded GEMV, Tiled Conv2d, Voxel/Pillar op, Fused Epilogue(Bias+Residual+GELU/GeGLU/RoPE), 48 KiB 런타임 오버레이 자동 분할.
  - `optimizer/` v1: L1 냅색 핀닝 최적화, NoC0/NoC1 동시 오버랩 스케줄링, 레이어별 BF16/BFP8/BFP4 및 LoFi/HiFi2/HiFi3 자동 정밀도 탐색(PCC 게이트 연동).
- **완료 조건**:
  - `YOLOX`, `CenterPoint-tiny`, `Diffusion Planner`에서 `tt-nn` 대비 **3–5× 레이턴시 단축**.
  - **`Pi-0.5`에서 `tt-auturbo` 자동 컴파일 결과가 수작업 `tt-lab-pi05`(29.5–36.5 ms)의 85–95% 이상 성능** 달성 (즉, 수작업 대비 1.05–1.18× 이내, `tt-nn` 128.9 ms 대비 3.5–4× 이상 고속).

### Phase 4: `AT-Verify` v2 (텐서 의미 동치성 증명) & 공격적 자동 탐색 (4–6주)
- **목표**: 검증기를 안전망으로 삼아 탐색기를 극한까지 고도화.
- **구현 내용**:
  - AnTT `specs/TensorSemantics.antt`: 32×32 타일 패딩, 2D-SUMMA 축소, Width-Sharding, Norm-into-Linear 폴딩, 에필로그 퓨전의 논리 텐서 동치성 증명 추가.
  - `optimizer/` v2: `AT-Verify`가 안전성을 보증하므로 Simulated Annealing / Beam Search 기반의 공격적 코어 배치·스테이지 파이프라이닝·더블 버퍼링 탐색 + `ttsim` / p150 `ab.py` 자동 튜닝 루프 도입.
  - (선택) `examples/rounding` 방식으로 주요 SFPU 근사(`exp`, `rsqrt`, `gelu`, `silu`)의 실수 `ℝ` 대비 ULP 오차 상한 증명 모듈 추가.

### Phase 5: 멀티 하드웨어 확장성 검증 (후속 확장)
- **목표**: `targets/` 추상화 경계가 실제로 다른 칩에 깔끔히 동작함을 실증.
- **구현 내용**: 2번째 타겟(예: Blackhole `p100`/`p300` 또는 Wormhole `n150`)의 `spec.toml` + `SiliconHazardModel` + `BackendEmitter` 추가. 프론트엔드·`AT-Graph`·핵심 `optimizer`·`AT-Verify` 코어 코드 변경 없이 동일 모델 컴파일 및 검증 통과 확인.

---

## 8. 호스트 환경 · 공유 p150 운영 수칙 & 리스크 관리

### 8.1 현재 호스트 및 디바이스 운영 수칙 (필수 준수)
- **호스트 자원**: 90 GB RAM, 8 CPU 코어, 단일 Blackhole p150b (에이전트/프로젝트 공유 환경).
- **디바이스 접근**: 모든 p150 실행은 `tt-models/bin/devrun -t <timeout> -- <cmd>` 래퍼 경유. `tt-lab` 계열 베어메탈 바이너리와 `tt-metal` 프로세스 간 전환 전 반드시 `bin/devrun --reset` 수행.
- **무거운 CPU 작업**: Rattle 부트스트랩, `ttsim-race`, PyTorch FP32 골든 생성 등 4 GB 이상 메모리를 쓰는 작업은 메모리 상한(`cpurun` 등) 하에 직렬 실행.
- **금지 사항**: `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` (auto `tt-triage`) 설정 금지, `faulthandler.dump_traceback_later` 사용 금지, 이름 기반 `pkill` 금지.

### 8.2 주요 기술 리스크 및 완화책

| 리스크 | 영향 | 완화 전략 |
|---|---|---|
| **Rattle/AnTT 연구 프리뷰의 캐시/프론트엔드 버그** | 검증기 오판 또는 긴 빌드 시간 | `AT-Verify`는 Bazel 클린 캐시 + `antt-core --kernel both`로 재검증하고, `main-guarantee ≡ claim`을 `refl`로 직접 고정. 컴파일 타임 핫루프와 분리해 개발 반복 속도 유지. |
| **미문서화 Blackhole 실리콘 제약 발견** | `ttsim` 통과 후 실리콘에서만 행/불일치 | 스테이지드 브링업(Boot→1L→Full) + `ttsim-race` 상시 실행. 신규 실리콘 제약 발견 즉시 `SiliconHazardModel`과 `AT-Verify` 규칙으로 영구 편입(재발 원천 차단). |
| **자율주행 모델의 동적 제어 흐름 / 희소 3D 연산** | 정적 `AT-Graph` 표현 한계 | PointPillars/CenterPoint의 가변 포인트 수는 `max_pillars` 정적 상한 + 유효 마스크로 정규화. 진정한 동적 후처리(NMS 등)는 호스트 측 0-할당 C++ 패스로 명시적 경계 분리. |
| **BFP8/BFP4 자동 양자화 시 민감 레이어 정확도 저하** | 제어/탐지 성능 급락 | Gate 1에서 전체 PCC뿐 아니라 레이어별 민감도/구조 게이트(예: 라우터·박스 회귀 헤드·액션 출력 헤드)를 검사해 임계치 미달 레이어만 자동으로 BF16/HiFi3로 승격. |
| **코드 크기 초과 (BRISC/TRISC L1 코드 공간)** | 대규모 모델 링크 실패 | `tt-lab-qwen4`에서 검증된 48 KiB 런타임 코드 오버레이 + `RISCV_IC_INVALIDATE` 메커니즘을 Stage 3 메모리 플래너의 표준 기능으로 내장. |

---

## 9. 성공 지표 (KPI)

1. **지연시간 (Latency)**: 동일 Blackhole p150b, `batch=1` 기준
   - `tt-nn` 대비 **3–5×** 단축
   - 동일 모델의 수작업 `tt-lab` 베어메탈 구현 대비 **85–95% 이상** 성능 달성 (`pi0.5` 기준 `<= 38 ms` default / `<= 32 ms` fast)
2. **정확성 (Correctness)**:
   - 모든 컴파일 산출물에서 **`ttsim-race` 및 p150 실리콘 vs 자동 생성 Proxy 0 bit diff**
   - PyTorch/ONNX FP32 골든 대비 **PCC `>= 0.999`**
3. **신뢰성 (Safety & Zero-Hang)**:
   - `AT-Verify` 통과 후 신규 모델의 첫 실리콘 실행에서 **메모리 오염·NoC 레이스·데드락으로 인한 칩 행 0건**
   - 20종 이상의 의도적 버그 주입 변이 테스트 **100% 컴파일 타임 검출**
4. **포팅 생산성 (Velocity)**:
   - 신규 자율주행/로보틱스 모델 1종을 p150 베어메탈 추론 바이너리로 올리는 소요 시간을 **수주(수작업) → 수시간(모델 설정 + 자동 컴파일·캘리브레이션)**으로 단축.
