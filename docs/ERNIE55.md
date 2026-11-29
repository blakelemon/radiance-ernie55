# ERNIE 5.5 Flash on Radiance

An unofficial community port of ERNIE 5.5 Flash (HuggingFace `model_type: ernie5_5_moe`) to Radiance,
built on v2.3.0. The architecture is `arch/ernie55/`; the plugin claims the architecture id `ernie55moe`
(`core/format/checkpoint.cpp` drops the underscores of `model_type` to get it). Model weights are not
included in this tree and carry their own licence.

## Status

What works, on the rig the numbers below come from:

- chat completions with tools and reasoning;
- a 1,048,576-token context;
- 8 concurrent sequences;
- prefix caching across turns;
- the DSpark block-diffusion drafter, at speculative depth 7 with an adaptive window;
- an fp8 latent KV cache;
- indexer scoring split across the tensor-parallel ranks (`RADIANCE_ERNIE55_IDX_ROW_SPLIT=1`),
  token-identical to the unsplit path in our comparisons.

Verified on this commit: long-context retrieval at 30K and 150K tokens (10 of 10), perplexity and KL
divergence against a bf16-KV reference (perplexity ratio 0.999654, mean KLD 0.0122, top-1 agreement
95.9%), and out-of-tree plugin loading.

What has **not** been verified:

- the bf16 paired-GEMM path has no fixture coverage after the merge onto v2.3.0;
- `RADIANCE_ERNIE55_KV_REPLICATED=1` on cards;
- a replay audit;
- the case where a cached prefix is evicted and then missed.

Hardware other than eight gfx1201 cards has not been tried.

One recipe in the tree is a plan rather than a conversion: `data/recipes/ernie55-iqr-v4.recipe` says so
in its own header (the plugin refuses the encodings it targets, and no ERNIE calibration Hessians
exist), and `docs/ernie55/iqr-v4-gap.md` records the gap.

## Layout

- `arch/ernie55/` -- the plugin: `ernie55.cpp` (config, `declare`, the forward graph), `ernie55_pins.h`
  (the row-band pins) and its `CMakeLists.txt`.
- `libr4d/r4d_ernie_*.hip` -- the device ops (common, ops, MLA, HCA, mHC, DSpark, small, pins, verdict);
  `libref/ref_ernie_*.cpp` holds the CPU reference each device row is judged against.
- `tools/ernie55/` -- the conversion audit and the probes: `audit_checkpoint.py`, `device_dispatch.py`,
  `attention_reference.py`, `hca_compression.py`, `fp8_stream.py`, the `iqr_*.py` planners and
  `iqr_probe.cpp`.
- `tests/ernie55/` -- the node tests and the synthetic checkpoints they draw on (`support/`,
  `support/synth/`); `tests/r4d_emu/test_ernie_*.cpp` the emulator tests; `tests/ernie_pins_test.cpp`,
  `tests/ernie_dspark_shape_parity_test.cpp` and `tests/preview_mxfp4_test.cpp` the host tests.
- `data/recipes/ernie55-*.recipe` -- `ernie55-preview`, `ernie55-preview-dspark`, `ernie55-weights`
  and `ernie55-iqr-v4`.
- `docs/ernie55/` -- the discovery and audit data the port was built from: the geometry, the attention
  and feed-forward notes, the checkpoint audit, the device dispatch and the memory plans.
- `core/`, `abi/` and the plugin loader carry the hooks the architecture needs (the declare-time
  builder, the checkpoint reader, the registry).

## Converting a checkpoint

`rad-convert` reads the HuggingFace directory and writes a `.rad` container. The ERNIE rules are
recipes, and the plugin's build-up switches are `--set` keys. Nothing is re-quantised: the MXFP4
routed experts and the block-FP8 trunk of ERNIE-5.5-Flash-Preview are written as the checkpoint ships
them. The recipes only store the mHC mixers as F32 and dequantise a few small attention projections
to BF16, which is exact. One run converts the trunk and the DSpark drafter (the DSpark recipe's header
gives the same invocation):

```
rad-convert /models/ernie55-flash-preview -o <out>.rad --tokenizer <ckpt>/tokenizer.json \
    --recipe data/recipes/ernie55-preview-dspark.recipe \
    --set ernie55_quant_forward=1 --set ernie55_dspark=1 --max-spec 7 --kv-cache-dtype bf16 \
    --max-tok 2048 --max-ctx 200000
```

`--reuse <earlier>.rad` is an optional shortcut: weights that a container converted earlier from the
same checkpoint already holds, with the same encoding and shape, are copied instead of converted
again. The container we serve was built that way. Its trunk came from an earlier trunk-only
conversion (`--recipe data/recipes/ernie55-preview.recipe --set ernie55_quant_forward=1 --kernels
libref --max-tok 1024 --max-ctx 65536`), made before the drafter was supported. The single run above
should write the same weights (`--reuse` copies only exact matches), but we have not yet run it and
compared the result with the served container.

`--max-tok` x `--max-ctx` must stay `<= 2^30` (the indexer score plane) and `--max-tok` must be at
least 1792 (DSpark: 256 sequences x block 7). To convert without the drafter, use
`data/recipes/ernie55-preview.recipe` and leave out `--set ernie55_dspark=1`. That recipe also carries
the drafter's four `dspark.*` rules; without the switch they match no weight, and `rad-convert` only
warns about them.

The `--set` keys the plugin reads (`arch/ernie55/ernie55.cpp`), in the order the graph is built up:

| switch | what it does |
|---|---|
| `ernie55_weights_only=1` | declares the dense and shared tensors with their checkpoint names; the container cannot serve |
| `ernie55_moe_weights=1` | adds the routed experts, the routers and the latent projections; needs `ernie55_weights_only=1` |
| `ernie55_ffn_forward=1` | adds the dense and shared feed-forward half of every layer; needs `ernie55_weights_only=1` |
| `ernie55_moe_forward=1` | adds the routed latent-MoE block; needs `ernie55_weights_only=1`, `ernie55_moe_weights=1` and `ernie55_ffn_forward=1` |
| `ernie55_target_output=1` | ends the program in the language-model head instead of the pooled mean |
| `ernie55_attention_forward=1` | adds the MLA-DSA attention branch; needs `ernie55_weights_only=1` and `ernie55_ffn_forward=1` |
| `ernie55_hca_forward=1` | adds the HCA attention branch; needs `ernie55_attention_forward=1` |
| `ernie55_quant_forward=1` | the quantised serving forward, and the switch `--kv-cache-dtype fp8` is allowed under |
| `ernie55_dspark=1` | converts the drafter (`model.mtp.*`) into the container; it runs under `ernie55_quant_forward=1` |

## Serving

The configuration the measured numbers come from. The chat template it names is
`deploy/chat-templates/ernie55.jinja` in this tree (system, tools, reasoning effort and
`enable_thinking`), mounted into the container at `/etc/radiance/ernie55.jinja`:

```yaml
server:
  kernels: libavx,libr4d,spechub,libref
models:
  ernie55-flash-preview:
    model: /path/to/ernie55-flash-preview-dspark.rad
    override-chat-template: /etc/radiance/ernie55.jinja
    tp: 8
    kv-cache-dtype: fp8
    embedding-placement: vram
    max-model-len: 1048576
    max-num-batched-tokens: 2048
    max-num-seqs: 8
    num-speculative-tokens: 7
    prefill-interleave: auto:0.5
    draft-window: adaptive
environment:
  RADIANCE_ERNIE55_HCA_CMP_LAYOUT: "auto"
  RADIANCE_ERNIE55_IDX_TILE: "16384"
  RADIANCE_ERNIE55_DSPARK_KV_WINDOW: "1"
  RADIANCE_ERNIE55_IDX_ROW_SPLIT: "1"
  R4D_AR8_FORM: "ring"
  R4D_MLA_COOP_MAX: "32"
  R4D_HCA_DECODE_MAX: "32"
  RADIANCE_ERNIE55_CHAIN: "1"
  R4D_CHAIN_GROUPS: "small,attn,idx,dspark"
  R4D_AR_SLOT_SIZING: "shard"
  RADIANCE_ERNIE55_LATENT_PARTITION: "1"
```

`server: kernels` names the kernel libraries to load. The v2.3.0 image also ships libraries for other
model families; this model was measured with the four above.

The environment switches, each read in the source named:

| switch | values | default | what it does |
|---|---|---|---|
| `RADIANCE_ERNIE55_HCA_CMP_LAYOUT` | `auto`, `block`, `token` | `auto` (container key `ernie55_hca_cmp_layout`) | the compressed HCA group's layout: one row per `period`-token block, or one slot a token. `auto` is `block` where `head_dim` is a multiple of `2 * period`, `token` otherwise (`arch/ernie55/ernie55.cpp`) |
| `RADIANCE_ERNIE55_IDX_TILE` | `0` or `1..2^24` columns | `0`, untiled (container key `ernie55_idx_tile`) | serve-time override of the indexer score plane's tiling, for A/B runs on one container |
| `RADIANCE_ERNIE55_DSPARK_KV_WINDOW` | `1` | off | stores the drafter's KV group as a sliding window of the drafter's attention window instead of a full-context group |
| `RADIANCE_ERNIE55_IDX_ROW_SPLIT` | `1` | off | at tensor parallel 2 or more, each rank scores and selects its own run of a step's rows for the indexer and the selections are gathered before attention. Applies to steps of 256 rows or more, and from 16 rows when rows x live context reaches 2^18. Excludes `RADIANCE_ERNIE55_AR_OVERLAP` |
| `RADIANCE_ERNIE55_IDX_ROW_SPLIT_TRACE` | `1` | off | logs one line per rank for each split step |
| `RADIANCE_ERNIE55_KV_REPLICATED` | `1` | off | marks the KV groups as identical on every rank so the host tier keeps one copy; untried on cards |
| `RADIANCE_ERNIE55_KV_LATENT_FMT` | `ds_mla`, `bf16id`, `i8gN`, `i10gN`, `i12gN` (N one of 128, 64, 32, 16) | `ds_mla` | the latent cache's row form under `--kv-cache-dtype fp8`: E4M3 codes, a lossless bf16 diagnostic row, or integer codes with one exact f32 scale per N latent values |
| `RADIANCE_ERNIE55_AR_OVERLAP` | `1` | off | overlaps the collectives of a quantised prefill step at tensor parallel 2 or more with the compute between them |
| `ERNIE_ROW_IDENTITY` | `0`, `1` | the drafter in the file or a requested speculative depth | the row bands (arch/ernie55/ernie55_pins.h): on, every row count takes the form prefill takes (ERNIE_A16_MAX 0, R4D_MHC_DECODE_ROWS 0, mvm_max 0), so a row's value does not depend on how many rows share its step. The combined indexer split + overlap cuts a step only in these bands (T/2-row pieces, and a straddling rank's 1-row indexer run); in the previous bands it declines and the serial split runs |
| `RADIANCE_ERNIE55_AR_OVERLAP_MIN` | an integer `>= 2` | `1280` | the fewest rows a prefill step must have before the overlap splits it |
| `R4D_AR8_FORM` | `lockstep`, `ring`, `split` | `lockstep` | the two-shot all-reduce's form when the launch names none (`libr4d/r4d_ar_entry.hip`) |
| `RADIANCE_ERNIE55_LATENT_PARTITION` | `1` | off | decode context parallelism for the MLA latent cache: each card keeps 1/world of the latent rows (row `s` on rank `s % world`); per decode step and MLA layer, `ernie_latent_need` builds the de-duplicated owner-major list of the selected rows, `ernie_latent_pack` copies the owned ones, a u8 `all_gather` moves only each owner's counted rows into a staging buffer, and the sparse attention reads it through a remapped slot list. Bit-identical to the replicated cache. The memory line at start-up reports the partition buffers |
| `RADIANCE_ERNIE55_LATENT_PARTITION_TRACE` | `1` | off | one stderr line per step with the piece plan (rows, sequences, pieces, cap); diagnostic, costs decode time |
| `RADIANCE_ERNIE55_LP_COUNTS` | `0` | on | `0` makes the partition's gather move each piece's whole bound instead of the counted rows (for A/B only; much slower at several streams) |
| `R4D_AG_SLOT_MAX_BYTES` | bytes, `0` | 8 MiB | caps a u8 all-gather's IPC slot; wider messages run as consecutive chunks (`0` = one whole-message slot, about 1.3 GiB per card for the partition's gather) |
| `RADIANCE_ERNIE55_CHAIN`, `R4D_CHAIN_GROUPS` | `1`; group names | off | chained kernel launches for decode (the measured configuration enables the groups `small,attn,idx,dspark`) |
| `R4D_AR_SLOT_SIZING` | `full`, `shard` | `full` | sizes the all-reduce scratch slots for what the two-shot forms store instead of a whole message (frees memory for the KV pool) |

## Measured performance

With the latent partition (the configuration above; means over several launches, drafter on, agent
sessions at about 50K tokens of context): KV pool 4,693,312 tokens (1,664,064 without the
partition); prefill 2,269 tokens/s on a fresh 50K prompt (2,303 without) and 1,872 on a fresh 150K
prompt (1,902); decode 81.9 system tokens/s at one stream (90.9) and 190.8 at four streams (194.3);
output bit-identical to the run without the partition. The README's performance table has the
details.

Earlier measurements, before the chained launches and the partition:

One machine, one set of runs: eight gfx1201 cards, tensor-parallel 8, about 29.9 GiB of weights and
buffers held per card, with the configuration above.

- Prefill, single stream: about 2,760 tokens/s at a 1.6K prompt, 2,585 at 8K, 2,430 at 30K (2,770 /
  2,490 / 2,150 without the row split).
- Decode, single stream: about 70-80 tokens/s on prose, about 130 on code, about 220 on highly
  predictable text. The drafter's acceptance on prose is about 35-50%.
- Decode, 8 concurrent streams (total): about 830-845 tokens/s on highly predictable text; about 330
  or about 300 on prose depending on the launch.
- A cold 149K-token prompt takes about 78 s to first token (114 s without the row split); the next
  turn with the prefix cached starts in 2-4 s.
- The KV pool with those settings held 1,472,000 tokens.
- `RADIANCE_ERNIE55_DSPARK_KV_WINDOW=1` stores the drafter's KV as a window group: its start-up
  reservation fell from 3.09 GiB to 9 MiB per card, and the KV pool grew by about 61% at an otherwise
  equal configuration. Output was token-identical with the switch on and off in our runs (50 of 50
  prompts).

## Known behaviour and limits

- As in other engines that batch prefill, a request that is prefilling delays the other streams;
  `prefill-interleave` and the batch size set the balance.
- The drafter's drafted/accepted counters are not bit-stable from run to run.
- The adaptive draft-window controller chooses its depth from measured step times and settles
  differently between launches: 8-stream prose runs in one of two modes about 10% apart, and the
  first 8-stream run after a launch drafts shallower. `draft-window: fixed` is slower on prose.
- Prose decode at 150K tokens of context is about 4% slower than on the v2.2.0 port.
- Only eight gfx1201 cards have been tried.

## Tests

The ERNIE tests registered in `tests/CMakeLists.txt`:

- unit and host: `ernie_hca_origin_test`; and, with the libr4d host sources,
  `ernie_dspark_shape_parity_test`
  and `ernie_pins_test`.
- emulator (`r4d_emu`): `r4d_emu_ernie_hca_origin`, `r4d_emu_ernie_hca_block`,
  `r4d_emu_ernie_hca_state`, `r4d_emu_ernie_hca_pipe`, `r4d_emu_ernie_dspark`,
  `r4d_emu_ernie_dsa_tiled`, `r4d_emu_ernie_dsa_select`, `r4d_emu_ernie_latent_fp8`,
  `r4d_emu_ernie_latent_i8`, `r4d_emu_ernie_latent_i10`, `r4d_emu_ernie_latent_i12`,
  `r4d_emu_ernie_latent_bf16id`, `r4d_emu_mhc_pin_default`, `r4d_emu_mhc_pin_pinned`,
  `r4d_emu_pair_pin`, and the `r4d_emu_row_identity_<family>` cases.
- lint: `ernie_no_device_globals`, `ernie_arg_decl`, `ernie_lint_fixture_globals_bad`,
  `ernie_lint_fixture_globals_good`, `ernie_lint_fixture_args_bad`, `ernie_lint_fixture_args_good`.

The node tests in `tests/ernie55/` (`*.test.cjs`, written against `node:test`) are not registered in
CMake; they draw on the synthetic checkpoints in `tests/ernie55/support/`.

## Licence

Apache-2.0, like upstream Radiance. See `LICENSE` and `NOTICE`.
