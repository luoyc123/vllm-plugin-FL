# MiniCPM5-2B S2 integration

The plugin starts from `13eb9be6` and uses FlagGems commit
`875a7094a4818815819d3db1fe50de1d313092e3` based on the competition image
revision `4df52d91`. Install both
repositories and use the competition's regular `vllm serve` entry point with
`VLLM_PLUGINS=fl`.

## Default execution paths

- BI-V150 uses load-time W8A8, K8V4 paged KV, and the corresponding dense GQA
  reader and writer. Cache sizing, page layout, RoPE fusion, and decode all
  use the same format.
- C500 uses load-time W8A8 and the MetaX FlashAttention path with BF16 KV,
  contiguous-page fast paths, and adaptive split-KV. Compilation and
  quantization are restricted to the supported single-device model geometry.
- Both devices use the shared sampler and step preparation. Requests with
  explicit generators use vLLM's native sampling implementation.

The default comes from lxyIsVibing's tested pair of plugin and FlagGems
revisions. Its reported 4K and 16K throughput with prefix caching disabled
was 11,652.54 and 10,464.77 total tok/s on BI-V150 and 14,698.56 and
12,750.22 on C500, with 102/105 and 103/105 MATH-500 Level 3 respectively.
Those are source submission results. The integrated revisions need fresh
measurements. The chosen geometry matches the published MiniCPM5-2B
configuration, which declares `LlamaForCausalLM`.

## Source decisions

| Source PR | Integrated change or disposition |
| --- | --- |
| [j2026113 #797](https://github.com/flagos-ai/vllm-plugin-FL/pull/797) | Fused gather/scatter for remapped asynchronous token positions on BI-V150. The standalone C500 runtime, its W8A8 conversion, and four vLLM overlays remain outside this stack because they replace parts of the selected compilation, cache, and attention paths. |
| [xioshark #821](https://github.com/flagos-ai/vllm-plugin-FL/pull/821) | C500 large NT GEMM tile candidates in FlagGems. Use the selected platform attention paths and the native seeded sampler because the competing paths use different layouts and RNG handling. |
| [XLANG2026 #822](https://github.com/flagos-ai/vllm-plugin-FL/pull/822) | Use the same cache key for reflected and newly created tuning models. Its standalone decode, weight repacking, gate/up fusion, and sampler compete with the selected execution paths. |
| [DPXFLY #823](https://github.com/flagos-ai/vllm-plugin-FL/pull/823) | Reviewed the paired K8V4 layout and its admission and scheduling rules. The selected K8V4 layout has its own page geometry and allocation contract. The C500 INT8 cache and cohort scheduler were measured together and would change the selected BF16 layout and batch regime. |
| [platinum #824](https://github.com/flagos-ai/vllm-plugin-FL/pull/824) | Reuse split RoPE views for the lifetime of the cache tensor. Retain the selected K8V4 reader/writer and FX fusion in place of K8V5, WMMA decode, alternate sampling, and the independent dispatch and token-budget policy. |
| [lxyIsVibing #825](https://github.com/flagos-ai/vllm-plugin-FL/pull/825) | Supplies the shared W8A8 pipeline and selected BI-V150 and C500 attention, compilation, cache and sampler paths. |
| [heyewuyue #827](https://github.com/flagos-ai/vllm-plugin-FL/pull/827) | Reported the highest throughput. Its low-bit KV and sparse execution paths change history coverage and require separate long-context quality validation. The dense path is the default for this integration. |
| [EchoStone #828](https://github.com/flagos-ai/vllm-plugin-FL/pull/828) | FlagGems Philox counter and alias-safe multiply autotuning fixes. Retain the baseline radix histogram while the repeated sort test is unstable on the local Triton version. The selected MetaX metadata already reuses cumulative lengths across layers. Retain dense attention and the selected weight layout. |
| [starwing #831](https://github.com/flagos-ai/vllm-plugin-FL/pull/831) | Restore generated tokens when the V2 scheduler sends a preempted request back to the plugin runner, and restrict the MetaX standalone-compile workaround by PyTorch version. The native attention and optional INT8 cache compete with the selected C500 path. |

## Validation

Local validation uses standard PyTorch and Triton on an NVIDIA GPU. The
targeted FlagGems suite passed 49 tests for indexing, exponential RNG,
multiply aliasing, and fused token movement. The plugin suite passed 61
dispatch and model-selection tests. In a separate sort run, consecutive
cases failed in the PyTorch/Triton path, and the original image commit
also crashed in the same sequence. A single baseline case passed.

The competition images and accelerators are required for the vendor kernel tests,
CUDA Graph replay, and end-to-end comparisons. Use the same benchmark and
prefix-caching setting for the baseline and integrated 4K/16K runs, and
measure TTFT and MATH-500 Level 3 on each card.
