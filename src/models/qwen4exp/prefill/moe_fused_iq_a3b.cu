// src/models/qwen4exp/prefill/moe_fused_iq_a3b.cu - the native prompt experts' fused int8 kernels built at the 2048-wide
// shape (kA3b: experts of 512 features); experts_native hands a layer of that width here.  A down row of 512 values is
// whole 256-value super-blocks, so the down product takes the i-quants a GGUF stores there.
#define FUSED_IQ_VARIANT 1
#define FUSED_IQ_N 2048
#define FUSED_IQ_FF 512
#include "moe_fused_iq.cu"
