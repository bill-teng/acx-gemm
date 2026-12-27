"""Recorded GLM-5.3-Flash operator (M, N, K) test shapes."""

PROJECTIONS = {
    "eh_proj": (4096, 8192),
    "hc_attn_fn": (24, 16384),
    "hc_ffn_fn": (24, 16384),
    "indexer.index_kpool_compress_gate": (128, 4096),
    "indexer.weights_proj": (32, 4096),
    "indexer.wk": (128, 4096),
    "indexer.wq_b": (4096, 1536),
    "linear.o_proj": (4096, 8192),
    "lm_head": (154880, 4096),
    "mla.o_proj": (4096, 16384),
    "mlp.down_proj": (4096, 12288),
    "mlp.experts.down_proj": (4096, 2048),
    "mlp.experts.gate_proj": (2048, 4096),
    "mlp.experts.up_proj": (2048, 4096),
    "mlp.gate": (288, 4096),
    "mlp.gate_proj": (12288, 4096),
    "mlp.shared_experts.down_proj": (4096, 2048),
    "mlp.shared_experts.gate_proj": (2048, 4096),
    "mlp.shared_experts.up_proj": (2048, 4096),
    "mlp.up_proj": (12288, 4096),
    "self_attn.b_proj": (64, 4096),
    "self_attn.f_a_proj": (128, 4096),
    "self_attn.f_b_proj": (8192, 128),
    "self_attn.g_a_proj": (128, 4096),
    "self_attn.g_b_proj": (8192, 128),
    "self_attn.k_proj": (8192, 4096),
    "self_attn.kv_a_proj_with_mqa": (512, 4096),
    "self_attn.kv_b_proj": (32768, 512),
    "self_attn.q_a_proj": (1536, 4096),
    "self_attn.q_b_proj": (16384, 1536),
    "self_attn.q_proj": (8192, 4096),
    "self_attn.v_proj": (8192, 4096),
    "visual.blocks.attn.proj": (1024, 1024),
    "visual.blocks.attn.qkv": (3072, 1024),
    "visual.blocks.mlp.down_proj": (1024, 4096),
    "visual.blocks.mlp.gate_proj": (4096, 1024),
    "visual.blocks.mlp.up_proj": (4096, 1024),
    "visual.downsample": (4096, 4096),
    "visual.merger.down_proj": (4096, 10240),
    "visual.merger.gate_proj": (10240, 4096),
    "visual.merger.proj": (4096, 4096),
    "visual.merger.up_proj": (10240, 4096),
    "visual.patch_embed.proj": (1024, 1176),
}


def shapes(
    m: int = 1, context: int = 128, expert_rows: int | None = None, patches: int = 1024
) -> dict[str, tuple[int, int, int]]:
    if expert_rows is None:
        expert_rows = m
    if min(m, context, expert_rows, patches) < 1 or expert_rows > m or patches % 4:
        raise ValueError("invalid token count, expert load or patch grid")
    result = {}
    for op, (n, k) in PROJECTIONS.items():
        rows = m
        if op.startswith("mlp.experts."):
            rows = expert_rows
        elif op.startswith(("visual.merger.", "visual.downsample")):
            rows = patches // 4
        elif op.startswith("visual."):
            rows = patches
        result[op] = (rows, n, k)

    selected = min(context, 2048)
    result.update(
        {
            "indexer.scores": (m, (context + 3) // 4, 128),
            "mla.scores": (m, selected, 256),
            "mla.values": (m, 256, selected),
            "linear.state_read": (m, 128, 128),
            "linear.state_update": (128, 128, 1),
            "visual.scores": (patches, patches, 64),
            "visual.values": (patches, 64, patches),
        }
    )
    return result
