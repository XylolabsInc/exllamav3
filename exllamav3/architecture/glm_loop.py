from __future__ import annotations
import copy
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..cache.mla import CacheLayer_MLA_fp16
from ..constants import PAGE_SIZE
from ..model.config import Config, no_default
from ..modules import MLAttention, TransformerBlock
from ..modules.mla_attn import _host_seqlens
from ..util.device_copy import to_device
from ..util.tensor import get_for_device
from .glm_moe_dsa import GlmMoeDsaConfig, GlmMoeDsaModel

# GLM-5.4: the GLM-5.2 block (MLA with shared DSA indexers, sigmoid MoE) in a looped stack. Text model only, without
# the vision tower and the MTP layer. Reference: transformers models/glm_loop (pull request 52355).
#
# - Layers [loop_start, loop_end) run loop_passes times (config.layer_map). The passes share the weights
# - The first pass is ordinary DSA. In the second pass a layer has no indexer: its queries attend, in one softmax, to
#   the first pass's latents at the positions the first pass selected, and to the second pass's own latents in a causal
#   window of loop_swa_window tokens. A position in both sets takes part twice, once with each pass's latent
# - After each pass a gate per token moves the hidden state from the pass's input toward its output:
#       x = x_in + sigmoid(gate(rms_norm(x_in))) * (x_out - x_in)


class GlmLoopConfig(GlmMoeDsaConfig):
    arch_string = "GlmLoopForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(directory, config_key = "text_config", **kwargs)
        self.model_classes = {"text": GlmLoopModel}

        prelude = self.read_cfg(int, "loop_prelude_layers", no_default)
        looped = self.read_cfg(int, "loop_layers", no_default)
        coda = self.read_cfg(int, "loop_coda_layers", no_default)
        self.loop_start = prelude
        self.loop_end = prelude + looped
        self.loop_passes = self.read_cfg(int, "loop_cycles", no_default)
        self.loop_window = self.read_cfg(int, "loop_swa_window", no_default)
        assert prelude + looped + coda == self.num_hidden_layers and looped > 0, \
            "GlmLoop: prelude, looped and coda layers do not add up to num_hidden_layers"
        assert self.loop_passes == 2, "GlmLoop: only two loop cycles are supported"
        # A selection made before the loop would not be available to the second pass as the layer's own
        assert self.indexer_types[self.loop_start] == "full" and \
            (self.loop_end == self.num_hidden_layers or self.indexer_types[self.loop_end] == "full"), \
            "GlmLoop: the loop and the coda must start on a layer with its own indexer"

    def loop_layer_map(self) -> list[int]:
        loop = list(range(self.loop_start, self.loop_end))
        return list(range(self.loop_start)) + loop * self.loop_passes + \
            list(range(self.loop_end, self.num_hidden_layers))


class CacheLayer_GlmLoop(CacheLayer_MLA_fp16):
    """
    Latent cache of a looped layer. The two passes keep separate rows, but in one allocation: the first pass's layer
    owns a pool with twice the pages and both layers are views of its halves, so that the second pass reaches the
    latents of both passes through one page table (page p of the second pass is page p + pages of the pool).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.sysmem, "GlmLoop: the cache of a looped layer cannot live in system memory"
        self.pool_k = None
        self.pool_v = None

    def _passes(self) -> list:
        return [cl for cl in self.attention.cache_layers if cl.cache_id == self.cache_id]

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        return False

    @override
    def alloc(self, device: torch.device):
        passes = self._passes()
        assert len(passes) == 2, "GlmLoop: a looped layer needs one cache layer per pass"
        pages = self.shape_c[0]
        self.free()
        self.device = device
        if self is passes[0]:
            self.pool_k = torch.zeros((2 * pages, *self.shape_c[1:]), dtype = torch.half, device = device)
            self.pool_v = torch.zeros((2 * pages, *self.shape_r[1:]), dtype = torch.half, device = device)
            self.k, self.v = self.pool_k[:pages], self.pool_v[:pages]
            if self.shape_i:
                self.k_idx = torch.zeros(self.shape_i, dtype = torch.half, device = device)
        else:
            first = passes[0]
            assert first.pool_k is not None and first.pool_k.shape[0] == 2 * pages
            self.pool_k, self.pool_v = first.pool_k, first.pool_v
            self.k, self.v = self.pool_k[pages:], self.pool_v[pages:]

    @override
    def free(self):
        super().free()
        self.pool_k = None
        self.pool_v = None

    @override
    def tp_export(self, plan):
        raise NotImplementedError("Tensor parallelism is not supported for GlmLoop")


class _SecondPass(MLAttention):
    """
    View of a looped layer's attention for its second pass: the same projections, no indexer, and a window, which
    sends MLAttention._attend through the gathered kernel. The caller supplies the selection.
    """

    pool_offset = 0

    @override
    def _attend_sparse(self, *args, pool_len = 0, **kwargs):
        # Second-pass rows are addressed behind the first pass's page table
        return super()._attend_sparse(*args, pool_len = self.pool_offset + pool_len, **kwargs)


class GlmLoopAttention(MLAttention):
    """MLA with DSA for a layer that runs twice, see the notes at the top of this file"""

    def __init__(self, *args, loop_window: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_window = loop_window

    @override
    def cache_layer_type(self, default, kwargs: dict):
        layer_type, _ = super().cache_layer_type(default, kwargs)
        if layer_type is not CacheLayer_MLA_fp16:
            raise NotImplementedError("GlmLoop: looped layers support the fp16 cache only")
        return CacheLayer_GlmLoop, {}

    @override
    def bc_mla_step(self, x, params, layer, block_table, cache_seqlens, selection = None):
        # The graph-captured decode block has neither the second pass nor a selection to hand over to it
        return None

    def _attend_second(self, x, bsz, seqlen, params, pool_k, pool_v, block_table, pages, cache_seqlens, host_seqlens,
                       append):
        """
        block_table (bsz, n) addresses the first pass's rows in the pool; the second pass's rows lie `pages` pages
        further on. Queries see the first pass's selection and the last loop_window rows of this pass.
        """
        offset = block_table.shape[1] * PAGE_SIZE
        sparse = max(host_seqlens) + seqlen > self.index_topk
        if sparse:
            sel = params["glm_loop_selection"][self.layer_idx]
            sel = to_device(sel, x.device)
        else:
            sel, _ = self._visible_indices(bsz, seqlen, host_seqlens, x.device, params, cache_seqlens)

        second = copy.copy(self)
        second.__class__ = _SecondPass
        second.indexer_mode = None
        second.window = self.loop_window
        second.pool_offset = offset
        win, _ = second._visible_indices(bsz, seqlen, host_seqlens, x.device, params, cache_seqlens)
        win = torch.where(win >= 0, win + offset, win)

        params["mla_selection"] = (torch.cat((sel, win), dim = 1).contiguous(), 0)
        return second._attend(
            x, bsz, seqlen, params, pool_k, pool_v,
            torch.cat((block_table, block_table + pages), dim = 1).contiguous(),
            cache_seqlens,
            append = append,
            host_seqlens = host_seqlens,
        )

    @override
    def decode_flash_attn(self, x, bsz, seqlen, params):
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        host_seqlens = _host_seqlens(params, cache_seqlens)
        if not params.get("layer_instance"):
            y = super().decode_flash_attn(x, bsz, seqlen, params)
            if max(host_seqlens) + seqlen > self.index_topk:
                params.setdefault("glm_loop_selection", {})[self.layer_idx] = params["dsa_topk_indices"]
            return y

        cache = params.get("cache")
        layer = cache if not hasattr(cache, "layers") else cache.layers[self.layer_idx, 1]
        block_table = get_for_device(params, "block_table", self.device)
        return self._attend_second(
            x, bsz, seqlen, params, layer.pool_k, layer.pool_v, block_table, layer.shape_c[0], cache_seqlens,
            host_seqlens,
            append = lambda ckv, k_pe: layer.update_kv_direct(cache_seqlens, block_table, ckv, k_pe, seqlen),
        )

    @override
    def decode_flash_attn_nc(self, x, bsz, seqlen, params):
        # Cache-less forward (calibration, evaluation). The first pass leaves its rows and selection in params, and
        # during a conversion also in the store that travels with the calibration row
        from ..modules.attention_fn.mla_triton import mla_kv_append
        assert params.get("cache") is None, "Cache provided for attn_mode: flash_attn_nc"

        pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
        dev = x.device
        n = bsz * pages
        pool_k = torch.empty((2 * n, PAGE_SIZE, 1, self.kv_lora_rank), dtype = torch.half, device = dev)
        pool_v = torch.empty((2 * n, PAGE_SIZE, 1, self.qk_rope_head_dim), dtype = torch.half, device = dev)
        block_table = torch.arange(n, dtype = torch.int32, device = dev).view(bsz, pages)
        cache_seqlens = torch.zeros((bsz,), dtype = torch.int32, device = dev)
        host_seqlens = [0] * bsz
        key = f"glm_loop_kv_{self.layer_idx}"
        preserve = params.get("quant_preserve")

        def append(first_page):
            def fn(ckv, k_pe):
                mla_kv_append(
                    ckv.reshape(bsz, seqlen, self.kv_lora_rank), k_pe.reshape(bsz, seqlen, self.qk_rope_head_dim),
                    pool_k[first_page : first_page + n], pool_v[first_page : first_page + n], block_table,
                    cache_seqlens,
                )
            return fn

        if not params.get("layer_instance"):
            y = self._attend(
                x, bsz, seqlen, params, pool_k[:n], pool_v[:n], block_table, cache_seqlens,
                append = append(0),
                host_seqlens = host_seqlens,
            )
            sel = params["dsa_topk_indices"] if seqlen > self.index_topk else None
            if preserve is not None:
                preserve[key] = tuple(None if t is None else t.cpu() for t in (pool_k[:n], pool_v[:n], sel))
            else:
                params[key] = (pool_k[:n].clone(), pool_v[:n].clone(), sel)
            return y

        k1, v1, sel = params.pop(key)
        if preserve is not None:
            preserve.pop(key, None)
        pool_k[:n].copy_(k1)
        pool_v[:n].copy_(v1)
        if sel is not None:
            params.setdefault("glm_loop_selection", {})[self.layer_idx] = sel
        return self._attend_second(
            x, bsz, seqlen, params, pool_k, pool_v, block_table, n, cache_seqlens, host_seqlens, append = append(n),
        )

    @override
    def tp_export(self, plan, producer):
        raise NotImplementedError("Tensor parallelism is not supported for GlmLoop")


class GlmLoopBlock(TransformerBlock):
    """
    Decoder layer inside the loop. The first one keeps the pass's input and computes its gate, the last one applies it
    """

    def __init__(self, *args, loop_first: bool, loop_last: bool, loop_passes: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_first = loop_first
        self.loop_last = loop_last
        self.loop_passes = loop_passes
        self.gates = None

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.loop_first:
            def raw(name):
                return self.config.stc.get_tensor(name, device, allow_bf16 = True, no_defer = True, arena = False).float()
            self.gates = [
                (raw(f"loop_region_gate_1_{p}.weight"), raw(f"loop_region_gate_1_{p}.bias"))
                for p in range(self.loop_passes)
            ]

    @override
    def unload(self):
        super().unload()
        self.gates = None

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        preserve = params.get("quant_preserve")

        if self.loop_first:
            assert "resid_pending" not in params, "GlmLoop: the layer before the loop deferred its residual"
            weight, bias = self.gates[params.get("layer_instance") or 0]
            x_f = x.float()
            gate = torch.sigmoid(F.linear(F.rms_norm(x_f, (x_f.shape[-1],)), weight, bias))
            state = (x.clone(), gate)
            params["glm_loop_state"] = state
            if preserve is not None:
                preserve["glm_loop_state"] = tuple(t.cpu() for t in state)

        if self.loop_last:
            params.pop("resid_defer", None)

        x = super().forward(x, params, out_dtype)

        if self.loop_last:
            x_in, gate = params.pop("glm_loop_state")
            if preserve is not None:
                preserve.pop("glm_loop_state", None)
            x_in = x_in.to(x.device).float()
            x = (x_in + gate.to(x.device) * (x.float() - x_in)).to(x.dtype)
        return x

    @override
    def tp_export(self, plan, producer):
        raise NotImplementedError("Tensor parallelism is not supported for GlmLoop")


class GlmLoopModel(GlmMoeDsaModel):
    config_class = GlmLoopConfig

    def __init__(
        self,
        config: GlmLoopConfig,
        key_prefix: str = "model.language_model",
        **kwargs
    ):
        loop_map = config.loop_layer_map()
        assert not config.layer_map_str and config.layer_map in (None, loop_map), \
            "GlmLoop: the layer map is fixed by the model's loop configuration"
        config.layer_map = loop_map

        super().__init__(config, key_prefix = key_prefix, **kwargs)

        for idx in range(config.loop_start, config.loop_end):
            block = self.modules[self.first_block_idx + idx]
            self.modules[self.first_block_idx + idx] = GlmLoopBlock(
                config = config,
                key = block.key,
                layer_idx = idx,
                attn_norm = block.attn_norm,
                attn = GlmLoopAttention(
                    config = config,
                    key = block.attn.key,
                    layer_idx = idx,
                    hidden_size = config.hidden_size,
                    num_q_heads = config.num_q_heads,
                    kv_lora_rank = config.kv_lora_rank,
                    qk_nope_head_dim = config.qk_nope_head_dim,
                    qk_rope_head_dim = config.qk_rope_head_dim,
                    v_head_dim = config.v_head_dim,
                    rope_settings = config.rope_settings,
                    q_lora_rank = config.q_lora_rank,
                    sm_scale = config.sm_scale,
                    rms_norm_eps = config.rms_norm_eps,
                    qmap = "block.attn",
                    out_dtype = torch.float,
                    select_hq_bits = 2,
                    indexer_mode = config.indexer_types[idx],
                    index_n_heads = config.index_n_heads,
                    index_head_dim = config.index_head_dim,
                    index_topk = config.index_topk,
                    loop_window = config.loop_window,
                ),
                mlp_norm = block.mlp_norm,
                mlp = block.mlp,
                loop_first = idx == config.loop_start,
                loop_last = idx == config.loop_end - 1,
                loop_passes = config.loop_passes,
            )

        self.caps.update({"supports_tp": False})

    @override
    def conversion_schedule(self):
        # The looped layers quantize on their last pass, against the Hessians of both passes
        c = self.config
        first = self.first_block_idx
        loop = range(first + c.loop_start, first + c.loop_end)
        steps = [(i, 0, "full") for i in range(loop.start)]
        for p in range(c.loop_passes):
            steps += [(i, p, "full" if p == c.loop_passes - 1 else "capture") for i in loop]
        steps += [(i, 0, "full") for i in range(loop.stop, len(self.modules))]
        return steps

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: GlmLoopConfig) -> dict:
        # The loop gates lie outside every module's key prefix
        t = {}
        for p in range(config.loop_passes):
            t.update(config.stc.list_tensors(prefix = f"loop_region_gate_1_{p}"))
        assert len(t) == 2 * config.loop_passes, "GlmLoop: loop gates missing from the source model"
        return t

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = "[gMASK]<sop>"
        if system_prompt:
            p += f"<|system|>{system_prompt}"
        p += f"<|user|>{prompt}<|assistant|><think>"
        return p
