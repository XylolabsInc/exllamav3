import torch

from ...cache import CacheLayer_fp16
from ...cache.mla import MLARingLayerState, RING_MARGIN
from ...util.device_copy import to_device
from ...util.ling_dspark_torch import append_geometry, block_mla, interleaved_rope
from ..mla_attn import MLAttention


class LingDSparkAttention(MLAttention):
    """Text-only block MLA. Only target-derived rows enter the FP16 recurrent ring."""

    def __init__(self, *args, context_window, **kwargs):
        # MLARingState stores window - 1 history rows for causal attention. DSpark's
        # contract is context_window past rows plus a separate, transient five-row block.
        super().__init__(*args, window=context_window + 1, window_ring=True, **kwargs)
        self.context_window = context_window

    def make_layer_state(self, layer_type, kwargs, max_batch_size, max_history, cache_id):
        if not issubclass(layer_type, CacheLayer_fp16):
            raise ValueError("Ling DSpark requires an FP16 draft cache.")
        return MLARingLayerState(self, max_batch_size, max_history, cache_id)

    def _layer_state(self, state):
        return state.cache.get_recurrent_layer((self.layer_idx, 0))

    def project_rows(self, x, positions, params):
        kv = self.kv_a_proj_with_mqa.forward(x, params)
        latent, key_rope = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        latent = self.kv_a_layernorm.forward(latent.contiguous(), params, out_dtype=torch.half)
        key_rope = interleaved_rope(key_rope, positions, self.rope.inv_freq)
        return latent, key_rope

    def forward(self, x, params, out_dtype=None):
        bsz, n, _ = x.shape
        states = params["recurrent_states"]
        starts = params["_ling_dspark_positions"]
        positions = params.get("_ling_dspark_rope_positions")
        if positions is None:
            positions = torch.tensor(starts, device=x.device)[:, None] + torch.arange(n, device=x.device)
        else:
            positions = to_device(positions, x.device)
        q = self.project_q(x, params).reshape(bsz, n, self.num_q_heads, self.qk_head_dim)
        q, q_rope = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        q_rope = interleaved_rope(q_rope, positions, self.rope.inv_freq)
        latent, key_rope = self.project_rows(x, positions, params)
        gates = self.head_gate.forward(x, params, out_dtype=torch.float)

        history = []
        for state, p in zip(states, starts):
            begin = max(0, p - self.context_window) - state.window_beg
            end = p - state.window_beg
            if begin < 0:
                raise RuntimeError(f"Ling DSpark lost committed history at position {p}.")
            history.append(tuple(rows[state.slot, begin:end, 0] for rows in self._layer_state(state).slot_rows()))
        w_k = self.w_uk_flat.view(self.kv_lora_rank, self.num_q_heads, self.qk_nope_head_dim).transpose(0, 1)
        w_v = self.w_uv_flat.view(self.kv_lora_rank, self.num_q_heads, self.v_head_dim).transpose(0, 1)
        out = block_mla(q, q_rope, latent, key_rope, history, w_k, w_v, self.sm_scale, gates)
        return self.o_proj.forward(out.flatten(-2).to(x.dtype), params, out_dtype=out_dtype)

    def plan_context(self, states, positions, lengths):
        plan = []
        for state, position, length in zip(states, positions, lengths):
            if not length:
                plan.append(None)
                continue
            if state is None or position != state.position:
                raise RuntimeError(f"Ling DSpark context write at {position} is out of sequence.")
            new_start, retained, skip = append_geometry(
                position, state.window_beg, length, self._layer_state(state).ring_rows,
                self.context_window, RING_MARGIN,
            )
            plan.append((new_start, retained, skip, length))
        return plan

    def write_context(self, states, plan, projections):
        for i, (state, write) in enumerate(zip(states, plan)):
            if write is None:
                continue
            start, retained, skip, length = write
            layer = self._layer_state(state)
            layer.move(state.slot, start - state.window_beg, retained)
            for ring, projected in zip(layer.slot_rows(), projections):
                ring[state.slot, retained:retained + length - skip, 0].copy_(projected[i, skip:length])

    @staticmethod
    def commit_context(states, plan):
        for state, write in zip(states, plan):
            if write is not None:
                start, _, _, length = write
                state.window_beg = start
                state.position += length
                state.settled = state.position
                state.last_history = 0
