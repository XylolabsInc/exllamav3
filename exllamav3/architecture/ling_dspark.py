from copy import copy
import os
import weakref

import torch
from torch.nn import functional as F

from ..cache.mla import MLARingState
from ..model.model import Model
from ..modules import BlockSparseMLP, Embedding, Linear, RMSNorm, TransformerBlock
from ..modules.arch_specific.ling_dspark import LingDSparkAttention
from ..util.device_copy import to_device
from ..util.ling_dspark_torch import greedy_markov
from ..util.rope import RopeStyle
from .bailing_hybrid import bailing_mla, bailing_moe


class LingDSparkModel(Model):
    """DSpark companion with a target-derived context and borrowed vocabulary weights."""

    def __init__(self, target_config, **kwargs):
        bundle = target_config.dspark_bundle
        draft = bundle.metadata["dspark_config"]
        config = copy(target_config)
        config.config_dict = {
            **target_config.config_dict,
            **target_config.config_dict.get("text_config", {}),
            **draft,
            "layer_group_size": 1,
            "index_compress_ratio": 1,
            "first_k_dense_replace": 0,
            "num_nextn_predict_layers": 0,
            "expert_swiglu_limit_list": [0] * draft["num_hidden_layers"],
            "share_expert_swiglu_limit_list": [0] * draft["num_hidden_layers"],
        }
        config.stc = target_config.dspark_stc
        config.model_classes = {}
        config.layer_map = config.layer_map_str = None
        config._read_model_config()

        self.tap_ids = tuple(draft["target_layer_ids"])
        config.block_size = draft["block_size"]
        self.mask_token_id = draft["mask_token_id"]
        self.context_window = draft["swa_window_size"]
        self.markov_rank = draft["markov_rank"]
        self.confidence_head_pre_norm = os.environ.get("EXL3_DSPARK_CONFIDENCE_PRE_NORM") == "1"
        if (draft.get("attention_type") != "mla" or config.num_hidden_layers != 3
                or config.block_size != 5 or config.rope_settings.rope_style != RopeStyle.GPTJ
                or not config.head_gate or config.q_lora_rank is None
                or config.rope_settings.rope_scaling is not None):
            raise ValueError("Ling DSpark v1 requires three head-gated interleaved-RoPE MLA blocks of width five.")
        if (draft.get("num_target_layers") != target_config.num_hidden_layers or not self.tap_ids
                or len(self.tap_ids) != len(set(self.tap_ids))
                or any(not 0 <= i < target_config.num_hidden_layers for i in self.tap_ids)):
            raise ValueError("Ling DSpark target depth or residual tap IDs do not match the target.")
        if (draft.get("markov_head_type") != "vanilla" or not draft.get("confidence_head_with_markov")
                or self.markov_rank <= 0
                or not 0 <= self.mask_token_id < config.vocab_size or self.context_window <= 0):
            raise ValueError("Invalid Ling DSpark v1 Markov, confidence or window configuration.")
        export_order = sorted(self.tap_ids)
        self.tap_order = tuple(export_order.index(i) for i in self.tap_ids)
        self.target_depth = target_config.num_hidden_layers
        super().__init__(config, **kwargs)

        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.target_proj = Linear(config, "dspark.target_proj", hidden * len(self.tap_ids), hidden,
                                  qmap="dspark.input", qbits_key="mtp_bits", out_dtype=torch.half, trim_padded_out=True)
        self.target_norm = RMSNorm(config, "dspark.target_norm", eps, out_dtype=torch.half)
        self.modules = [self.target_proj, self.target_norm]
        self.first_block_idx = len(self.modules)
        self.blocks = []
        for i in range(config.num_hidden_layers):
            key = f"dspark.layers.{i}"
            attention = bailing_mla(config, f"{key}.attention", i, qbits_key="mtp_bits",
                                    attention_cls=LingDSparkAttention, context_window=self.context_window)
            block = TransformerBlock(
                config=config, key=key, layer_idx=i,
                attn_norm=RMSNorm(config, f"{key}.input_layernorm", eps), attn=attention,
                mlp_norm=RMSNorm(config, f"{key}.post_attention_layernorm", eps),
                mlp=bailing_moe(config, f"{key}.mlp", 0.0, 0.0, qbits_key="mtp_bits"),
            )
            self.blocks.append(block)
        self.modules.extend(self.blocks)
        self.last_kv_module_idx = len(self.modules) - 1

        self.final_norm = RMSNorm(config, "dspark.final_layernorm", eps, out_dtype=torch.half)
        self.markov_w1 = Embedding(config, "dspark.markov_head.markov_w1", config.vocab_size,
                                   self.markov_rank, allow_table=False)
        self.markov_w1.caps["prefer_cpu"] = False
        self.markov_w2 = Linear(config, "dspark.markov_head.markov_w2", self.markov_rank, config.vocab_size, pad_to=1)
        self.confidence = Linear(config, "dspark.confidence_head.proj", hidden + self.markov_rank, 1, pad_to=1)
        self.modules.extend((self.final_norm, self.markov_w1, self.markov_w2, self.confidence))

        self.attention = [block.attn for block in self.blocks]
        self.attached_model = None
        self.caps.update({
            "supports_tp": False,
            "autosplit_load_fwd": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.block_size,
            "recurrent_states": True,
        })
        self.recurrent_state_cls = MLARingState
        self.draft_verifier_params["export_state_layers"] = set(self.tap_ids)
        self._bind_weights()

    def _bind_weights(self):
        """Validate the checkpoint layout from the instantiated modules without reading payloads."""
        cfg = self.config
        quantizable = {}
        self.source_shapes = {f"{self.confidence.key}.bias": (1,)}
        for module in self:
            key = module.key
            if isinstance(module, Linear):
                self.source_shapes[f"{key}.weight"] = (module.out_features_unpadded, module.in_features_unpadded)
                if module.qmap is not None:
                    quantizable[f"{key}.weight"] = module
                    # mtp_bits is the exact rate for the draft, even when the target uses --hq.
                    module.select_hq_bits = 0
            elif isinstance(module, RMSNorm):
                width = {
                    "q_a_layernorm": cfg.q_lora_rank,
                    "kv_a_layernorm": cfg.kv_lora_rank,
                }.get(key.rsplit(".", 1)[-1], cfg.hidden_size)
                self.source_shapes[module.tensor_key] = (width,)
            elif isinstance(module, Embedding):
                self.source_shapes[f"{key}.weight"] = (cfg.vocab_size, self.markov_rank)
            elif isinstance(module, BlockSparseMLP):
                self.source_shapes[f"{key}.{module.e_score_correction_bias_key}"] = (cfg.num_experts,)
            elif isinstance(module, LingDSparkAttention):
                self.source_shapes[f"{key}.kv_b_proj.weight"] = (
                    cfg.num_q_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank,
                )

        self.quantizable_keys = set(quantizable)
        missing, bound = [], set()
        for key, shape in self.source_shapes.items():
            meta = cfg.stc.get_tensor_meta(key)
            linear = quantizable.get(key)
            if linear is not None and linear.is_exl3_storage(linear.key):
                bound.update(f"{linear.key}.{suffix}" for suffix in ("su", "sv", "suh", "svh", "trellis", "mul1", "mcg"))
            elif meta is None:
                missing.append(key)
            else:
                bound.add(key)
                if tuple(meta[key]["shape"]) != shape:
                    raise ValueError(f"Ling DSpark tensor {key} has shape {meta[key]['shape']}, expected {shape}.")
        if missing:
            raise ValueError(f"Ling DSpark bundle is missing {len(missing)} required tensors, starting with {missing[0]}.")
        extra = sorted(key for key in cfg.stc.tensor_file_map if key.startswith("dspark.") and key not in bound)
        if extra:
            raise ValueError(f"Unexpected Ling DSpark tensor {extra[0]}.")

    def attach_to(self, target):
        if target.loaded_tp or target.layer_map():
            raise ValueError("Ling DSpark requires a layer-split target in the checkpoint's layer order.")
        if (target.config.hidden_size != self.config.hidden_size or target.config.vocab_size != self.config.vocab_size
                or target.config.num_hidden_layers != self.target_depth):
            raise ValueError("Ling DSpark target dimensions do not match the bundle.")
        target.find_module("model.word_embeddings")
        target.find_module("lm_head")
        self.attached_model = weakref.ref(target)

    @torch.inference_mode()
    def forward(self, input_ids, params, *, rope_positions=None, trace=None, **kwargs):
        if input_ids.ndim != 2 or input_ids.shape[1] != 1:
            raise ValueError("Ling DSpark expects one anchor per request.")
        positions = params["cache_seqlens"].tolist()
        states = params["recurrent_states"]
        if len(positions) != len(states) or len(positions) != input_ids.shape[0] or any(
            state is None or p != state.position for p, state in zip(positions, states)
        ):
            raise RuntimeError("Ling DSpark context and anchor positions differ.")
        params["_ling_dspark_positions"] = positions
        params["_ling_dspark_anchor"] = input_ids[:, 0]
        params["_ling_dspark_rope_positions"] = rope_positions
        tokens = torch.cat((input_ids, input_ids.new_full((input_ids.shape[0], self.config.block_size - 1), self.mask_token_id)), dim=1)
        embedding = self.attached_model().find_module("model.word_embeddings")
        x = embedding.forward(embedding.prepare_for_device(tokens, params), params).float()
        for i, block in enumerate(self.blocks):
            x = block.forward(block.prepare_for_device(x, params), params)
            if trace is not None:
                trace[f"h{i}"] = x.clone()
        x = self.final_norm.prepare_for_device(x, params)
        if self.confidence_head_pre_norm:
            params["_ling_dspark_prenorm"] = x
        return self.final_norm.forward(x, params)

    @torch.inference_mode()
    def sample_from_state(self, state, params, *, trace=None):
        head = self.attached_model().find_module("lm_head")
        logits = head.forward(head.prepare_for_device(state, params), params)
        device = self.markov_w2.device
        logits = to_device(logits[..., :self.config.vocab_size], device)
        anchor = to_device(params["_ling_dspark_anchor"], device)

        def embed_previous(ids):
            embedding = self.markov_w1.forward(to_device(ids[:, None], self.markov_w1.device), {}, out_dtype=state.dtype)
            return to_device(embedding[:, 0], device)

        def project_bias(embedding):
            return self.markov_w2.forward(embedding[:, None], {}, out_dtype=torch.float)[:, 0]

        adjusted_logits = [] if trace is not None else None
        ids, previous = greedy_markov(logits, anchor, embed_previous, project_bias, adjusted_logits)
        if trace is not None:
            trace["logits_base"] = logits
            trace["logits_markov"] = torch.stack(adjusted_logits, dim=1)
        cdev = self.confidence.device
        hidden = params["_ling_dspark_prenorm"] if self.confidence_head_pre_norm else state
        features = torch.cat((to_device(hidden, cdev).float(), to_device(previous, cdev).float()), dim=-1)
        # The publisher evaluates this small projection in FP32.
        projection = self.confidence.inner
        weight = projection.get_weight_tensor().T.float()
        bias = projection.get_bias_tensor().float()
        scores = F.linear(features, weight, bias).squeeze(-1).sigmoid()
        params["draft_confidence_len"] = self.config.block_size
        # The generator's confidence layout reserves the first column for the anchor.
        params["draft_conf"] = torch.cat((torch.ones_like(scores[:, :1]), scores), dim=1)
        return ids

    @torch.inference_mode()
    def update_kv_from_target(self, target_hidden, cache, params, lengths=None, *, rope_positions=None):
        states = params["recurrent_states"]
        positions = params["cache_seqlens"].tolist()
        if not target_hidden or len(target_hidden) != len(self.tap_ids):
            raise ValueError("Ling DSpark requires every configured target residual tap.")
        batch, rows, hidden = target_hidden[0].shape
        if hidden != self.config.hidden_size or any(t.shape != (batch, rows, hidden) for t in target_hidden):
            raise ValueError("Ling DSpark target residual taps must have matching batch, token and hidden dimensions.")
        lengths = [rows] * batch if lengths is None else list(lengths)
        if not len(lengths) == len(positions) == len(states) == batch or any(not 0 <= n <= rows for n in lengths):
            raise ValueError("Ling DSpark got invalid accepted-prefix lengths.")
        if rope_positions is not None and rope_positions.shape != (batch, rows):
            raise ValueError("Ling DSpark context RoPE positions must match the target rows.")
        width = max(lengths, default=0)
        if not width:
            return
        plan = self.attention[0].plan_context(states, positions, lengths)
        taps = torch.cat([to_device(target_hidden[i][:, :width], self.target_proj.device) for i in self.tap_order], dim=-1)
        context = self.target_proj.forward(taps, {})
        context = self.target_norm.forward(to_device(context, self.target_norm.device), {})
        projections = []
        for attn in self.attention:
            x = to_device(context, attn.device)
            if rope_positions is None:
                pos = torch.tensor(positions, device=x.device)[:, None] + torch.arange(width, device=x.device)
            else:
                pos = to_device(rope_positions[:, :width], x.device)
            projections.append(attn.project_rows(x, pos, {}))
        for attn, projected in zip(self.attention, projections):
            attn.write_context(states, plan, projected)
        self.attention[0].commit_context(states, plan)
