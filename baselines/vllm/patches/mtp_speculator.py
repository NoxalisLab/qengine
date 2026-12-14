# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# qengine baseline (local change): adds an optional hybrid proposer on top of the stock MTP speculator.
# With QPERF_HYBRID_NGRAM="<min>,<max>" set:
#   - if the last tokens match an earlier n-gram of the request (prompt or output), the draft slots are the
#     tokens that followed that n-gram (prompt-lookup drafting, free);
#   - otherwise the MTP head proposes QPERF_HYBRID_MTP_STEPS tokens (default 1) and the remaining slots are
#     empty: they hold -1, the engine's own "no draft" marker, which the rejection kernels always reject,
#     and their routed experts are skipped (see patches/model.py). Needs QPERF_EMPTY_SLOTS=1.
# With QPERF_DEPTH_THRESHOLD=<p> set (and QPERF_HYBRID_MTP_STEPS > 1), deeper MTP drafts are only verified
# when the draft head is confident, so an unlikely draft no longer costs a full expert read; when the first
# draft is already below the threshold, the deeper drafts are not computed at all.
# Every emitted token is still verified by the target model.

import os

import torch

from vllm.distributed.parallel_state import get_tp_group
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

_HYBRID = os.environ.get("QPERF_HYBRID_NGRAM", "")
_EMPTY_SLOTS = os.environ.get("QPERF_EMPTY_SLOTS", "") == "1"
_MTP_STEPS = int(os.environ.get("QPERF_HYBRID_MTP_STEPS", "1"))
# Confidence-gated depth: MTP draft j is kept only while the product of the draft head's top
# probabilities for drafts 0..j stays above this threshold; dropped slots become empty slots.
_DEPTH_THRESHOLD = float(os.environ.get("QPERF_DEPTH_THRESHOLD", "0"))
_DEBUG = os.environ.get("QPERF_DEBUG", "") == "1"
# QPERF_SKIP_DEEP=0 keeps computing every MTP draft even when it cannot pass the depth gate.
_SKIP_DEEP = os.environ.get("QPERF_SKIP_DEEP", "1") == "1"


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False

    def __init__(self, vllm_config, device, req_states=None):
        super().__init__(vllm_config, device)
        self._hybrid = None
        self._qperf_dbg = [0, 0.0, 0.0, 0]
        self._qperf_step = 0
        self._qperf_conf = torch.ones(
            (vllm_config.scheduler_config.max_num_seqs, max(1, self.num_speculative_steps)),
            dtype=torch.float32,
            device=device,
        )
        self._qperf_gate = _EMPTY_SLOTS and _DEPTH_THRESHOLD > 0 and _MTP_STEPS > 1
        self._qperf_live = False
        if self._qperf_gate:
            print(
                f"qperf depth gate: mtp steps {_MTP_STEPS}, threshold {_DEPTH_THRESHOLD}, "
                f"slots {self.num_speculative_steps}",
                flush=True,
            )
        if _HYBRID and _EMPTY_SLOTS and req_states is not None:
            from vllm.triton_utils import triton

            min_n, max_n = (int(x) for x in _HYBRID.split(","))
            assert 1 <= min_n <= max_n
            max_model_len = vllm_config.model_config.max_model_len
            block_l = 256 if max_model_len >= 1024 else 128
            n_blocks = triton.cdiv(max_model_len, block_l)
            max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self._hybrid = {
                "req_states": req_states,
                "min_n": min_n,
                "max_n": max_n,
                "block_l": block_l,
                "n_blocks": n_blocks,
                "L": max_model_len,
                "scratch": torch.zeros((max_num_reqs, n_blocks), dtype=torch.int64, device=device),
                "drafts": torch.zeros((max_num_reqs, self.num_speculative_steps), dtype=torch.int64, device=device),
                "filler": torch.full((max_num_reqs,), -1, dtype=torch.int64, device=device),
            }
            print(
                f"qperf hybrid proposer: ngram {min_n}..{max_n}, mtp steps {_MTP_STEPS}, "
                f"slots {self.num_speculative_steps}, empty slots marked -1",
                flush=True,
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        *args,
        **kwargs,
    ):
        hyb = self._hybrid
        requested = kwargs.get("num_speculative_tokens")
        steps = self.num_speculative_steps
        # The scheduler may ask for fewer drafts than the maximum (dynamic draft width);
        # the runner marks the slots beyond the requested width as empty itself.
        width = steps if requested is None else min(requested, steps)
        mtp_steps = min(_MTP_STEPS, width)
        active = hyb is not None or self._qperf_gate
        if not active or kwargs.get("dummy_run") or width == 0:
            return super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                *args, **kwargs,
            )

        kwargs["num_speculative_tokens"] = mtp_steps
        self._qperf_step = 0
        self._qperf_live = True
        try:
            drafts = super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                *args, **kwargs,
            )
        finally:
            self._qperf_live = False
        num_reqs = input_batch.num_reqs
        if mtp_steps < steps:
            drafts[:, mtp_steps:] = -1
        if self._qperf_gate and mtp_steps > 1:
            joint = torch.cumprod(self._qperf_conf[:num_reqs, :mtp_steps], dim=1)
            keep = joint >= _DEPTH_THRESHOLD
            keep[:, 0] = True
            if _DEBUG:
                self._qperf_dbg[0] += 1
                self._qperf_dbg[1] += keep[:, 1:].sum().item()
                self._qperf_dbg[2] += joint[:, 1].sum().item()
                if self._qperf_dbg[0] % 100 == 0:
                    n, kept, conf, skipped = self._qperf_dbg
                    print(
                        f"qperf gate: {n} steps, kept {kept / n:.2f} deep slots per step, "
                        f"mean joint conf {conf / n:.3f}, deep drafting skipped on {skipped} steps",
                        flush=True,
                    )
            drafts[:, :mtp_steps] = torch.where(
                keep, drafts[:, :mtp_steps], torch.full_like(drafts[:, :mtp_steps], -1)
            )
        if hyb is None:
            return drafts

        from vllm.triton_utils import triton
        from vllm.v1.worker.gpu.spec_decode.ngram.speculator import (
            _ngram_finalize_kernel,
            _ngram_scan_kernel,
        )

        req_states = hyb["req_states"]
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping
        _ngram_scan_kernel[(num_reqs, hyb["n_blocks"])](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            hyb["scratch"],
            hyb["scratch"].stride(0),
            hyb["L"],
            hyb["min_n"],
            hyb["max_n"],
            max(1, triton.next_power_of_2(hyb["max_n"])),
            hyb["block_l"],
            num_warps=4,
            num_stages=2,
        )
        _ngram_finalize_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            hyb["filler"],
            hyb["scratch"],
            hyb["scratch"].stride(0),
            hyb["drafts"],
            hyb["L"],
            hyb["n_blocks"],
            steps,
            max(1, triton.next_power_of_2(steps)),
            max(1, triton.next_power_of_2(hyb["n_blocks"])),
            num_warps=2,
            num_stages=1,
        )
        looked_up = hyb["drafts"][:num_reqs]
        matched = (looked_up[:, :1] >= 0).expand(-1, steps)
        drafts.copy_(torch.where(matched, looked_up, drafts))
        return drafts

    def _run_multi_step_decode(
        self,
        input_batch,
        num_rejected,
        num_reqs,
        skip_attn,
        dp_sync_state,
        seq_lens_cpu_upper_bound,
        is_profile,
        num_speculative_steps,
    ):
        if self._qperf_gate and self._qperf_live and _SKIP_DEEP:
            # A deeper draft is only kept while the joint confidence stays above the
            # threshold, so when the first draft of every request is already below it,
            # no deeper draft can be kept: do not compute them. The ranks vote through
            # one all-reduce so that they always take the same branch.
            vote = (self._qperf_conf[:num_reqs, 0].max() >= _DEPTH_THRESHOLD).view(1).float()
            tp_group = get_tp_group()
            if tp_group.world_size > 1:
                vote = tp_group.all_reduce(vote)
            if vote.item() == 0:
                self._qperf_conf[:num_reqs, 1:] = 0
                if _DEBUG:
                    self._qperf_dbg[3] += 1
                return
        return super()._run_multi_step_decode(
            input_batch,
            num_rejected,
            num_reqs,
            skip_attn,
            dp_sync_state,
            seq_lens_cpu_upper_bound,
            is_profile,
            num_speculative_steps,
        )

    def compute_draft_logits(self, hidden_states, spec_step_idx):
        logits = super().compute_draft_logits(hidden_states, spec_step_idx)
        if self._qperf_gate:
            # Indexed by the GPU step counter so the write stays correct when the
            # multi-step decode is replayed from a captured CUDA graph.
            n = logits.shape[0]
            if n <= self._qperf_conf.shape[0]:
                top = torch.softmax(logits.float(), dim=-1).max(dim=-1, keepdim=True).values
                col = self.current_draft_step.clamp(max=self._qperf_conf.shape[1] - 1)
                self._qperf_conf[:n].scatter_(1, col.view(1, 1).expand(n, 1), top)
        return logits

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        if _EMPTY_SLOTS:
            # The drafter only reads accepted positions, never an empty slot; this keeps
            # its padded rows valid whatever they held.
            self.input_buffers.input_ids.clamp_(min=0)
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
