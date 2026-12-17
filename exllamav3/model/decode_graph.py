from __future__ import annotations

import logging
from collections import OrderedDict
import os
import torch

from ..constants import PAGE_SIZE
from ..util.tensor import get_for_device

logger = logging.getLogger("exllamav3")

_EXL3_INNER_GRAPHS_OFF = os.environ.get("EXL3_GRAPHS", "1") == "0"
_DECODE_GRAPH_ENABLE = (os.environ.get("EXL3_DECODE_GRAPH", "1") != "0") and _EXL3_INNER_GRAPHS_OFF
_PREFILL_GRAPH_ENABLE = (os.environ.get("EXL3_PREFILL_GRAPH", "1") != "0") and _DECODE_GRAPH_ENABLE
_PREFILL_QLENS = (32, 64, 128, 256)
_MAX_PREFILL_GRAPH_BSZ = int(os.environ.get("EXL3_MAX_PREFILL_GRAPH_BSZ", "8"))
_BT_WIDTH_BUCKETS = (64, 256)
_SEQ_BUCKETS = (256, 1024, 2048, 4096, 8192, 16384, 65536)
_MAX_GRAPH_BSZ = 64
_MAX_CACHED_GRAPHS = 256


def _pick_bt_bucket(num_pages: int) -> int | None:
    for b in _BT_WIDTH_BUCKETS:
        if num_pages <= b:
            return b
    return None


def _pick_seq_bucket(max_seq: int, bt_bucket: int, qsa_thr: int | None, qsa_sparse: bool) -> int:
    hi = bt_bucket * PAGE_SIZE - 1
    if not qsa_sparse and qsa_thr is not None:
        hi = min(hi, qsa_thr - 1)
    for b in _SEQ_BUCKETS:
        if max_seq + 1 <= b:
            return min(b - 1, hi)
    return hi


def _clone_export_states(es):
    if isinstance(es, dict):
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in es.items()}
    if isinstance(es, list):
        return [v.clone() if isinstance(v, torch.Tensor) else v for v in es]
    return es


class _GraphSlot:
    __slots__ = (
        "graph",
        "prefix_graph",
        "static_emb_gpu",
        "prefix_out",
        "static_x",
        "static_bt",
        "static_cs_cpu",
        "static_cs_gpu",
        "static_pos_gpu",
        "static_rslots_gpu",
        "static_rslots_scan_gpu",
        "static_rslots_scan_in_gpu",
        "graph_out",
        "export_states",
    )

    def __init__(self):
        self.graph = None
        self.prefix_graph = None
        self.static_emb_gpu = None
        self.prefix_out = None
        self.static_x = None
        self.static_bt = None
        self.static_cs_cpu = None
        self.static_cs_gpu = None
        self.static_pos_gpu = None
        self.static_rslots_gpu = None
        self.static_rslots_scan_gpu = None
        self.static_rslots_scan_in_gpu = None
        self.graph_out = None
        self.export_states = None


class DecodeGraphRunner:
    """Whole-model CUDA Graph runner for single-GPU paged q_len==1 decode."""

    def __init__(self, model):
        self.model = model
        self.enabled = _DECODE_GRAPH_ENABLE
        self._device: torch.device | None = None
        self._checked_model = False
        self._eligible_model = False
        self._start_idx: int = 1
        self._ple_idx: int = -1
        self._has_prefix_graph: bool = False
        self._qsa_threshold: int | None = None
        self._pool = None
        self._stream: torch.cuda.Stream | None = None
        self._warmed_keys: set = set()
        self._failed_keys: dict = {}
        self._slots: OrderedDict[tuple, _GraphSlot] = OrderedDict()
        self._stat_hits = 0
        self._stat_caps = 0
        self._stat_evicts = 0

    def clear(self):
        self._slots.clear()
        self._warmed_keys.clear()
        self._failed_keys.clear()
        self._pool = None
        self._stream = None
        self._checked_model = False
        self._eligible_model = False
        self._start_idx = 1
        self._ple_idx = -1
        self._has_prefix_graph = False
        self._qsa_threshold = None

    def _inspect_model(self):
        self._checked_model = True
        if not self.enabled or not torch.cuda.is_available():
            self._eligible_model = False
            return
        mods = self.model.modules
        if len(mods) < 4:
            self._eligible_model = False
            return
        devs = {m.device for m in mods if getattr(m, "device", None) is not None and m.device.type == "cuda"}
        if len(devs) != 1:
            self._eligible_model = False
            return
        self._device = next(iter(devs))

        from ..modules.ngram_embedding import NGramEmbedding
        start_idx = 1
        ple_indices = []
        qsa_thr = None
        for idx, m in enumerate(mods):
            has_ngram = isinstance(m, NGramEmbedding) or isinstance(getattr(m, "ple_embedding", None), NGramEmbedding)
            if has_ngram:
                ple_indices.append(idx)
                start_idx = max(start_idx, idx + 1)
            attn = getattr(m, "attn", None)
            qsa = getattr(attn, "qsa_indexer", None) if attn is not None else None
            if qsa is not None and qsa_thr is None:
                qsa_thr = qsa.sparse_threshold()

        if start_idx >= len(mods) - 2:
            self._eligible_model = False
            return

        self._start_idx = start_idx
        self._ple_idx = ple_indices[0] if len(ple_indices) == 1 else -1
        self._has_prefix_graph = (
            os.environ.get("EXL3_PREFIX_GRAPH", "1") != "0"
            and self._ple_idx >= 2
            and self._ple_idx == start_idx - 1
        )
        self._qsa_threshold = qsa_thr
        self._eligible_model = True

    def _can_graph(self, x: torch.Tensor, params: dict) -> bool:
        if not self._checked_model:
            self._inspect_model()
        if not self._eligible_model:
            return False
        if x.dim() != 2:
            return False
        bsz_c, qlen_c = x.shape[0], x.shape[1]
        rec_hist_c = bool(params.get("recurrent_history", False))
        if qlen_c == 1 and not rec_hist_c:
            if bsz_c > _MAX_GRAPH_BSZ:
                return False
        elif rec_hist_c and 2 <= qlen_c <= 4 and params.get("recurrent_spec_step") is None:
            if bsz_c > _MAX_GRAPH_BSZ or os.environ.get("EXL3_MTP_GRAPH", "1") == "0":
                return False
        elif not rec_hist_c and _PREFILL_GRAPH_ENABLE and qlen_c in _PREFILL_QLENS and bsz_c <= _MAX_PREFILL_GRAPH_BSZ and bsz_c * qlen_c <= 2048:
            pass
        else:
            return False
            return False
        if params.get("attn_mode", "flash_attn") != "flash_attn":
            return False
        if "block_table" not in params or "cache_seqlens" not in params or "cache" not in params:
            return False
        for bad in (
            "batch_shape",
            "past_len",
            "embeddings",
            "export_state_layers",
            "position_ids",
            "lora",
            "non_causal_spans",
            "capture",
            "capture_sens",
        ):
            if params.get(bad) is not None:
                return False
        if params.get("recurrent_spec_step") is not None:
            return False
        return True

    def _run_prefix(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        from ..modules.hyperconnections import hc_flush
        h = x
        for m in self.model.modules[: self._start_idx]:
            h = m.forward(h, params)
        hc_flush(params)
        params.pop("gr_weighted", None)
        return h

    def try_forward(self, x: torch.Tensor, params: dict, prefill_only: bool = False) -> torch.Tensor | None:
        if not self._can_graph(x, params):
            return None

        bsz, qlen = x.shape[0], x.shape[1]
        bt = params["block_table"]
        bt_bucket = _pick_bt_bucket(bt.shape[1])
        if bt_bucket is None:
            return None

        cs = params["cache_seqlens"]
        cs_cpu = cs if cs.device.type == "cpu" else cs.cpu()
        max_seq = int(cs_cpu.max().item()) if cs_cpu.numel() else 0
        qsa_sparse = bool(self._qsa_threshold is not None and (max_seq + qlen) > self._qsa_threshold)
        rec_hist = bool(params.get("recurrent_history", False))
        has_rs = bool(params.get("recurrent_states"))
        has_rslots = params.get("recurrent_slots") is not None
        has_rscan = params.get("recurrent_slots_scan") is not None
        has_rscan_in = params.get("recurrent_slots_scan_in") is not None
        exp_norm = params.get("export_state_norm_keys")
        exp_key = tuple(sorted(exp_norm)) if exp_norm else None
        lto = params.get("last_tokens_only")
        cache = params["cache"]

        if qlen == 1 and qsa_sparse and bsz == 1:
            return None
        seq_bucket = None
        sparse_pos = None
        if qsa_sparse and qlen <= 4 and (bsz == 1 or bsz * qlen > 128):
            return None
        if qlen > 4:
            if qsa_sparse:
                if bsz > 4:
                    return None
                sparse_pos = tuple(int(v) for v in cs_cpu.tolist())
            else:
                seq_bucket = _pick_seq_bucket(max_seq + qlen, bt_bucket, self._qsa_threshold, False)
        key = (id(cache), bsz, qlen, bt_bucket, qsa_sparse, seq_bucket, sparse_pos, rec_hist, has_rs, has_rslots, has_rscan, has_rscan_in, exp_key, lto, prefill_only)
        if self._failed_keys.get(key, 0) >= 2:
            return None

        if key not in self._warmed_keys:
            self._warmed_keys.add(key)
            return None

        dev = self._device
        slot = self._slots.get(key)

        if slot is not None:
            self._slots.move_to_end(key)
            self._stat_hits += 1
            if (self._stat_hits & 1023) == 0:
                logger.info(
                    f"[DecodeGraph] hits={self._stat_hits} caps={self._stat_caps} "
                    f"evicts={self._stat_evicts} slots={len(self._slots)}/{_MAX_CACHED_GRAPHS} "
                    f"last_bsz={bsz} bt={bt_bucket}"
                )
            slot.static_cs_cpu.copy_(cs_cpu)
            cs_dev = get_for_device(params, "cache_seqlens", dev)
            slot.static_cs_gpu.copy_(cs_dev)
            pos_dev = get_for_device(params, "positions", dev, None)
            if pos_dev is not None:
                slot.static_pos_gpu.copy_(pos_dev)
            else:
                slot.static_pos_gpu.copy_(cs_dev)

            bt_dev = get_for_device(params, "block_table", dev)
            slot.static_bt[:, : bt_dev.shape[1]].copy_(bt_dev)
            if bt_dev.shape[1] < bt_bucket:
                slot.static_bt[:, bt_dev.shape[1] :].zero_()

            if has_rslots:
                slot.static_rslots_gpu.copy_(get_for_device(params, "recurrent_slots", dev))
            if has_rscan:
                slot.static_rslots_scan_gpu.copy_(get_for_device(params, "recurrent_slots_scan", dev))
            if has_rscan_in:
                slot.static_rslots_scan_in_gpu.copy_(get_for_device(params, "recurrent_slots_scan_in", dev))
            if rec_hist and has_rs:
                rsg = params["recurrent_states"]
                rc = rsg[0].cache
                for l in rc.recurrent_layers.values():
                    if hasattr(l, "spec_shape"):
                        l.spec_shape = (bsz, qlen, 1)

            if slot.prefix_graph is not None:
                from ..modules.hyperconnections import hc_flush
                h0 = self.model.modules[0].forward(x, params)
                slot.static_emb_gpu.copy_(h0, non_blocking = True)
                slot.prefix_graph.replay()
                h_pre = self.model.modules[self._ple_idx].forward(slot.prefix_out, params)
                hc_flush(params)
                params.pop("gr_weighted", None)
                slot.static_x.copy_(h_pre)
            else:
                h_pre = self._run_prefix(x, params)
                slot.static_x.copy_(h_pre)

            slot.graph.replay()
            if slot.export_states:
                params["export_states"] = _clone_export_states(slot.export_states)
            return slot.graph_out if prefill_only else slot.graph_out.clone()

        if qlen > 4:
            pf_keys = [k for k in self._slots if k[2] > 4]
            while len(pf_keys) >= int(os.environ.get("EXL3_MAX_PREFILL_GRAPHS", "32")):
                self._slots.pop(pf_keys.pop(0), None)
                self._stat_evicts += 1
        while len(self._slots) >= _MAX_CACHED_GRAPHS:
            self._slots.popitem(last = False)
            self._stat_evicts += 1

        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream(device = dev)

        slot = _GraphSlot()
        if not self._has_prefix_graph:
            h_pre = self._run_prefix(x, params)
            slot.static_x = h_pre.detach().clone()
        else:
            h0 = self.model.modules[0].forward(x, params)
            slot.static_emb_gpu = h0.to(dev).detach().clone()
        slot.static_bt = torch.zeros((bsz, bt_bucket), dtype = torch.int32, device = dev)
        slot.static_bt[:, : bt.shape[1]].copy_(bt)
        slot.static_cs_cpu = torch.empty((bsz,), dtype = torch.int32, pin_memory = True)
        slot.static_cs_cpu.copy_(cs_cpu)
        slot.static_cs_gpu = slot.static_cs_cpu.to(dev)
        pos = params.get("positions")
        if pos is not None:
            pos_cpu = pos if pos.device.type == "cpu" else pos.cpu()
            slot.static_pos_gpu = pos_cpu.to(dev)
        else:
            slot.static_pos_gpu = slot.static_cs_cpu.to(dev)
        if has_rslots:
            slot.static_rslots_gpu = params["recurrent_slots"].to(dev).clone()
        if has_rscan:
            slot.static_rslots_scan_gpu = params["recurrent_slots_scan"].to(dev).clone()
        if has_rscan_in:
            slot.static_rslots_scan_in_gpu = params["recurrent_slots_scan_in"].to(dev).clone()

        p_cap = {
            "attn_mode": "flash_attn",
            "cache": cache,
            "block_table": slot.static_bt,
            "cache_seqlens": slot.static_cs_cpu,
            "positions": slot.static_pos_gpu,
            "host_seqlens": slot.static_cs_cpu,
            "position": params.get("position", 0),
            "_allow_bc_attn_capture": True,
        }
        if has_rs:
            p_cap["recurrent_states"] = params["recurrent_states"]
        if has_rslots:
            p_cap["recurrent_slots"] = slot.static_rslots_gpu
        if has_rscan:
            p_cap["recurrent_slots_scan"] = slot.static_rslots_scan_gpu
        if has_rscan_in:
            p_cap["recurrent_slots_scan_in"] = slot.static_rslots_scan_in_gpu
        if rec_hist:
            p_cap["recurrent_history"] = True
        if exp_norm:
            p_cap["export_state_norm_keys"] = exp_norm
        if lto is not None:
            p_cap["last_tokens_only"] = lto
        if seq_bucket is not None:
            p_cap["_graph_max_kv_len"] = seq_bucket

        pass

        # Seed dev_cache using util.tensor.get_for_device exact (id(tensor), device) -> (src, dst)
        # format so get_for_device(p_cap, "cache_seqlens", dev) returns our persistent static_cs_gpu
        # instead of allocating a temporary GPU copy that gets freed after capture.
        dev_cache = p_cap.setdefault("dev_cache", {})
        dev_cache[(id(slot.static_cs_cpu), dev)] = (slot.static_cs_cpu, slot.static_cs_gpu)
        dev_cache[(id(slot.static_cs_cpu), torch.device("cpu"))] = (slot.static_cs_cpu, slot.static_cs_cpu)
        dev_cache[(id(slot.static_cs_cpu), "cpu")] = (slot.static_cs_cpu, slot.static_cs_cpu)
        assert get_for_device(p_cap, "cache_seqlens", dev).data_ptr() == slot.static_cs_gpu.data_ptr()
        assert get_for_device(p_cap, "cache_seqlens", "cpu").data_ptr() == slot.static_cs_cpu.data_ptr()
        assert get_for_device(p_cap, "positions", dev).data_ptr() == slot.static_pos_gpu.data_ptr()
        assert get_for_device(p_cap, "block_table", dev).data_ptr() == slot.static_bt.data_ptr()

        try:
            if self._has_prefix_graph:
                from ..modules.hyperconnections import hc_flush
                self._stream.wait_stream(torch.cuda.current_stream(dev))
                pg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(pg, pool = self._pool, stream = self._stream):
                    p_pre = dict(p_cap)
                    p_pre.pop("hc_pending", None)
                    p_pre.pop("gr_weighted", None)
                    hp = slot.static_emb_gpu
                    for idx in range(1, self._ple_idx):
                        hp = self.model.modules[idx].forward(hp, p_pre)
                    hc_flush(p_pre)
                    p_pre.pop("gr_weighted", None)
                    slot.prefix_out = hp
                torch.cuda.current_stream(dev).wait_stream(self._stream)
                slot.prefix_graph = pg
                slot.prefix_graph.replay()
                h_pre = self.model.modules[self._ple_idx].forward(slot.prefix_out, params)
                hc_flush(params)
                params.pop("gr_weighted", None)
                slot.static_x = h_pre.detach().clone()

            self._stream.wait_stream(torch.cuda.current_stream(dev))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool = self._pool, stream = self._stream):
                p_run = dict(p_cap)
                p_run.pop("hc_pending", None)
                p_run.pop("gr_weighted", None)
                h = slot.static_x
                end_idx = (self.model.logit_layer_idx if exp_norm else self.model.last_kv_module_idx + 1) if prefill_only else len(self.model.modules)
                logit_idx = self.model.logit_layer_idx
                for idx in range(self._start_idx, end_idx):
                    if idx == logit_idx and lto and h.shape[1] > lto:
                        h = h[:, -lto:, :].contiguous()
                    h = self.model.modules[idx].forward(h, p_run)
                slot.graph_out = h
                slot.export_states = p_run.get("export_states")
            torch.cuda.current_stream(dev).wait_stream(self._stream)
            slot.graph = g
            self._slots[key] = slot
            self._stat_caps += 1
            slot.graph.replay()
            if slot.export_states:
                params["export_states"] = _clone_export_states(slot.export_states)
            return slot.graph_out if prefill_only else slot.graph_out.clone()
        except Exception as exc:
            self._failed_keys[key] = self._failed_keys.get(key, 0) + 1
            logger.debug("DecodeGraphRunner capture failed for %s: %s", key, exc)
            h = h_pre
            for m in self.model.modules[self._start_idx :]:
                h = m.forward(h, params)
            return h
