from __future__ import annotations

import torch

from arch_ultime.model import ARCHModel
from arch_ultime.cache import ARCHKVCache
from arch_ultime.hme import HMEComposer
from arch_ultime.pq import HNSWAuxiliaryIndex
from arch_ultime.vpu import VirtualProcessingUnit


def test_full_forward_equals_incremental_cached_generation():
    torch.manual_seed(71)
    model = ARCHModel(d_model=48, n_layers=2, max_seq_len=32, window=8, top_k=6, lora_rank=2).eval()
    ids = torch.randint(0, 256, (1, 13))
    with torch.no_grad():
        full = model(ids)
        cache = ARCHKVCache.create(2)
        step_logits = []
        for i in range(ids.size(1)):
            step_logits.append(model.core.forward_step(ids[:, :i + 1], cache))
        incremental = torch.stack(step_logits, dim=1)
    assert torch.allclose(full, incremental, atol=2e-5, rtol=2e-5)
    assert cache.shared.length == ids.size(1)
    assert all(layer.length == ids.size(1) for layer in cache.layers)
    assert all(layer.subspace_gates.shape[1] == ids.size(1) for layer in cache.layers)


def test_dynamic_key_gate_is_applied_before_kv_projection():
    torch.manual_seed(2)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    attention = model.core.blocks[0].attn
    ids = torch.randint(0, 256, (1, 7))
    with torch.no_grad():
        _ = model(ids)
        kept = attention.last_metrics["mean_gate_keep_fraction"]
        attention.key_gate.proj.bias.fill_(-12.0)
        _ = model(ids)
        dropped = attention.last_metrics["mean_gate_keep_fraction"]
    assert kept > 0.9
    # One causal anchor remains; the six non-anchor keys are dropped.
    assert abs(dropped - (1.0 / ids.size(1))) < 1e-6
    assert attention.last_metrics["kv_key_projection_tokens"] == 1.0
    assert attention.last_metrics["kv_value_projection_tokens"] == 1.0
    assert attention.last_metrics["subspace_compute_fraction"] == 0.5
    assert attention.last_metrics["nucleus_adn_emb_com_auditor_invoked"] == 1.0


def test_hltc_subspace_pruning_changes_active_features_and_output():
    torch.manual_seed(3)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    ids = torch.randint(0, 256, (1, 7))
    attn = model.core.blocks[0].attn
    with torch.no_grad():
        attn.subspace.controller.bias.copy_(torch.tensor([4., 4., 4., 4., -4., -4., -4., -4.]))
        a = model(ids)
        active_a = attn.last_metrics["active_subspace_fraction"]
        attn.subspace.controller.bias.copy_(torch.tensor([-4., -4., -4., -4., 4., 4., 4., 4.]))
        b = model(ids)
        active_b = attn.last_metrics["active_subspace_fraction"]
    assert active_a == 0.5 and active_b == 0.5
    assert not torch.allclose(a, b, atol=1e-7, rtol=1e-7)


def test_tsn_criticality_expands_beam_and_escalates_fallback():
    torch.manual_seed(4)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=6).eval()
    ids = torch.randint(0, 256, (1, 7))
    attn = model.core.blocks[0].attn
    with torch.no_grad():
        attn.nucleus.tsn_core.net[-1].bias.fill_(-5.0)
        _ = model(ids)
        low = attn.last_metrics["mean_dynamic_beam"]
        attn.nucleus.tsn_core.net[-1].bias.fill_(5.0)
        _ = model(ids)
        high = attn.last_metrics["mean_dynamic_beam"]
        fallback = attn.last_metrics["fallback_queries"]
    assert high > low
    assert fallback > 0


def test_all_six_nucleus_modules_are_on_the_forward_path():
    torch.manual_seed(5)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    with torch.no_grad():
        _ = model(torch.randint(0, 256, (1, 6)))
    metrics = model.core.blocks[0].attn.last_metrics
    for name in ("tsn_core", "mobile_sandbox", "phase0", "cof",
                 "adn_emb_com_auditor", "immunity_policy"):
        assert metrics[f"nucleus_{name}_invoked"] == 1.0


def test_hme_shmef_pq_and_hnsw_are_causal_and_trainable():
    torch.manual_seed(6)
    module = HMEComposer(d_model=16, blocks=32, groups=4, pq_subspaces=4, pq_centroids=8)
    x = torch.randn(2, 5, 16, requires_grad=True)
    y = module(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.square().mean().backward()
    assert module.block_vectors.grad is not None
    assert torch.isfinite(module.block_vectors.grad).all()
    assert module.pq.codebooks.grad is not None
    assert module.index.neighbors is not None
    assert module.last_metrics["shmef_active_groups"] == 2.0


def test_vpu_chooses_resource_schedule_by_architecture():
    vpu = VirtualProcessingUnit()
    linear = vpu.plan(1, 20, 16, 1, "cpu")
    parallel = vpu.plan(1, 20, 48, 2, "cpu")
    assert linear.mode == "linear" and not linear.parallel_paths
    assert parallel.mode == "parallel" and parallel.parallel_paths

def test_sliding_window_cache_rebases_absolute_positions_after_context_limit():
    torch.manual_seed(73)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4, lora_rank=1).eval()
    ids = torch.randint(0, 256, (1, 23))
    cache = ARCHKVCache.create(1)
    with torch.no_grad():
        for end in range(1, ids.size(1) + 1):
            context = ids[:, max(0, end - 16):end]
            incremental = model.core.forward_step(context, cache)
            if end >= 16:
                reference = model(context)[:, -1, :]
                assert torch.allclose(reference, incremental, atol=3e-5, rtol=3e-5), end
            assert cache.length == min(end, 16)

def test_hme_hnsw_miss_keeps_shmef_group_restriction():
    torch.manual_seed(89)
    hme = HMEComposer(d_model=16, blocks=32, groups=4, pq_subspaces=4,
                      pq_centroids=8, candidates=8, selected_groups=2)
    # Force the approximate graph to return candidates exclusively from group 0.
    hme.index.search_batch = lambda q, vectors, k: torch.zeros(
        (*q.shape[:-1], k), dtype=torch.long, device=q.device)
    with torch.no_grad():
        hme.shmef.bias.copy_(torch.tensor([-8., -8., 8., 8.]))
        x = torch.randn(2, 5, 16)
        y = hme(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert hme.last_metrics["hme_exact_group_fallback_tokens"] == 10.0
    assert hme.last_metrics["hme_active_blocks_per_token"] == 16.0


def test_hnsw_rebuilds_when_trainable_hme_vectors_change():
    torch.manual_seed(97)
    index = HNSWAuxiliaryIndex(degree=4, search_width=12)
    vectors = torch.randn(32, 16)
    query = torch.randn(2, 3, 16)
    first = index.search_batch(query, vectors, top_k=6)
    first_version = index.vector_version
    with torch.no_grad():
        vectors[0].add_(0.5)
    second = index.search_batch(query, vectors, top_k=6)
    assert first.shape == second.shape == (2, 3, 6)
    assert index.vector_version == vectors._version
    assert index.vector_version != first_version
    assert index.max_level >= 1



def test_dynamic_key_gate_reduces_actual_kv_projection_work():
    torch.manual_seed(102)
    model = ARCHModel(d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    attn = model.core.blocks[0].attn
    attn.key_gate.proj.bias.data.fill_(-12.0)
    seen = {"k": [], "v": []}
    hooks = [
        attn.k.register_forward_pre_hook(lambda _m, inp: seen["k"].append(inp[0].shape[0])),
        attn.v.register_forward_pre_hook(lambda _m, inp: seen["v"].append(inp[0].shape[0])),
    ]
    with torch.no_grad():
        _ = model(torch.randint(0, 256, (1, 11)))
    for hook in hooks:
        hook.remove()
    assert seen["k"] == [1]
    assert seen["v"] == [1]
    assert attn.last_metrics["kv_key_projection_tokens"] == 1.0
    assert attn.last_metrics["kv_value_projection_tokens"] == 1.0


def test_hltc_subspace_contracts_attention_tensors_to_active_width():
    torch.manual_seed(103)
    model = ARCHModel(d_model=48, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    attn = model.core.blocks[0].attn
    with torch.no_grad():
        _ = model(torch.randint(0, 256, (1, 9)))
    assert attn.last_metrics["subspace_compute_fraction"] == 0.5
    # Score/value contractions use active_groups (4) x group_size (6) = 24 features.
    assert attn.last_metrics["subspace_active_feature_count"] == 24.0


def test_nucleus_adn_auditor_detects_kv_drift_and_subspace_incoherence():
    from arch_ultime.adaptive import ADNEmbComAuditor
    auditor = ADNEmbComAuditor(max_rms=100.0, max_relative_drift=2.0)
    k = torch.zeros(1, 4, 16)
    v = torch.zeros(1, 4, 16)
    k[:, 3, :] = 10.0
    gates = torch.tensor([[[1., 1.], [1., 1.], [1., 1.], [float("nan"), 0.]]])
    alarm = auditor(k, v, torch.ones(1, 4, 1), gates)
    assert alarm.shape == (1, 4)
    assert alarm[0, 3]
    assert not alarm[0, 0]


def test_nucleus_immunity_policy_audits_beam_and_memory_budget():
    from arch_ultime.adaptive import ImmunityPolicy
    from arch_ultime.vpu import VPUPlan
    policy = ImmunityPolicy(min_beam=2, max_beam=8)
    alarms = policy.audit_beam(torch.tensor([[0, 2, 9]]), available=6)
    assert alarms.tolist() == [[True, False, True]]
    plan = VPUPlan("memory_bounded", 4, False, 1, 300 * 1024 * 1024)
    assert policy.memory_budget_alarm(plan)


def test_adn_auditor_ignores_gated_out_padding_rows_for_drift():
    from arch_ultime.adaptive import ADNEmbComAuditor
    auditor = ADNEmbComAuditor(max_rms=100.0, max_relative_drift=2.0)
    k = torch.zeros(1, 3, 8)
    v = torch.zeros(1, 3, 8)
    # A large inactive row must not cause a false drift alarm on the next active key.
    k[:, 1, :] = 50.0
    v[:, 1, :] = -50.0
    gate = torch.tensor([[[1.0], [0.0], [1.0]]])
    subspace = torch.ones(1, 3, 2)
    alarms = auditor(k, v, gate, subspace)
    assert not alarms[0, 1]
    assert not alarms[0, 2]
    assert not auditor.last_diagnostics["drift_alarm"][0, 2]


def test_per_layer_tsn_thresholds_are_applied_to_attention_blocks():
    model = ARCHModel(d_model=16, n_layers=2, max_seq_len=16, window=8, top_k=4,
                      confidence_thresholds=[0.80, 0.95]).eval()
    assert model.core.blocks[0].attn.confidence_threshold == 0.80
    assert model.core.blocks[1].attn.confidence_threshold == 0.95



def test_hnsw_fast_path_reranks_only_discovered_candidates():
    torch.manual_seed(111)
    index = HNSWAuxiliaryIndex(degree=4, search_width=12)
    vectors = torch.randn(32, 16)
    queries = torch.randn(1, 7, 16)
    result = index.search_batch(queries, vectors, top_k=6)
    metrics = index.last_search_metrics
    assert result.shape == (1, 7, 6)
    assert metrics["fast_graph_rows"] == 7.0
    assert metrics["candidate_comparisons"] < metrics["possible_dense_comparisons"]
    assert metrics["exact_fallback_rows"] == 0.0



def test_dperd_rotation_is_lossless_and_dimension_selective():
    from arch_ultime.hme import DperDCodec
    torch.manual_seed(221)
    codec = DperDCodec(17)
    x = torch.randn(2, 5, 17)
    first_rotation = codec.next_rotation()
    blocks, order = codec.decompose(x, first_rotation)
    restored = codec.reconstruct(blocks, order)
    assert torch.equal(restored, x)
    ids = torch.tensor([[[0, 3, 16]] * 5] * 2)
    selected = codec.select(x, ids, first_rotation)
    assert torch.equal(selected, x.gather(-1, ids))
    second_rotation = codec.next_rotation()
    assert second_rotation != first_rotation
    assert torch.equal(codec.reconstruct(*codec.decompose(x, second_rotation)), x)


def test_hme_executes_full_theory_operator_set_on_active_dimensions():
    torch.manual_seed(337)
    module = HMEComposer(d_model=16, blocks=32, groups=4,
                         pq_subspaces=4, pq_centroids=8, candidates=8)
    x = torch.randn(1, 5, 16)
    with torch.no_grad():
        y = module(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    for metric in (
        "hme_operator_dot_product",
        "hme_operator_correlation",
        "hme_operator_semantic_and",
        "hme_operator_semantic_or",
        "hme_operator_dimension_projection",
        "hme_operator_contextual_update",
    ):
        assert module.last_metrics[metric] == 1.0
    assert torch.isfinite(torch.tensor(module.last_metrics["hme_auxiliary_operator_norm"]))


def test_adn_emb_com_projection_manifest_detects_weight_tampering():
    from arch_ultime.adaptive import ADNEmbComAuditor
    auditor = ADNEmbComAuditor(max_rms=100.0).eval()
    k_projection = torch.nn.Linear(8, 8)
    v_projection = torch.nn.Linear(8, 8)
    manifest = auditor.bind_projection_modules(k_projection, v_projection)
    k = torch.randn(1, 4, 8)
    v = torch.randn(1, 4, 8)
    gate = torch.ones(1, 4, 1)
    assert auditor(k, v, gate).sum() == 0
    assert auditor.last_diagnostics["projection_manifest_valid"]
    with torch.no_grad():
        k_projection.weight[0, 0].add_(0.25)
    alarms = auditor(k, v, gate)
    assert alarms.all()
    assert auditor.last_diagnostics["projection_manifest_alarm"].all()
    assert not auditor.last_diagnostics["projection_manifest_valid"]
    assert manifest["manifest_sha256"]


def test_vpu_schedule_reduces_computed_attention_paths_and_reports_kv_reuse():
    torch.manual_seed(401)
    linear_model = ARCHModel(
        d_model=16, n_layers=1, max_seq_len=16, window=8, top_k=4).eval()
    parallel_model = ARCHModel(
        d_model=48, n_layers=2, max_seq_len=16, window=8, top_k=4).eval()
    ids = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        linear_model(ids)
        parallel_model(ids)
    linear_metrics = linear_model.core.blocks[0].attn.last_metrics
    parallel_metrics = parallel_model.core.blocks[0].attn.last_metrics
    assert linear_metrics["vpu_path_compute_count"] == 2.0
    assert parallel_metrics["vpu_path_compute_count"] == 4.0
    assert linear_metrics["shared_kv_reused"] == 1.0
    assert parallel_metrics["shared_kv_reused"] == 1.0
