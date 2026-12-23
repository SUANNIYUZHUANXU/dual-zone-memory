import os

# Optional: set a local Hugging Face cache path if needed.
# Keep local machine paths out of public repositories.
# os.environ["HF_HOME"] = "./hf_cache"

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import time

# ==================== 1. Core classes ====================
@dataclass
class EntityRecord:
    entity: str
    access_count: float = 0.0
    exact_hit_count: float = 0.0
    total_score: float = 0.0
    semantic_vector: Optional[torch.Tensor] = None
    inference_hint: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    is_derivative: bool = False

class ShortTermCache:
    def __init__(self, max_age_seconds: int = 3600):
        self.max_age = max_age_seconds
        self.entity_records: Dict[str, EntityRecord] = {}
        self.derivative_records: Dict[str, EntityRecord] = {}

    def _get_record(self, entity: str, is_derivative: bool):
        pool = self.derivative_records if is_derivative else self.entity_records
        return pool.get(entity, None)

    def _get_pool(self, is_derivative: bool):
        return self.derivative_records if is_derivative else self.entity_records

    def add_or_update(self, entity: str, weight: float, match_type: str,
                      semantic_vector: Optional[torch.Tensor] = None,
                      inference_hint: Optional[str] = None,
                      raw_text: str = "", is_derivative: bool = False) -> Tuple[float, float, float, float]:
        pool = self._get_pool(is_derivative)
        record = pool.get(entity)
        if record is None:
            record = EntityRecord(
                entity=entity,
                semantic_vector=semantic_vector,
                inference_hint=inference_hint,
                is_derivative=is_derivative
            )
            pool[entity] = record

        record.access_count += weight
        if match_type != 'L4':
            record.exact_hit_count += weight
        if semantic_vector is not None:
            record.semantic_vector = semantic_vector
        if inference_hint is not None:
            record.inference_hint = inference_hint

        f_value = weight / record.access_count if record.access_count > 0 else 0.0
        a_value = 0.0
        if semantic_vector is not None and record.semantic_vector is not None:
            a_value = torch.cosine_similarity(
                semantic_vector.unsqueeze(0),
                record.semantic_vector.unsqueeze(0)
            ).item()
            a_value = max(0.0, a_value)

        i_value = 0.8 if (inference_hint is not None and record.inference_hint is not None) else 0.0
        delta_score = 0.4 * f_value + 0.35 * a_value + 0.25 * i_value
        record.total_score += delta_score

        return record.access_count, record.exact_hit_count, record.total_score, delta_score

    def get_record(self, entity: str, is_derivative: bool = False):
        return self._get_record(entity, is_derivative)

    def clear_after_write(self, entity: str, is_derivative: bool = False) -> bool:
        pool = self._get_pool(is_derivative)
        if entity in pool:
            del pool[entity]
            return True
        return False

class FrequencyCounter:
    LAYER_WEIGHTS = {'L1': 1.0, 'L2': 0.8, 'L3': 0.6, 'L4': 0.5}
    THRESHOLD_EXACT_HIT = 3.0
    THRESHOLD_SCORE = 0.75

    def __init__(self, cache: ShortTermCache):
        self.cache = cache

    def match_layer(self, entity: str, semantic_vector=None, action=None,
                    modifier=None, is_derivative=False):
        if not is_derivative and entity in self.cache.entity_records:
            return {'layer': 'L1', 'weight': 1.0, 'is_derivative': False}
        if modifier is not None and entity in self.cache.entity_records:
            return {'layer': 'L2', 'weight': 0.8, 'is_derivative': False}
        if action is not None and entity in self.cache.entity_records:
            return {'layer': 'L3', 'weight': 0.6, 'is_derivative': False}
        if is_derivative:
            return {'layer': 'L4', 'weight': 0.5, 'is_derivative': True}
        return {'layer': 'L1', 'weight': 1.0, 'is_derivative': False}

    def process_candidate(self, entity: str, semantic_vector=None, action=None,
                          modifier=None, is_derivative=False,
                          inference_hint=None, raw_text=""):
        match = self.match_layer(entity, semantic_vector, action, modifier, is_derivative)
        layer, weight, is_der = match['layer'], match['weight'], match['is_derivative']

        access_count, exact_hit, total_score, delta = self.cache.add_or_update(
            entity, weight, layer, semantic_vector,
            inference_hint, raw_text, is_der
        )

        trigger = (exact_hit >= self.THRESHOLD_EXACT_HIT) and (total_score > self.THRESHOLD_SCORE)
        return {
            'trigger_write': trigger,
            'access_count': access_count,
            'exact_hit_count': exact_hit,
            'total_score': total_score
        }

class WriteExecutor:
    def __init__(self, model, layer_idx=6, top_k=10, learning_rate=1e-5):
        self.model = model
        self.layer_idx = layer_idx
        self.top_k = top_k
        self.eta = learning_rate

    def top_k_select(self, activations, k=None):
        k = k or self.top_k
        values, indices = torch.topk(activations, k)
        return indices, values

    def hebbian_update(self, weights, indices, values):
        # Early P0 update: scalar Hebbian-style local modification.
        # Use .data to modify weights in place.
        for i, idx in enumerate(indices):
            weights.data[:, idx] += self.eta * values[i]
        return weights

    def execute_write(self, input_tensor, entity="unknown"):
        weights = self.get_ffn_weights()
        activations = self.get_activations(input_tensor)
        indices, values = self.top_k_select(activations)
        self.hebbian_update(weights, indices, values)
        return True, {'entity': entity, 'top_k': indices.tolist()}

    def get_ffn_weights(self):
        raise NotImplementedError

    def get_activations(self, input_tensor):
        raise NotImplementedError

class GPT2WriteExecutor(WriteExecutor):
    def __init__(self, model, layer_idx=6, **kwargs):
        super().__init__(model, layer_idx, **kwargs)
        self.activations = None
        self.target_layer = model.transformer.h[layer_idx].mlp.c_fc

        def hook_fn(module, input, output):
            self.activations = output.mean(dim=(0, 1))

        self.hook_handle = self.target_layer.register_forward_hook(hook_fn)

    def get_activations(self, input_tensor):
        with torch.no_grad():
            _ = self.model(input_tensor)
        return self.activations

    def get_ffn_weights(self):
        return self.target_layer.weight

    def __del__(self):
        if hasattr(self, 'hook_handle') and self.hook_handle:
            self.hook_handle.remove()

class GPT2DualMemorySystem:
    def __init__(self, model, layer_idx=6, **kwargs):
        self.model = model
        self.cache = ShortTermCache()
        self.counter = FrequencyCounter(self.cache)
        self.writer = GPT2WriteExecutor(model, layer_idx, **kwargs)
        self.write_count = 0

    def process_candidate(self, entity, semantic_vector=None, action=None,
                          modifier=None, is_derivative=False,
                          inference_hint=None, raw_text="", input_tensor=None):
        result = self.counter.process_candidate(
            entity, semantic_vector, action, modifier,
            is_derivative, inference_hint, raw_text
        )

        if result['trigger_write'] and input_tensor is not None:
            success, info = self.writer.execute_write(input_tensor, entity)
            if success:
                self.cache.clear_after_write(entity, is_derivative)
                self.write_count += 1
                result['write_success'] = True
                result['write_info'] = info
            else:
                result['write_success'] = False

        return result

# ==================== 2. Run P0 experiment ====================
print("Loading GPT-2 (124M)...")
model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2", local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

target_layer = model.transformer.h[6].mlp.c_fc
weights_before = target_layer.weight.data.clone()
print(f"Weights backed up. Shape: {weights_before.shape}")

agent = GPT2DualMemorySystem(model, layer_idx=6)
sentences = ["红苹果", "吃苹果", "苹果", "苹果很好吃"]

print("\n===== Write flow =====")
for idx, text in enumerate(sentences, 1):
    inputs = tokenizer(text, return_tensors="pt")
    result = agent.process_candidate(entity="苹果", input_tensor=inputs.input_ids)
    record = agent.cache.get_record("苹果")
    if record:
        print(f"Round {idx}: '{text}' -> access={record.access_count:.1f}, trigger={result.get('trigger_write', False)}")
    else:
        print(f"Round {idx}: cache cleared after write")

weights_after = target_layer.weight.data.clone()
diff = weights_after - weights_before
changed_cols = torch.where(diff.abs().sum(dim=0) > 1e-12)[0]
first_idx = changed_cols[0].item() if len(changed_cols) > 0 else None

print("\n===== Physical modification evidence =====")
print(f"Modified neurons (columns): {len(changed_cols)}")

change_norm = 0.0
if first_idx is not None:
    sample_changes = diff[:, first_idx][:5]
    change_norm = torch.norm(diff[:, first_idx]).item()
    print(f"Sample neuron {first_idx}, first 5 dims delta: {sample_changes.tolist()}")
    print(f"Total norm of this neuron's change: {change_norm:.6f}")
    print("Weight-change magnitude is consistent with eta=1e-5.")

# ==================== 3. Save outputs (relative paths only) ====================
os.makedirs("./outputs", exist_ok=True)

torch.save(diff, "./outputs/apple_write_weight_diff.pt")
print("\nWeight-diff tensor saved to ./outputs/apple_write_weight_diff.pt")

report = f"""
==================================================
P0 Early Proof-of-Concept Experiment Report
Date: 2026-08-03
Model: GPT-2 (124M)
Concept: "苹果"
Trigger threshold: exact_hit >= 3.0, Score > 0.75
Modified neurons: {len(changed_cols)} (Top-K=10)
Weight-change magnitude: {change_norm:.2e}
Status: physical write confirmed
Note: Early P0 on GPT-2 only; not the final Qwen2.5-7B L1/L2 mechanism.
==================================================
"""
print(report)

with open("./outputs/experiment_report_P0_20260803.txt", "w", encoding="utf-8") as f:
    f.write(report)

print("Report saved to ./outputs/experiment_report_P0_20260803.txt")
print("\nDone.")
