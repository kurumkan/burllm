import torch
from pathlib import Path
import time
import math
import json
from statistics import median

device = torch.device("cuda")
# device = torch.device("cpu")
weights_path = Path(__file__).resolve().parent.parent.parent / "mlp_weights.pt"
checkpoint = torch.load(weights_path, weights_only=True, map_location=device)

c = checkpoint['c']
w1 = checkpoint['w1']
b1 = checkpoint['b1']
w2 = checkpoint['w2']
b2 = checkpoint['b2']
parameters = [c, w1, w2, b1, b2]

block_size = 3
embedding_dim = 32
g_batches = torch.Generator().manual_seed(42)

for name, p in checkpoint.items():
    if isinstance(p, torch.Tensor):
        print(f"{name}: shape={tuple(p.shape)}, dtype={p.dtype}, device={p.device}")
    else:
        print(f"{name}: {p}")

# no grad
@torch.inference_mode()
# regular forward
def forward_original(x):
    emb = c[x]
    h = torch.tanh(emb.view(-1, block_size * embedding_dim) @ w1 + b1) 
    logits = h @ w2 + b2 
    return logits

# no grad
@torch.inference_mode()
# optimization table
def build_projection_tables():
    w_pos1, w_pos2, w_pos3 = w1.split(embedding_dim, dim=0)
    table_pos1 = c @ w_pos1 + b1
    table_pos2 = c @ w_pos2
    table_pos3 = c @ w_pos3
    return table_pos1, table_pos2, table_pos3


table_pos1, table_pos2, table_pos3 = build_projection_tables()

# no grad
@torch.inference_mode()
# get first layer with table
def forward_with_precomputed_projections(x):
    h = torch.tanh(
        table_pos1[x[:, 0]] +
        table_pos2[x[:, 1]] +
        table_pos3[x[:, 2]]
    ) 
    logits = h @ w2 + b2
    return logits

# no grad
@torch.inference_mode()
# get full precompute table
def build_full_table():
    tokens_set = torch.arange(27, device=device)
    all_possible_contexts = torch.cartesian_prod(tokens_set, tokens_set, tokens_set)
    all_possible_logits = forward_original(all_possible_contexts).view(27, 27, 27, 27)
    return all_possible_logits, all_possible_contexts

all_possible_logits, all_possible_contexts = build_full_table()

@torch.inference_mode()
# full logits with table
# get map of all context variations with respective logits
def forward_with_precomputed_full_table(x):
    return all_possible_logits[x[:, 0], x[:, 1], x[:, 2]]    

original_logits = forward_original(all_possible_contexts)
optimised_logits = forward_with_precomputed_projections(all_possible_contexts)
full_logits = forward_with_precomputed_full_table(all_possible_contexts)

assert torch.allclose(original_logits, optimised_logits, atol=1e-4), "optimised_logits mismatch"
assert torch.allclose(original_logits, full_logits, atol=1e-4), "full_logits mismatch"


def benchmark(fn, x, iterations=1000, warmup=100, repeats=15):
    for _ in range(warmup):
        fn(x)

    results = []
    for _ in range(repeats):
        if x.is_cuda:
            torch.cuda.synchronize() # block further execution until gpu operations complete
        start = time.perf_counter()

        for _ in range(iterations):
            fn(x)

        if x.is_cuda:
            torch.cuda.synchronize()    
        end = time.perf_counter()

        elapsed = end - start
        avg_time = float(elapsed) * 1_000_000.0 / float(iterations)

        results.append(avg_time)

    return median(results)

def benchmark_precompute(fn, warmup=5, repeats=15):
    for _ in range(warmup):
        fn()

    results = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize() # block further execution until gpu operations complete
        start = time.perf_counter()

        fn()            

        if device.type == "cuda":
            torch.cuda.synchronize()    
        end = time.perf_counter()

        elapsed = float(end - start) * 1_000_000.0 
        results.append(elapsed)

    return median(results)

# benchmark precompute
projection_build_time = benchmark_precompute(
    build_projection_tables, warmup=5
)
full_build_time = benchmark_precompute(
    build_full_table, warmup=5
)
print("-------")
print("Projection tables build time (µs):", projection_build_time)
print("Full table build time (µs):", full_build_time)

# when precompute starts to pay off?
def break_even(build_time, original_time, optimized_time):
    saved_time = original_time - optimized_time
    if saved_time <= 0:
        return float('inf')
    return math.floor(build_time / saved_time) + 1

# benchmark inference
batch_sizes = [1, 8, 32, 128, 512, 2048]
results = []
print("-------")
print("Comparing batch performance with different batch sizes:")
for batch_size in batch_sizes:
    x = torch.randint(0, 27, (batch_size, 3), generator=g_batches).to(device)

    original_time = benchmark(forward_original, x, 1000)
    optimized_time = benchmark(forward_with_precomputed_projections, x, 1000)
    full_table_time = benchmark(forward_with_precomputed_full_table, x, 1000)
    
    print("Batch size:", batch_size, original_time, optimized_time, full_table_time)

    projection_break_even = break_even(projection_build_time, original_time, optimized_time)
    full_break_even = break_even(full_build_time, original_time, full_table_time)
    print("Break even point[first layer optimized]:", projection_break_even)
    print("Break even point[full table]:", full_break_even)

    results.append({
        "batch_size": batch_size,
        "original_us": original_time,
        "precomputed_projections_us": optimized_time,
        "full_table_us": full_table_time,
        "estimated_first_faster_call_projections": None if math.isinf(projection_break_even) else projection_break_even,
        "estimated_first_faster_call_full_table": None if math.isinf(full_break_even) else full_break_even,
    })

def memory_usage_kib(tensors):
    total_count = 0
    memory_usage = 0
    for p in tensors:
        total_count += p.numel()
        memory_usage +=  p.element_size() * p.numel() / 1024.0

    print("Total count:", total_count)
    print("Memory used, kib:", memory_usage)
    return memory_usage

print("-------")
print("Parameters:")
memory = {}
memory["original"] = memory_usage_kib(parameters)

print("-------")
print("Precompute table:")
memory["projections_and_output_layer"] = memory_usage_kib([table_pos1, table_pos2, table_pos3, w2, b2])

print("-------")
print("Full logits:")
memory["full_table"] = memory_usage_kib([all_possible_logits])

output_path = Path(__file__).with_name(f"results_{device.type}.json")
with output_path.open("w", encoding="utf-8") as f:
    json.dump({
        "device": device.type,
        "build": {"projections_us": projection_build_time, "full_table_us": full_build_time},
        "results": results,
        "inference_tensor_kib": memory,
    }, f, indent=2, allow_nan=False)
