def initialized_state_hash(seed: int):
    # The original function constructs the same hard-coded CNN for any caller.
    pass

def run(seeds):
    records = []
    for seed in seeds:
        mnist_hash, count = initialized_state_hash(seed)
        fashion_hash, count2 = initialized_state_hash(seed)
        records.append((mnist_hash, fashion_hash, count, count2))
    return records
