"""Pack the fp32 tables that stay on the computer into tables.safetensors (the Hub file of that name)."""
import numpy as np
from safetensors.numpy import save_file

arrays = {k: np.load(f"tables/{k}.npy") for k in ("embed", "inv")}
for key in ("heads", "frame", "fovea"):
    with np.load(f"tables/{key}.npz") as data:
        arrays.update({f"{key}.{k}": v for k, v in data.items()})
save_file(arrays, "tables.safetensors")
print("tables.safetensors", len(arrays), "arrays")
