"""Trace and compile Ergo layer launches without a GPU (COMPILE_ONLY)."""
import os
import sys
import time

os.environ["COMPILE_ONLY"] = "1"
from vllm.models.ergo.amd.mono import layer as K  # noqa: E402

for spec in sys.argv[1:]:
    s, upto = spec.split(":") if ":" in spec else (spec, "all")
    t0 = time.time()
    launch = K.build_layer(K.LayerBuild(tokens=int(s), upto=upto))
    launch(*([0] * len(K.ABI)), stream=None)
    print(f"compiled s={s} upto={upto} in {time.time() - t0:.1f}s", flush=True)
