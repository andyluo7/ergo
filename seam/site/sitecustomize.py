"""Put `seam/site` and the ergo repo on PYTHONPATH with ERGO_SEAM_B=1: patches
vLLM's Ergo decoder layer with Seam-B (`seam.vllm_hook`) when it is imported."""
import os
import sys

if os.environ.get("ERGO_SEAM_B") == "1":
    import importlib.abc

    _TARGET = "vllm.models.ergo.amd.model"

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)
            import importlib.util

            spec = importlib.util.find_spec(name)
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                from seam.vllm_hook import install

                install()

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, _Finder())
