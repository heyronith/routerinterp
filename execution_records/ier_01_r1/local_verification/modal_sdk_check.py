"""IER-01-R1: does the pinned Modal SDK (1.7.0) accept the production single-use kwargs? Local only; no Modal contact."""
import inspect, json, re, warnings
import modal

out = {"modal_version": modal.__version__}
sig = inspect.signature(modal.App.function)
out["params"] = {p: (p in sig.parameters) for p in ("single_use_containers", "max_inputs", "max_containers", "scaledown_window", "timeout", "startup_timeout", "retries")}
src = inspect.getsource(modal.App.function)
out["max_inputs_mapping_line"] = [m.group(0).strip() for m in re.finditer(r".*single_use_containers = max_inputs == 1.*", src)]
out["single_use_doc"] = [m.group(0).strip() for m in re.finditer(r".*single_use_containers: When True.*", src)]
app = modal.App("ier01-r1-local-check")
def f(x):
    return x
for i, kwargs in enumerate(({"single_use_containers": True, "max_inputs": 1, "max_containers": 1, "retries": 0, "timeout": 1800, "startup_timeout": 300, "scaledown_window": 10},
                            {"single_use_containers": True, "max_containers": 1})):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            app.function(serialized=True, name=f"f{i}", **kwargs)(f)
            res = "accepted"
        except Exception as exc:  # noqa: BLE001
            res = f"{type(exc).__name__}: {exc}"
    out[f"case_{i}"] = {"kwargs": kwargs, "result": res, "warnings": [str(x.message) for x in w if "max_inputs" in str(x.message)]}
print(json.dumps(out, indent=1))
