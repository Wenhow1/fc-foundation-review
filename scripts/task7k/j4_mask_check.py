"""Check the scored edges and all inputs exactly; allow only calibrated GPU output roundoff."""
import torch

GPU_OUTPUT_ATOL = 2e-4


def mask_check(model, key):
    def evaluate(replacement):
        traces = []
        _, outputs = model(key, 0, replacement, audit=traces)
        assert len(traces) == len(outputs) == 2
        return traces, outputs

    ref_inputs, ref_outputs = evaluate(None)
    atol = GPU_OUTPUT_ATOL if ref_outputs[0].is_cuda else 0.0
    receipt = {"atol": atol, "rtol": 0.0, "max_abs_by_direction": {}}
    for label, replacement in (("repeat", None), ("minus_0.4", -0.4), ("plus_0.8", 0.8)):
        inputs, outputs = evaluate(replacement)
        for reference, current in zip(ref_inputs, inputs):
            if reference.keys() != current.keys() or reference["atlas"] != current["atlas"]:
                raise AssertionError("J4 audit: different views or fields")
            for field in reference.keys() - {"atlas"}:
                if not torch.equal(reference[field], current[field]):
                    raise AssertionError(f"J4 audit: changed {field} in {reference['atlas']}")
        differences = []
        for original, changed in zip(ref_outputs, outputs):
            if not torch.isfinite(original).all() or not torch.isfinite(changed).all():
                raise AssertionError("J4 audit: nonfinite prediction")
            torch.testing.assert_close(original, changed, atol=atol, rtol=0)
            differences.append(float((original-changed).abs().max()))
        receipt["max_abs_by_direction"][label] = differences
    return receipt
