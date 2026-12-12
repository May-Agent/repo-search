"""Trace the encoder at each bucket length, convert to fp16 ML programs, merge into
one multifunction package (weights stored once), and compile to .mlmodelc.
"""

import gc
import shutil
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coremltools.proto import Model_pb2

from .encoder import Encoder
from .spec import (
    BATCH_BUCKETS,
    BATCH_FUNCTION_PREFIX,
    BATCH_SIZE,
    BUCKETS,
    DEFAULT_FUNCTION,
    FUNCTION_PREFIX,
)


def _rewrite_spec_deterministic(mlpackage: Path, default_function: str | None = None) -> None:
    """Re-serialise the package spec with deterministic map ordering.

    protobuf randomises map order per process, and the compiled model embeds
    base64(sha256(model.mlmodel)), so a non-deterministic spec makes the packaged
    archive differ between runs. ``default_function`` also sets the default function.
    """
    spec_path = mlpackage / "Data/com.apple.CoreML/model.mlmodel"
    spec = Model_pb2.Model()
    spec.ParseFromString(spec_path.read_bytes())
    if default_function is not None:
        spec.description.defaultFunctionName = default_function
    spec_path.write_bytes(spec.SerializeToString(deterministic=True))


def _convert_one(
    lm,
    length: int,
    batch_size: int,
    ids: torch.Tensor,
    mask: torch.Tensor,
    compute_units: ct.ComputeUnit,
    out_pkg: Path,
) -> float:
    t0 = time.time()
    model = Encoder(lm, length, batch_size=batch_size).eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, (ids.int(), mask.float()))
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name="input_ids", shape=(batch_size, length), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(batch_size, length), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="embedding", dtype=np.float16)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=compute_units,
    )
    mlmodel.save(str(out_pkg))
    elapsed = time.time() - t0
    del model, traced, mlmodel
    gc.collect()
    return elapsed


def convert_all(lm, samples, build_dir: Path) -> tuple[Path, Path, dict]:
    """Convert every single-item and batched bucket, merge into one multifunction
    package with deduplicated weights, and compile it.

    Returns (mlpackage path, mlmodelc path, per-function conversion timings). One
    function at a time: each traced graph and converted model is freed before the next.
    """
    pkg_paths: dict[str, Path] = {}
    timings: dict[str, float] = {}

    for b in BUCKETS:
        fn = f"{FUNCTION_PREFIX}{b}"
        s0 = samples[b][0]
        pkg = build_dir / f"eg2_{fn}.mlpackage"
        timings[fn] = _convert_one(
            lm,
            b,
            1,
            s0["input_ids"],
            s0["attention_mask"],
            ct.ComputeUnit.CPU_AND_NE,
            pkg,
        )
        pkg_paths[fn] = pkg
        print(f"converted {fn} in {timings[fn]:.1f}s", flush=True)

    for b in BATCH_BUCKETS:
        fn = f"{BATCH_FUNCTION_PREFIX}{b}"
        items = (samples[b] * ((BATCH_SIZE + len(samples[b]) - 1) // len(samples[b])))[:BATCH_SIZE]
        ids = torch.cat([s["input_ids"] for s in items], dim=0)
        mask = torch.cat([s["attention_mask"] for s in items], dim=0)
        pkg = build_dir / f"eg2_{fn}.mlpackage"
        timings[fn] = _convert_one(
            lm,
            b,
            BATCH_SIZE,
            ids,
            mask,
            ct.ComputeUnit.CPU_AND_GPU,
            pkg,
        )
        pkg_paths[fn] = pkg
        print(f"converted {fn} in {timings[fn]:.1f}s", flush=True)

    desc = ct.utils.MultiFunctionDescriptor()
    for fn, pkg in pkg_paths.items():
        desc.add_function(str(pkg), "main", fn)
    desc.default_function_name = DEFAULT_FUNCTION
    mlpackage = build_dir / "eg2-coreml.mlpackage"
    if mlpackage.exists():
        shutil.rmtree(mlpackage)
    ct.utils.save_multifunction(desc, str(mlpackage))
    _rewrite_spec_deterministic(mlpackage)

    mlmodelc = build_dir / "eg2-coreml.mlmodelc"
    if mlmodelc.exists():
        shutil.rmtree(mlmodelc)
    ct.utils.compile_model(str(mlpackage), str(mlmodelc))
    print(f"compiled {mlmodelc}", flush=True)
    return mlpackage, mlmodelc, timings


def compile_plan_variants(mlpackage: Path, build_dir: Path) -> dict[int, Path]:
    """One compiled copy per function with that function as the default.

    MLComputePlan reports device usage only for the compiled model's default
    function, so verifying per-function op placement on the multifunction model
    needs one variant per function that differs solely in
    ``description.defaultFunctionName``. The function programs and the shared
    weight blob are identical across variants.
    """
    paths = {}
    for b in BUCKETS:
        fn = f"{FUNCTION_PREFIX}{b}"
        if fn == DEFAULT_FUNCTION:
            paths[b] = build_dir / "eg2-coreml.mlmodelc"
            continue
        variant = build_dir / f"plan_{fn}.mlpackage"
        shutil.copytree(mlpackage, variant)
        _rewrite_spec_deterministic(variant, fn)
        compiled = build_dir / f"plan_{fn}.mlmodelc"
        ct.utils.compile_model(str(variant), str(compiled))
        paths[b] = compiled
        print(f"compiled plan variant {fn}", flush=True)
    return paths