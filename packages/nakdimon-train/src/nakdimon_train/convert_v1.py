"""Research-only conversion of the released v1 weights to standard ONNX LSTMs.

Run from the repository root using .venv/Scripts/python.exe. No retraining,
benchmark scoring, package changes or default-model replacement occurs.
The converted graph requires right-padded inputs, as produced by the runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from nakdimon.runtime import Diacritizer, ModelCard


SOURCE_SHA256 = "ab08a8c47daf33886c224859347fa5420c2bfe7ecf4afd2d3387f32b0af12c67"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(source: Path, destination: Path) -> tuple[onnx.ModelProto, onnx.ModelProto]:
    if digest(source) != SOURCE_SHA256:
        raise ValueError("This converter is pinned to the audited released v1 model hash")
    original = onnx.load(source)
    arrays = {item.name: numpy_helper.to_array(item) for item in original.graph.initializer}
    initializers, nodes = [], []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(op, inputs, output, **attributes):
        nodes.append(helper.make_node(op, inputs, [output], **attributes))

    zero = constant("zero", np.array(0, np.int32))
    axis = constant("axis_one", np.array([1], np.int64))
    node("Equal", ["input", zero], "padding")
    node("Not", ["padding"], "valid")
    node("Cast", ["valid"], "valid_i32", to=TensorProto.INT32)
    node("ReduceSum", ["valid_i32", axis], "lengths", keepdims=0)
    embedding = constant("embedding", arrays["model/embedding/embedding_lookup/7339:0"])
    node("Gather", [embedding, "input"], "embedded", axis=0)
    node("Transpose", ["embedded"], "x0", perm=[1, 0, 2])
    # Keras i,f,c,o -> ONNX i,o,f,c. Input/recurrent kernels are also transposed.
    permutation = np.concatenate([np.arange(g * 400, (g + 1) * 400) for g in (0, 3, 1, 2)])
    for layer, directions in enumerate(
        [
            [("bidirectional/forward_lstm", 3), ("bidirectional/backward_lstm", 15)],
            [("bidirectional_1/forward_lstm_1", 27), ("bidirectional_1/backward_lstm_1", 39)],
        ]
    ):
        weights, recurrent, biases = [], [], []
        for name, offset in directions:
            prefix = f"Func/model/{name}/PartitionedCall/input/_"
            weights.append(arrays[f"{prefix}{offset}:0"][:, permutation].T)
            recurrent.append(arrays[f"{prefix}{offset + 1}:0"][:, permutation].T)
            biases.append(np.concatenate([arrays[f"{prefix}{offset + 2}:0"][permutation], np.zeros(1600, np.float32)]))
        parameter_names = [
            constant(f"{name}{layer}", np.stack(values))
            for name, values in [("W", weights), ("R", recurrent), ("B", biases)]
        ]
        node(
            "LSTM",
            [f"x{layer}", *parameter_names, "lengths"],
            f"both{layer}",
            direction="bidirectional",
            hidden_size=400,
        )
        node("ReduceSum", [f"both{layer}", axis], f"x{layer + 1}", keepdims=0)
    node("Transpose", ["x2"], "hidden", perm=[1, 0, 2])
    for name, preceding in [("dense", "hidden"), ("N", "dense"), ("D", "dense"), ("S", "dense")]:
        weight = constant(f"{name}_weight", arrays[f"model/{name}/Tensordot/ReadVariableOp:0"])
        bias = constant(f"{name}_bias", arrays[f"model/{name}/BiasAdd/ReadVariableOp:0"])
        node("MatMul", [preceding, weight], f"{name}_matmul")
        node("Add", [f"{name}_matmul", bias], name)
    graph = helper.make_graph(
        nodes,
        "NakdimonV1FusedResearch",
        [helper.make_tensor_value_info("input", TensorProto.INT32, ["batch", "time"])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", "time", count])
            for name, count in [("N", 16), ("D", 3), ("S", 4)]
        ],
        initializers,
    )
    converted = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=original.ir_version)
    onnx.checker.check_model(converted)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, destination)
    card = {
        "inventory": "v1",
        "window": 10000,
        "overlap": 0,
        "pad_to_window": True,
        "sha256": digest(destination),
        "source_sha256": SOURCE_SHA256,
        "architecture": "two bidirectional ONNX LSTM operators; original v1 weights",
        "research_only": True,
        "input_constraint": "nonzero token IDs followed only by zero padding; internal zero IDs are unsupported",
    }
    destination.with_suffix(destination.suffix + ".json").write_text(json.dumps(card, indent=2) + "\n")
    return original, converted


def session(model: onnx.ModelProto) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])


def synthetic_probe(original, converted) -> list[dict]:
    rng = np.random.default_rng(2)
    records = []
    for batch, width, lengths in [(1, 5, [5]), (2, 17, [3, 17]), (2, 17, [0, 12]), (1, 80, [40]), (1, 256, [120])]:
        ids = rng.integers(1, 43, (batch, width), dtype=np.int32)
        for row, length in enumerate(lengths):
            ids[row, length:] = 0
        outputs, elapsed = [], []
        for model in (original, converted):
            started = time.perf_counter()
            outputs.append(model.run(None, {"input": ids}))
            elapsed.append(time.perf_counter() - started)
        records.append(
            {
                "shape": [batch, width],
                "lengths": lengths,
                "max_abs_logit_error_N_D_S": [float(abs(a - b).max()) for a, b in zip(*outputs, strict=True)],
                "argmax_differences_N_D_S": [
                    int((a.argmax(-1) != b.argmax(-1)).sum()) for a, b in zip(*outputs, strict=True)
                ],
                "seconds_original_converted": elapsed,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx"))
    parser.add_argument("--out", type=Path, default=Path("models/research/v1-fused/NakdimonV1Fused.onnx"))
    parser.add_argument("--golden", type=Path, default=Path("spec/golden/predict_v1.json"))
    args = parser.parse_args()
    old, fused = convert(args.source, args.out)
    old_session, fused_session = session(old), session(fused)
    synthetic = synthetic_probe(old_session, fused_session)
    runtime = Diacritizer.from_session(fused_session, ModelCard.load(args.out))
    golden = []
    for index, case in enumerate(json.loads(args.golden.read_text(encoding="utf-8"))["cases"]):
        actual = runtime.diacritize(case["input"])
        golden.append(
            {
                "case": index,
                "input": case["input"],
                "expected": case["output"],
                "actual": actual,
                "utf8_byte_exact": actual.encode("utf-8") == case["output"].encode("utf-8"),
            }
        )
    result = {
        "source": str(args.source),
        "source_sha256": SOURCE_SHA256,
        "converted": str(args.out),
        "converted_sha256": digest(args.out),
        "converter_sha256": digest(Path(__file__)),
        "golden_sha256": digest(args.golden),
        "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
        "CPU_intra_op_threads": 1,
        "CPU_inter_op_threads": 1,
        "top_level_nodes_original_converted": [len(old.graph.node), len(fused.graph.node)],
        "bytes_original_converted": [args.source.stat().st_size, args.out.stat().st_size],
        "synthetic_cases": synthetic,
        "golden_cases": golden,
        "all_synthetic_argmax_identical": all(not any(c["argmax_differences_N_D_S"]) for c in synthetic),
        "all_golden_utf8_byte_exact": all(c["utf8_byte_exact"] for c in golden),
        "limitations": [
            "Synthetic timings are one-shot CPU probes, not a controlled latency benchmark.",
            "Logits are numerically close, not bitwise identical; near-tied predictions can differ on other inputs.",
            "The original graph permits internal zero IDs; this graph requires right padding as supplied by the runtime.",
            "No full benchmark was run and no trained-model selection or frozen comparison was changed.",
        ],
    }
    report = args.out.parent / "probe.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: result[key] for key in ["converted", "all_synthetic_argmax_identical", "all_golden_utf8_byte_exact"]}
        )
    )
    if not result["all_synthetic_argmax_identical"] or not result["all_golden_utf8_byte_exact"]:
        raise SystemExit("Parity differences recorded in probe.json")


if __name__ == "__main__":
    main()
