"""
Modular exporter for trained difflogic models in eval mode.

Extracts discrete gate configurations (indices + selected operations) from
trained LogicLayer networks and exports them in portable formats.
"""

import json
import os
from typing import List, Dict, Any, Optional
import torch
import math
import numpy as np

# 16 binary operations indexed 0-15 (same order as difflogic/functional.py)
ALL_OPERATIONS: List[str] = [
    "zero",
    "and",
    "not_implies",
    "a",
    "not_implied_by",
    "b",
    "xor",
    "or",
    "not_or",
    "not_xor",
    "not_b",
    "implied_by",
    "not_a",
    "implies",
    "not_and",
    "one",
]


class LogicNetExporter:
    """
    Extract and export a trained difflogic model's eval-mode configuration.

    Usage::

        model.eval()
        exporter = LogicNetExporter(model)

        # Inspect
        exporter.print_summary()

        # Export to JSON
        exporter.to_json("model_config.json")

    """

    def __init__(self, model: torch.nn.Module):
        """
        :param model: A trained torch.nn.Module containing LogicLayer and
                      GroupSum layers (e.g. nn.Sequential with LogicLayers
                      ending in GroupSum). The model should ideally be in
                      eval mode when inspecting/exporting.
        """
        self.model = model
        self.layers: List[Dict[str, Any]] = []
        self.meta: Dict[str, Any] = {}
        print("Parsing model")
        self._parse_model()

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    def _parse_model(self):
        """Walk the model and collect per-layer configs."""
        from difflogic.difflogic import LogicLayer, GroupSum

        num_inputs: Optional[int] = None
        num_classes: Optional[int] = None

        for module in self.model.modules():
            if isinstance(module, LogicLayer):
                cfg = self._extract_logic_layer(module)
                if num_inputs is None:
                    num_inputs = cfg["in_dim"]
                self.layers.append({"type": "LogicLayer", "config": cfg})

            elif isinstance(module, GroupSum):
                cfg = self._extract_groupsum(module)
                num_classes = cfg["k"]
                self.layers.append({"type": "GroupSum", "config": cfg})
            # Flatten and other passthrough modules are silently skipped

        self.meta = {
            "num_inputs": num_inputs,
            "num_classes": num_classes,
            "num_logic_layers": len([l for l in self.layers if l["type"] == "LogicLayer"]),
            "framework": "difflogic",
            "mode": "eval",
        }

    @staticmethod
    def _extract_logic_layer(layer) -> Dict[str, Any]:
        """Extract the eval-mode configuration from a single LogicLayer."""
        gate_ops = layer.weights.argmax(dim=-1).cpu().numpy().astype(np.int32).tolist()
        indices_a = layer.indices[0].cpu().numpy().astype(np.int32).tolist()
        indices_b = layer.indices[1].cpu().numpy().astype(np.int32).tolist()

        return {
            "in_dim": int(layer.in_dim),
            "out_dim": int(layer.out_dim),
            "indices_a": indices_a,
            "indices_b": indices_b,
            "gate_ops": gate_ops,
            "gate_ops_named": [ALL_OPERATIONS[g] for g in gate_ops],
        }

    @staticmethod
    def _extract_groupsum(layer) -> Dict[str, Any]:
        """Extract config from a GroupSum layer."""
        return {
            "k": int(layer.k),
            "tau": float(layer.tau),
        }

    # ------------------------------------------------------------------
    # Public API -- dicts
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return the full model configuration as a nested dict."""
        return {
            "meta": self.meta,
            "layers": self.layers,
        }

    def to_flat_arrays(self) -> Dict[str, Any]:
        """
        Flatten all layer data into single contiguous numpy arrays.

        Useful for firmware embedding where you want one big array per
        field rather than per-layer dicts.

        Returns:
            {
                "meta": ...,
                "all_indices_a": np.array,
                "all_indices_b": np.array,
                "all_gate_ops": np.array,
                "layer_boundaries": np.array  (cumulative out_dim),
                "in_dims": np.array,
                "out_dims": np.array,
                "groupsum": {"k": ..., "tau": ...},
            }
        """
        logic_layers = [l for l in self.layers if l["type"] == "LogicLayer"]
        gs_layers = [l for l in self.layers if l["type"] == "GroupSum"]

        all_a: List[int] = []
        all_b: List[int] = []
        all_ops: List[int] = []
        in_dims: List[int] = []
        out_dims: List[int] = []
        layer_boundaries: List[int] = []
        running = 0

        for layer in logic_layers:
            cfg = layer["config"]
            in_dims.append(cfg["in_dim"])
            out_dims.append(cfg["out_dim"])
            all_a.extend(cfg["indices_a"])
            all_b.extend(cfg["indices_b"])
            all_ops.extend(cfg["gate_ops"])
            running += cfg["out_dim"]
            layer_boundaries.append(running)

        groupsum_cfg = gs_layers[-1]["config"] if gs_layers else {"k": None, "tau": None}

        return {
            "meta": self.meta,
            "all_indices_a": np.array(all_a, dtype=np.int32),
            "all_indices_b": np.array(all_b, dtype=np.int32),
            "all_gate_ops": np.array(all_ops, dtype=np.int32),
            "layer_boundaries": np.array(layer_boundaries, dtype=np.int32),
            "in_dims": np.array(in_dims, dtype=np.int32),
            "out_dims": np.array(out_dims, dtype=np.int32),
            "groupsum": groupsum_cfg,
        }

    # ------------------------------------------------------------------
    # File exports
    # ------------------------------------------------------------------

    def to_json(self, path: str, indent: int = 2) -> str:
        """
        Write full per-layer configuration to a JSON file.

        :return: The JSON string that was written.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        json_str = json.dumps(self.to_dict(), indent=indent)
        with open(path, "w") as f:
            f.write(json_str)
        return json_str

    def to_flat_json(self, path: str, indent: int = 2) -> str:
        """
        Write flat arrays (integer lists) to a JSON file.

        :return: The JSON string that was written.
        """
        flat = self.to_flat_arrays()
        serializable = {
            "meta": flat["meta"],
            "all_indices_a": flat["all_indices_a"].tolist(),
            "all_indices_b": flat["all_indices_b"].tolist(),
            "all_gate_ops": flat["all_gate_ops"].tolist(),
            "layer_boundaries": flat["layer_boundaries"].tolist(),
            "in_dims": flat["in_dims"].tolist(),
            "out_dims": flat["out_dims"].tolist(),
            "groupsum": flat["groupsum"],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        json_str = json.dumps(serializable, indent=indent)
        with open(path, "w") as f:
            f.write(json_str)
        return json_str

    def _sort_by_indices(self, a, b, gates) -> [np.array, np.array, np.array]:
        """
        Sort gate configurations lexicographically by input indices (a, b).

        Combines indices into a single integer (a * multfactor + b) for efficient
        numerical sorting, ensuring deterministic and ordered output across exports.
        The multfactor is chosen as the smallest power of 2 greater than max(b),
        guaranteeing that 'a' acts as the primary sort key and 'b' as the secondary.

        :param a:       Array of first input indices
        :param b:       Array of second input indices
        :param gates:   Array of gate operations corresponding to each (a, b) pair
        :returns:       Tuple of (a_sorted, b_sorted, gates_sorted) as numpy arrays
        """
        max_a = max(a)
        max_b = max(b)
        idxmax = max_a if max_a > max_b else max_b
        multfactor = 2 ** math.ceil(math.log2(idxmax))
        indices_product = [ae*multfactor+be for ae, be in zip(a, b)]

        sorted_idx = np.argsort(np.array(indices_product))
        a_sorted = np.array(a)[sorted_idx]
        b_sorted = np.array(b)[sorted_idx]
        gateops_sorted = np.array(gates)[sorted_idx]

        return a_sorted, b_sorted, gateops_sorted

    def to_node_text(self) -> str:
        """
        Return a simple line-oriented text representation of the network.

        Format:
            Each line represents one logic gate: `in_a<TAB>in_b<TAB>gate_op`
            Layers are separated by a line containing `--------`

        Ideal for quick inspection, diffing, or piping into firmware code generators.
        """
        lines: List[str] = []
        logic_layers = [l for l in self.layers if l["type"] == "LogicLayer"]

        for layer_idx, layer in enumerate(logic_layers):
            if layer_idx > 0:
                lines.append("--------")

            cfg = layer["config"]
            indices_a = cfg["indices_a"]
            indices_b = cfg["indices_b"]
            gate_ops = cfg["gate_ops"]

            for a, b, op in zip(indices_a, indices_b, gate_ops):
                lines.append(f"{a}\t{b}\t{op}")

        return "\n".join(lines)

    def to_node_text_file(self, path: str) -> str:
        """
        Write the simple node text representation to a file.

        :return: The text string that was written.
        """
        text = self.to_node_text()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return text

    def to_binary32_text(self) -> List[str]:
        """
        Return a list of strings, one per LogicLayer.

        Each string contains the binary representation of the gates in that layer.
        
        The number of bits for the two address fields (indices_a and indices_b)
        is determined by log2 of the maximum number of nodes in any layer.
        The gate operation uses 4 bits.
        """
        layers_text: List[str] = []
        logic_layers = [l for l in self.layers if l["type"] == "LogicLayer"]
        
        # Calculate the maximum number of nodes in any layer
        max_nodes = 0
        for layer in logic_layers:
            cfg = layer["config"]
            max_nodes = max(max_nodes, cfg["out_dim"])
        
        # Calculate number of bits needed for addresses (log2 of max_nodes, rounded up)
        addr_bits = math.ceil(math.log2(max_nodes)) if max_nodes > 1 else 1

        for layer in logic_layers:
            cfg = layer["config"]

            layer_lines = [
                f"{a:{addr_bits}b}{b:{addr_bits}b}{op:04b}"
                for a, b, op in zip(cfg["indices_a"], cfg["indices_b"], cfg["gate_ops"])
            ]
            layers_text.append("\n".join(layer_lines))

        return layers_text

    def to_binary32_text_file(self, directory: str) -> List[str]:
        """
        Write one file per LogicLayer to the specified directory.

        :param directory: Path to the directory where layer files will be saved.
        :return: List of paths to the created files.
        """
        os.makedirs(directory, exist_ok=True)
        texts = self.to_binary32_text()

        created_paths = []
        for i, text in enumerate(texts):
            file_path = os.path.join(directory, f"layer_{i}.txt")
            with open(file_path, "w") as f:
                f.write(text)
            created_paths.append(file_path)

        return created_paths

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @staticmethod
    def from_json(path: str) -> "LogicNetExporter":
        """
        Load a previously exported model configuration from JSON.

        Returns a LogicNetExporter with the loaded meta and layers
        (not a live PyTorch model).
        """
        with open(path, "r") as f:
            data = json.load(f)

        exporter = LogicNetExporter.__new__(LogicNetExporter)
        exporter.model = None
        exporter.meta = data["meta"]
        exporter.layers = data["layers"]
        return exporter

    # ------------------------------------------------------------------
    # Pretty-print helpers
    # ------------------------------------------------------------------

    def print_summary(self):
        """Print a human-readable summary of the model architecture."""
        print("=" * 60)
        print("  DiffLogic Model Configuration (eval mode)")
        print("=" * 60)
        print(f"  Inputs   : {self.meta['num_inputs']}")
        print(f"  Classes  : {self.meta['num_classes']}")
        print(f"  Layers   : {self.meta['num_logic_layers']}x LogicLayer + 1x GroupSum")
        print("-" * 60)

        logic_layers = [l for l in self.layers if l["type"] == "LogicLayer"]
        for i, layer in enumerate(logic_layers):
            cfg = layer["config"]
            gate_counts: Dict[int, int] = {}
            for g in cfg["gate_ops"]:
                gate_counts[g] = gate_counts.get(g, 0) + 1

            print(f"  LogicLayer {i}: {cfg['in_dim']} -> {cfg['out_dim']}")
            parts = []
            for gid in sorted(gate_counts):
                parts.append(f"{ALL_OPERATIONS[gid]}({gate_counts[gid]})")
            print(f"    ops: {', '.join(parts)}")

        gs_layers = [l for l in self.layers if l["type"] == "GroupSum"]
        if gs_layers:
            gs_cfg = gs_layers[-1]["config"]
            print(f"  GroupSum    : k={gs_cfg['k']}, tau={gs_cfg['tau']}")
        print("=" * 60)
