# codeGen.py
import argparse
from pathlib import Path
from typing import Any
import pandas as pd

# Modules
import codeBase.genMakefile
import codeBase.genTopmodule
import codeBase.genConv
import codeBase.genFullyConnected

MODEL_CONFIGS = {
    "imgc": {
        "csv_path": Path("models/IMGC_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_IMGC",
        "out_dir": Path("out/gen_imgc"),
        "kernel_type": "conv2d",
    },
    "kws": {
        "csv_path": Path("models/KWS_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_KWS",
        "out_dir": Path("out/gen_kws"),
        "kernel_type": "conv2d",
    },
    "pdt": {
        "csv_path": Path("models/PDT_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_PDTI8",
        "out_dir": Path("out/gen_pdt"),
        "kernel_type": "conv2d",
    },
    "vww": {
        "csv_path": Path("models/VWW_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_VWW",
        "out_dir": Path("out/gen_vww"),
        "kernel_type": "conv2d",
    },
    "adt": {
        "csv_path": Path("models/ADT_FC_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_ANOMD",
        "out_dir": Path("out/gen_adt"),
        "kernel_type": "fully_connected",
    },
}
CONV2D_EXCLUDED_COLUMNS = {
    "padding_type", # not used in Conv2D
    "padding_width_offset", # not used in Conv2D
    "padding_height_offset", # not used in Conv2D
    "weights_offset", # not used in Conv2D
    "output_multiplier", # wrong datarepresentation in CSV (Array)
    "output_shift", # wrong datarepresentation in CSV (Array)
}

FULLY_CONNECTED_EXCLUDED_COLUMNS = set()

OPTIMIZATION_LEVELS = {
    "vanilla": "No constant hardcoding; always use runtime expressions.",
    "const": "Hardcode parameters that are constant across all rows.",
}

KERNEL_GENERATORS = {
    "conv2d": {
        "relative_path": Path("src/tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"),
        "excluded_columns": CONV2D_EXCLUDED_COLUMNS,
        "generator": codeBase.genConv.genConv,
    },
    "fully_connected": {
        "relative_path": Path("src/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"),
        "excluded_columns": FULLY_CONNECTED_EXCLUDED_COLUMNS,
        "generator": codeBase.genFullyConnected.genFullyConnected,
    },
}

def load_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip().strip('"') for c in df.columns]
    if "padding_type" in df.columns:
        df["padding_type"] = df["padding_type"].astype(str)
    for c in df.columns:
        if c != "padding_type":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def column_constant_value(df: pd.DataFrame, col: str):
    vals = df[col].dropna().unique()
    if len(vals) == 0:
        return True, None
    if len(vals) == 1:
        return True, vals[0]
    return False, None

def analyze_columns(df: pd.DataFrame, report_columns: list[str]) -> dict[str, tuple[bool, Any]]:
    analysis: dict[str, tuple[bool, Any]] = {}

    print("Check columns (without excluded columns):")
    for col in report_columns:
        is_constant, constant_value = column_constant_value(df, col)
        analysis[col] = (is_constant, constant_value)

        if is_constant:
            if constant_value is None:
                print(f" {col}: constant (only NaN)")
            else:
                print(f" {col}: constant ({constant_value})")
        else:
            print(f" {col}: not constant")

    return analysis

def build_kernel_args(
    column_analysis: dict[str, tuple[bool, Any]], optimization_level: str
) -> dict[str, object]:
    if optimization_level == "vanilla":
        return {}

    if optimization_level == "const":
        kernel_args: dict[str, object] = {}
        for column_name, (is_constant, constant_value) in column_analysis.items():
            if is_constant and constant_value is not None:
                kernel_args[column_name] = int(constant_value)
        return kernel_args

    raise ValueError(f"Unknown optimization level '{optimization_level}'")

def generate_for_model(
    model_name: str,
    csv_path: Path,
    include_model: str,
    out_dir: Path,
    kernel_type: str,
    optimization_level: str,
):
    print(f"\n=== Generate model: {model_name} ===")
    if kernel_type not in KERNEL_GENERATORS:
        raise ValueError(f"Unknown kernel_type '{kernel_type}' for model '{model_name}'")

    kernel_config = KERNEL_GENERATORS[kernel_type]
    df = load_df(csv_path)

    report_columns = [
        c
        for c in df.columns
        if c not in kernel_config["excluded_columns"] and not c.startswith("Unnamed:")
    ]

    column_analysis = analyze_columns(df, report_columns)

    tflite_ops_path = out_dir / kernel_config["relative_path"]

    conv_args = build_kernel_args(column_analysis, optimization_level)

    hardcoded_params = sorted(conv_args.keys())
    fallback_params = sorted(c for c in report_columns if c not in conv_args)
    print(
        "Hardcoded params:",
        ", ".join(hardcoded_params) if hardcoded_params else "none",
    )
    print(
        "Runtime fallback params:",
        ", ".join(fallback_params) if fallback_params else "none",
    )

    tflite_ops_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_ops_path.write_text(
        kernel_config["generator"](**conv_args),
        encoding="utf-8",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "Makefile").write_text(
        codeBase.genMakefile.genMakefile(include_model),
        encoding="utf-8",
    )
    (out_dir / "cfu.v").write_text(
        codeBase.genTopmodule.genTopmodule(str(0)), # TODO Hardcode Input Offset in Hardware if constant
        encoding="utf-8",
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CFU Playground variants from model parameter CSVs."
    )
    parser.add_argument(
        "--optimization",
        choices=sorted(OPTIMIZATION_LEVELS.keys()),
        default="const",
        help=(
            "Optimization level for generated kernels. "
            "vanilla: runtime only, const: hardcode constants."
        ),
    )
    return parser.parse_args()

def main():
    args = parse_args()
    print(
        f"Optimization level: {args.optimization} "
        f"({OPTIMIZATION_LEVELS[args.optimization]})"
    )

    for model_name, config in MODEL_CONFIGS.items():
        if not config["csv_path"].exists():
            print(
                f"Skip model '{model_name}': CSV not found at {config['csv_path']}"
            )
            continue

        generate_for_model(
            model_name=model_name,
            csv_path=config["csv_path"],
            include_model=config["include_model"],
            out_dir=config["out_dir"],
            kernel_type=config["kernel_type"],
            optimization_level=args.optimization,
        )

if __name__ == "__main__":
    main()
