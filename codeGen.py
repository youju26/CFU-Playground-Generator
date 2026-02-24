# codeGen.py
from pathlib import Path
from typing import Any
import pandas as pd

# Modules
import codeBase.genMakefile
import codeBase.genTopmodule
import codeBase.genConv

MODEL_CONFIGS = {
    "imgc": {
        "csv_path": Path("models/IMGC_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_IMGC",
        "out_dir": Path("out/gen_imgc"),
    },
    "kws": {
        "csv_path": Path("models/KWS_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_KWS",
        "out_dir": Path("out/gen_kws"),
    },
    "pdt": {
        "csv_path": Path("models/PDT_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_PDTI8",
        "out_dir": Path("out/gen_pdt"),
    },
    "vww": {
        "csv_path": Path("models/VWW_Conv2D_Params.csv"),
        "include_model": "INCLUDE_MODEL_MLCOMMONS_TINY_V01_VWW",
        "out_dir": Path("out/gen_vww"),
    },
}
EXCLUDED_COLUMNS = {
    "padding_type", # not used in Conv2D
    "padding_width_offset", # not used in Conv2D
    "padding_height_offset", # not used in Conv2D
    "weights_offset", # not used in Conv2D
    "output_multiplier", # wrong datarepresentation in CSV (Array)
    "output_shift", # wrong datarepresentation in CSV (Array)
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

def generate_for_model(model_name: str, csv_path: Path, include_model: str, out_dir: Path):
    print(f"\n=== Generate model: {model_name} ===")
    df = load_df(csv_path)

    report_columns = [
        c for c in df.columns if c not in EXCLUDED_COLUMNS and not c.startswith("Unnamed:")
    ]

    column_analysis = analyze_columns(df, report_columns)

    tflite_ops_path = out_dir / "src/tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"

    conv_args: dict[str, object] = {}
    for column_name, column_info in column_analysis.items():
        is_constant, constant_value = column_info
        if is_constant and constant_value is not None:
            conv_args[column_name] = int(constant_value)

    tflite_ops_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_ops_path.write_text(
        codeBase.genConv.genConv(**conv_args),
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


def main():
    for model_name, config in MODEL_CONFIGS.items():
        generate_for_model(
            model_name=model_name,
            csv_path=config["csv_path"],
            include_model=config["include_model"],
            out_dir=config["out_dir"],
        )

if __name__ == "__main__":
    main()
