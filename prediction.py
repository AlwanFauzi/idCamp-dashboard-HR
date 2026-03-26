import argparse
from pathlib import Path
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Prediksi risiko attrition karyawan dari file CSV.")
    parser.add_argument("--input", required=True, help="Path file CSV input")
    parser.add_argument(
        "--output",
        default=str(Path("data") / "processed" / "prediction_output.csv"),
        help="Path file CSV output"
    )
    parser.add_argument(
        "--model",
        default=str(Path("model") / "attrition_model.joblib"),
        help="Path file model joblib"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)

    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    df = pd.read_csv(input_path)

    drop_candidates = ["Attrition", "EmployeeId", "EmployeeCount", "Over18", "StandardHours"]
    X = df.drop(columns=[c for c in drop_candidates if c in df.columns], errors="ignore")

    risk_score = model.predict_proba(X)[:, 1]
    pred_label = (risk_score >= 0.5).astype(int)

    out = df.copy()
    out["attrition_risk_score"] = risk_score
    out["attrition_prediction"] = pred_label
    out["risk_band"] = pd.cut(
        out["attrition_risk_score"],
        bins=[-0.01, 0.25, 0.5, 0.75, 1.0],
        labels=["Low", "Medium", "High", "Very High"]
    )

    out.to_csv(output_path, index=False)
    print(f"Prediksi selesai. Hasil disimpan ke: {output_path}")


if __name__ == "__main__":
    main()
