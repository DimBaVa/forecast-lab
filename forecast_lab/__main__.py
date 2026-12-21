import argparse
import json
from pathlib import Path

from .benchmark import Settings, compare
from .models import CHRONOS

parser = argparse.ArgumentParser(description="Сравнение прогнозов на скользящих окнах")
parser.add_argument(
    "--models",
    nargs="+",
    choices=["seasonal", "ridge", "last", "hf", "remote", *CHRONOS],
    default=["ridge"],
)
parser.add_argument("--csv", type=Path)
parser.add_argument("--cpi", action="store_true")
parser.add_argument("--features", nargs="+", default=[])
parser.add_argument("--output", type=Path)
parser.add_argument(
    "--download", action="store_true", help="Разрешить скачивание весов с Hugging Face"
)
parser.add_argument("--gate", choices=["ridge", "last", "hf", "remote", *CHRONOS])
for key, default in vars(Settings()).items():
    parser.add_argument("--" + key, type=int, default=default)
args = parser.parse_args()
cfg = Settings(args.context, args.horizon, args.windows, args.period)
if args.gate and (
    args.csv or args.cpi or cfg != Settings() or args.gate not in args.models
):
    parser.error("Для gate выберите кандидата в --models и стандартный eval v2.")
try:
    report = compare(
        args.models,
        cfg,
        args.csv.read_text() if args.csv else None,
        args.download,
        cpi=args.cpi,
        features=args.features,
    )
except (ValueError, OSError, ImportError) as exc:
    parser.error(str(exc))
for name, row in report["results"].items():
    status = {None: "-", True: "PASS", False: "BLOCK"}[row.get("passed")]
    print(
        f"{name:12} MAE {row['mae']:7.3f}  RMSE {row['rmse']:7.3f}  {row['mean_ms']:8.2f} ms  {status}"
    )
if args.output:
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
if args.gate and not report["results"][args.gate]["passed"]:
    raise SystemExit(1)
