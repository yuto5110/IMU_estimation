import argparse
import csv
from pathlib import Path


def split_csv(input_path: Path, geo_path: Path, qags_path: Path, has_header: bool) -> None:
    with input_path.open("r", newline="", encoding="utf-8") as f_in:
        reader = csv.reader(f_in)
        header = None
        if has_header:
            header = next(reader, None)

        with geo_path.open("w", newline="", encoding="utf-8") as f_geo, qags_path.open(
            "w", newline="", encoding="utf-8"
        ) as f_qags:
            geo_writer = csv.writer(f_geo)
            qags_writer = csv.writer(f_qags)

            if header:
                geo_writer.writerow(header)
                qags_writer.writerow(header)

            for row in reader:
                if not row:
                    continue
                if row[0] == "geo":
                    geo_writer.writerow(row)
                elif row[0] == "qags":
                    qags_writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CSVの1列目がgeo/qagsで行を振り分けます。"
    )
    parser.add_argument("-input", type=Path, help="入力CSVパス")
    parser.add_argument(
        "--geo-out",
        type=Path,
        help="geo行の出力CSVパス (未指定なら入力名に_geoを付与)",
    )
    parser.add_argument(
        "--qags-out",
        type=Path,
        help="qags行の出力CSVパス (未指定なら入力名に_qagsを付与)",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="ヘッダー行が無い場合に指定",
    )
    args = parser.parse_args()

    input_path = args.input
    geo_out = args.geo_out or input_path.with_name(f"{input_path.stem}_geo{input_path.suffix}")
    qags_out = args.qags_out or input_path.with_name(f"{input_path.stem}_qags{input_path.suffix}")

    split_csv(input_path, geo_out, qags_out, has_header=not args.no_header)
    print(f"geo:  {geo_out}")
    print(f"qags: {qags_out}")


if __name__ == "__main__":
    main()
