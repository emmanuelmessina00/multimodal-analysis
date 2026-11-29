import csv
import os
import fitparse
import pytz

allowed_fields = [
    "timestamp", "hr", "hrv", "accx", "accy", "accz",
    "exception", "battery", "spo2", "enhanced_altitude", "training_load_peak"
]

required_fields = ["timestamp", "hr", "hrv"]

UTC = pytz.UTC
CST = pytz.timezone("Europe/Vienna")


def write_fitfile_to_csv(fitfile, output_file: str = "test_output.csv") -> str:
    rows = []
    for m in fitfile.messages:
        if not hasattr(m, "fields"):
            continue
        mdata = {}
        for field in m.fields:
            if field.name in allowed_fields and field.value is not None:
                if field.name == "timestamp":
                    ts = field.value
                    if getattr(ts, "tzinfo", None) is None:
                        ts = UTC.localize(ts)
                    mdata[field.name] = ts.astimezone(CST)
                else:
                    mdata[field.name] = field.value
        if all(rf in mdata for rf in required_fields):
            rows.append(mdata)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(allowed_fields)
        for entry in rows:
            writer.writerow(["" if entry.get(k) is None else str(entry.get(k)) for k in allowed_fields])
    return output_file


def convert_fit_file(fit_path: str, csv_path: str | None = None, overwrite: bool = False) -> str:
    if not os.path.exists(fit_path):
        raise FileNotFoundError(f"File FIT non trovato: {fit_path}")
    target_csv = csv_path or (os.path.splitext(fit_path)[0] + ".csv")
    if os.path.exists(target_csv) and not overwrite:
        return target_csv
    fitfile = fitparse.FitFile(fit_path, data_processor=fitparse.StandardUnitsDataProcessor())
    return write_fitfile_to_csv(fitfile, target_csv)


def main(folder: str = "data/cardiac"):
    for file in sorted(os.listdir(folder)):
        if not file.lower().endswith(".fit"):
            continue
        fit_path = os.path.join(folder, file)
        csv_path = os.path.splitext(fit_path)[0] + ".csv"
        if os.path.exists(csv_path):
            continue
        print(f"converting {fit_path}")
        convert_fit_file(fit_path, csv_path)
    print("finished conversions")


if __name__ == "__main__":
    main()