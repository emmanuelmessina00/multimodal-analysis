from pathlib import Path
import cv2
import pandas as pd

CSV_PATH = "data/processed/aligned_all.csv"
VIDEO_FILES = [
    "data/dropbox_cache/match_01/P1/video/camera_A000.mp4",
    "data/dropbox_cache/match_01/P1/video/camera_A001.mp4",
    "data/dropbox_cache/match_01/P1/video/camera_A002.mp4",
]
OUT_DIR = Path("debug_yolo_sad")
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)
sub = df[df["session_id"].astype(str).str.contains("partita1_p1", case=False)]

# Filtra i keyframe etichettati "sad"
sad_df = sub[sub["keyframe_label"].astype(str).str.lower() == "sad"]
print(f"Trovati {len(sad_df)} keyframe 'sad' su {len(sub)} finestre totali di partita1_p1.")

# Prende 20 campioni distribuiti
sample = sad_df.iloc[:: max(1, len(sad_df) // 20)].head(20)

caps = {i: cv2.VideoCapture(p) for i, p in enumerate(VIDEO_FILES)}

saved = 0
for i, (_, row) in enumerate(sample.iterrows()):
    v_idx = int(row["keyframe_video_idx"])
    f_idx = int(row["keyframe_local_idx"])
    cap = caps.get(v_idx)
    if cap is None:
        continue

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, frame = cap.read()
    if not ok:
        continue

    # Disegna bbox se presente
    if pd.notna(row["bbox_x1"]):
        x1, y1, x2, y2 = int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    label = (
        f"sad={row['p_sad']:.2f} | hap={row['p_happy']:.2f} | "
        f"neu={row['p_neutral']:.2f} | conf={row['keyframe_conf']:.2f}"
    )
    cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    out_file = OUT_DIR / f"{i:02d}_v{v_idx}_f{f_idx}.jpg"
    cv2.imwrite(str(out_file), frame)
    saved += 1

for cap in caps.values():
    cap.release()

print(f"Salvati {saved} frame in {OUT_DIR}/")