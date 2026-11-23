# Rain & Wet-Road Range Labeling Tool

Browser-based video-editor-style tool for labeling camera-days (`06:00–21:00`) as **Dry**, **Wet Road**, or **Active Rain**.

## Files
- `range_label_tool.html` — Standalone labeling UI (open directly in a browser).
- `build_range_label_tool.py` — Script that regenerates `range_label_tool.html` from the repo's metadata & Open-Meteo parquet files.
- `range_labels.json` — Exported ground-truth range labels (click **Load JSON** in the UI to resume from existing labels).

## Local Data Dependencies
`range_label_tool.html` loads images via relative paths from the repo root:
- `../../Dataset_Clean_V1/cctv_images/...` *(gitignored; must exist locally)*
- `../../data/median_backgrounds/<cam_id>_bg.jpg` and `_bg_night.jpg` *(tracked)*

To regenerate `range_label_tool.html`, run from the repo root:
```bash
python 04_ds_traffic_analytics/rain_label_tool/build_range_label_tool.py
```
