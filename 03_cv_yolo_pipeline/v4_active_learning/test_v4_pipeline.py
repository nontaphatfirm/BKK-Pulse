"""Automated verification suite for BKK-Pulse V4 active learning & Step 1 geometry."""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

V4_DIR = Path(__file__).resolve().parent
V34_DIR = V4_DIR.parent / "v34_suite"
REPO_ROOT = V4_DIR.parents[1]

sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V34_DIR))

import filter_v4_proposals as f4  # noqa: E402
import postprocess_v3_proben_sahi as pp  # noqa: E402
import triage_app  # noqa: E402
from physics_night_light_and_morphology import fit_camera_perspective_law  # noqa: E402
from postprocess_v3_contract import build_roi_mask  # noqa: E402


class TestV4Pipeline(unittest.TestCase):
    def test_step1_footpoint_nms_and_geometry(self) -> None:
        # 1. Nested vertical motorcycle duplicate removed
        dup_moto = [(1, (20.0, 10.0, 50.0, 60.0), 0.90), (1, (23.0, 30.0, 48.0, 60.0), 0.70)]
        kept, rem = pp.prune_v4_footpoint_nms(dup_moto)
        self.assertEqual((len(kept), rem), (1, 1))

        # 2. Adjacent side-by-side scooters preserved
        adj_moto = [(1, (20.0, 10.0, 40.0, 60.0), 0.90), (1, (40.0, 10.0, 60.0, 60.0), 0.80)]
        kept, rem = pp.prune_v4_footpoint_nms(adj_moto)
        self.assertEqual((len(kept), rem), (2, 0))

        # 3. 4W nested sub-box removed, cross-class preserved
        nested_4w = [(0, (10.0, 10.0, 90.0, 80.0), 0.90), (0, (15.0, 15.0, 60.0, 55.0), 0.70)]
        kept, rem = pp.prune_v4_footpoint_nms(nested_4w)
        self.assertEqual((len(kept), rem), (1, 1))

        cross_cls = [(3, (10.0, 10.0, 90.0, 80.0), 0.90), (0, (15.0, 15.0, 60.0, 55.0), 0.70)]
        kept, rem = pp.prune_v4_footpoint_nms(cross_cls)
        self.assertEqual((len(kept), rem), (2, 0))

        # 4. Empty frame handling
        kept, rem = pp.prune_v4_footpoint_nms([])
        self.assertEqual((kept, rem), ([], 0))

    def test_step1_rider_bike_alignment_and_border_roi(self) -> None:
        motos = [{"xyxy": (100.0, 120.0, 122.0, 160.0), "conf": 0.8, "model": "yolo26x"}]
        riders = [
            {"xyxy": (102.0, 96.0, 120.0, 124.0), "conf": 0.85, "model": "yolo26x"},
            {"xyxy": (200.0, 100.0, 225.0, 140.0), "conf": 0.90, "model": "yolo26x"},  # inside 4W -> ignored
        ]
        four_w = [{"xyxy": (195.0, 95.0, 240.0, 160.0), "conf": 0.9, "model": "yolo26x"}]
        aligned = pp.align_rider_bike_boxes(motos, riders, four_w)
        self.assertEqual(len(aligned), 1)
        self.assertTrue(aligned[0]["aligned_rider"])
        self.assertEqual(aligned[0]["xyxy"], (100.0, 96.0, 122.0, 160.0))

        # Border-truncation aware ROI relaxation (roi_frac = 12/50 = 0.24 in [0.18, 0.35), footpoint cx=25 outside ROI)
        mask = np.zeros((288, 352), dtype=bool)
        mask[:, 38:] = True  # x < 38 is outside ROI
        # Box touches left edge (x1=0 <= 0.01*352) and has roi_frac=0.24 >= 0.18 with n_m=2, p=0.60
        self.assertTrue(pp.box_in_roi_v4(0.0, 120.0, 50.0, 170.0, mask, e_area=2500.0, n_m=2, p_fused=0.60))
        self.assertFalse(pp.box_in_roi_v4(0.0, 120.0, 50.0, 170.0, mask, e_area=2500.0, n_m=1, p_fused=0.60))

    def test_v4_adapted_proben_keeps_solo_rfdetr_and_heavy_anchor(self) -> None:
        raw_df = pd.DataFrame(
            [
                {"model": "bkk_rfdetr_l", "canon_cls": "truck", "conf": 0.62, "tile": "full", "raw_cls": "truck"},
                {"model": "bkk_rfdetr_l", "canon_cls": "car", "conf": 0.58, "tile": "full", "raw_cls": "car"},
                {"model": "bkk_uvh26_yolo11x", "canon_cls": "car", "conf": 0.60, "tile": "full", "raw_cls": "car"},
            ]
        )
        cal, _, fam_map = pp.calibrate_boxes_vectorized(raw_df, profile="v4_adapted")
        self.assertAlmostEqual(float(cal.iloc[0]["cal_p"]), 0.62, places=4)
        self.assertIn(pp.FAM_V4_RFDETR, fam_map.values())
        self.assertIn(pp.FAM_V4_YOLO, fam_map.values())

        roi_info = {"polygons_norm": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], "img_size": [352, 288]}
        law_df = pd.DataFrame([{"conf": 0.8, "x1": 100.0, "y1": 150.0, "x2": 140.0, "y2": 180.0}])
        ts_int = int(pd.Timestamp("2026-08-25 10:00:00").as_unit("us").value)
        cal["ts_int"] = ts_int
        cal["img_w"] = 352
        cal["img_h"] = 288
        # Solo RF-DETR truck (large enough > 1.15*e_area) + corroborated car
        cal["x1"] = [20.0, 100.0, 101.0]
        cal["y1"] = [140.0, 150.0, 151.0]
        cal["x2"] = [110.0, 140.0, 141.0]
        cal["y2"] = [220.0, 180.0, 181.0]
        boxes_out, *_ = pp.fuse_and_filter_camera(
            cid=26,
            ts_list=[ts_int],
            hours_arr=[10],
            roi_info=roi_info,
            car_fit_df=law_df,
            model_fam_map=fam_map,
            arr_ts_int=cal["ts_int"].to_numpy(dtype=np.int64),
            arr_fw=cal["img_w"].to_numpy(dtype=np.int32),
            arr_fh=cal["img_h"].to_numpy(dtype=np.int32),
            arr_mid=cal["model_id"].to_numpy(dtype=np.int16),
            arr_cid=cal["cls_id"].to_numpy(dtype=np.int8),
            arr_full=cal["is_full"].to_numpy(dtype=np.int8),
            arr_rawc=cal["conf"].to_numpy(dtype=np.float32),
            arr_calp=cal["cal_p"].to_numpy(dtype=np.float32),
            arr_xyxy=cal[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32),
            profile="v4_adapted",
        )
        cls_out = sorted(b[0] for b in boxes_out[0])
        self.assertEqual(cls_out, [0, 3])  # both car and solo RF-DETR truck preserved!

    def test_manifest_split_integrity_and_clean_proposals(self) -> None:
        split = json.loads((V4_DIR / "camera_split.json").read_text(encoding="utf-8"))
        tr, va, te = set(split["train_cameras"]), set(split["validation_cameras"]), set(split["test_cameras"])
        self.assertEqual((len(tr), len(va), len(te)), (75, 10, 15))
        self.assertFalse(tr & va or tr & te or va & te)
        self.assertTrue({26, 136, 1815, 599, 432, 411, 595, 500, 395, 126}.issubset(te))

        csv_lines = (V4_DIR / "selected_frames.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(csv_lines), 965)
        self.assertEqual(sum(1 for ln in csv_lines if not ln.strip()), 0)

        rep = json.loads((V4_DIR / "v4_proposals_clean_report.json").read_text(encoding="utf-8"))
        self.assertLess(rep["class_pct"]["truck"], 10.0)
        self.assertLess(rep["same_class_ios_gt_065_after"], 100)
        self.assertGreater(rep["kept_boxes"], 7000)
        self.assertLess(rep["kept_boxes"], 14000)

        clean_props = json.loads((V4_DIR / "v4_proposals_clean.json").read_text(encoding="utf-8"))
        # Cam 395 (idx=948, 348x261) must have no out-of-frame boxes and no giant building FP
        c395 = clean_props.get("948", [])
        self.assertTrue(all(0 <= b["x1"] < b["x2"] <= 348 and 0 <= b["y1"] < b["y2"] <= 261 for b in c395))
        self.assertFalse(any((b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) > 0.15 * 348 * 261 for b in c395))

    def test_merge_vlm_rescue_on_partial_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "merged.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(V4_DIR / "merge_vlm_rescue_v4.py"),
                    "--raw",
                    str(V4_DIR / "v4_vlm_rescue_raw_partial_10of184.json"),
                    "--proposals",
                    str(V4_DIR / "v4_proposals_clean.json"),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue(out_path.is_file())
            self.assertTrue((Path(tmp) / "v4_vlm_frame_audit.json").is_file())

    def test_export_synthetic_check_export_and_scorer_roundtrip(self) -> None:
        with (V4_DIR / "selected_frames.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        clean_props = json.loads((V4_DIR / "v4_proposals_clean.json").read_text(encoding="utf-8"))
        triage_reasons = {"night_hard_failure_signal", "validation_stratified", "heldout_test_stratified"}
        decisions = {
            str(i): {"decision": "accept", "boxes": clean_props.get(str(i), [])}
            for i, r in enumerate(rows)
            if r["sampling_reason"] in triage_reasons
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dec_path = tmp_dir / "triage_decisions.json"
            dec_path.write_text(json.dumps(decisions), encoding="utf-8")
            exp_dir = tmp_dir / "v4_export"
            res = subprocess.run(
                [sys.executable, str(V4_DIR / "export_labels.py"), "--decisions", str(dec_path), "--out", str(exp_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue((exp_dir / "dataset.yaml").is_file())
            self.assertTrue((exp_dir / "bkk_v4.yaml").is_file())
            man = json.loads((exp_dir / "v4_dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(man["ready_for_training_preflight"])

            # Verify COCO supercategory & round-trip diff < 0.01 px
            test_coco = json.loads((exp_dir / "test" / "_annotations.coco.json").read_text(encoding="utf-8"))
            self.assertTrue(all("supercategory" in c for c in test_coco["categories"]))
            im0 = next(im for im in test_coco["images"] if any(a["image_id"] == im["id"] for a in test_coco["annotations"]))
            anns0 = [a for a in test_coco["annotations"] if a["image_id"] == im0["id"]]
            lbl_lines = (exp_dir / "test" / "labels" / f"{Path(im0['file_name']).stem}.txt").read_text().splitlines()
            self.assertEqual(len(anns0), len(lbl_lines))
            w, h = im0["width"], im0["height"]
            for ann, ln in zip(anns0, lbl_lines):
                _, cx, cy, nw, nh = map(float, ln.split())
                self.assertAlmostEqual(ann["bbox"][0], (cx - nw / 2) * w, delta=0.01)
                self.assertAlmostEqual(ann["bbox"][1], (cy - nh / 2) * h, delta=0.01)

            # Synthetic train builder
            syn_dir = tmp_dir / "v4_export_syn"
            res_syn = subprocess.run(
                [sys.executable, str(V4_DIR / "build_synthetic_train.py"), "--dataset", str(exp_dir), "--out", str(syn_dir), "--count", "6"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_syn.returncode, 0, msg=res_syn.stderr)

            # modal_train_v4.check_export with lightweight modal stub if modal not installed locally
            if "modal" not in sys.modules:
                try:
                    import modal  # noqa: F401
                except ImportError:
                    stub = types.ModuleType("modal")
                    stub.App = lambda *a, **k: types.SimpleNamespace(function=lambda **kw: (lambda fn: fn), local_entrypoint=lambda: (lambda fn: fn))
                    stub.Volume = types.SimpleNamespace(from_name=lambda *a, **k: None)
                    stub.Image = types.SimpleNamespace(debian_slim=lambda **kw: types.SimpleNamespace(apt_install=lambda *a: types.SimpleNamespace(uv_pip_install=lambda *a: types.SimpleNamespace(env=lambda d: None))))
                    sys.modules["modal"] = stub
            import modal_train_v4  # noqa: E402

            chk = modal_train_v4.check_export(syn_dir)
            self.assertEqual(chk["cameras"], {"train": 75, "valid": 10, "test": 15})

            # Scorer dry-run using ground truth as perfect predictions
            preds = {
                "systems": {
                    "perfect_check": [
                        {
                            "cam_id": im["cam_id"],
                            "timestamp": im["timestamp"],
                            "predictions": [
                                {"category_id": a["category_id"], "bbox": a["bbox"], "score": 0.99}
                                for a in test_coco["annotations"]
                                if a["image_id"] == im["id"]
                            ],
                        }
                        for im in test_coco["images"]
                    ]
                }
            }
            pred_path = tmp_dir / "preds.json"
            score_path = tmp_dir / "scorecard.json"
            pred_path.write_text(json.dumps(preds), encoding="utf-8")
            res_sc = subprocess.run(
                [
                    sys.executable,
                    str(V4_DIR / "score_v4_candidates.py"),
                    "--ground-truth",
                    str(exp_dir / "test" / "_annotations.coco.json"),
                    "--predictions",
                    str(pred_path),
                    "--out",
                    str(score_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_sc.returncode, 0, msg=res_sc.stderr)
            sc = json.loads(score_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(sc["systems"]["perfect_check"]["total_count_mae"], 0.0, places=6)

    def test_validate_v4_contract_on_canonical_parquet(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                str(V4_DIR / "validate_v4_contract.py"),
                "--parquet",
                str(REPO_ROOT / "data" / "vehicle_counts.parquet"),
                "--manifest",
                str(REPO_ROOT / "Dataset_Clean_V1" / "image_quality_manifest.parquet"),
                "--camera-info",
                str(REPO_ROOT / "Dataset_Clean_V1" / "cctv_info_cleaned.parquet"),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_triage_http_endpoints_and_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "triage_decisions.json"
            args = triage_app.parse_args(["--port", "0", "--out", str(out_json)])
            srv = triage_app.build_server(args)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                health = json.loads(urllib.request.urlopen(f"{base}/api/health", timeout=3).read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["frames"], 244)
                items = json.loads(urllib.request.urlopen(f"{base}/api/list", timeout=3).read().decode("utf-8"))
                self.assertEqual(len(items), 244)
                for v in (0, 1, 2, 3):
                    with urllib.request.urlopen(f"{base}/image/0?v={v}", timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        self.assertGreater(len(r.read()), 1000)

                # Test POST sanitization (0x0 box dropped, out-of-frame clamped)
                key = items[0]["frame_index"]
                payload = json.dumps(
                    {
                        "decision": "accept",
                        "boxes": [
                            {"x1": 10, "y1": 10, "x2": 10, "y2": 10, "cls": 0},
                            {"x1": -5, "y1": 5, "x2": 999, "y2": 50, "cls": 1},
                        ],
                    }
                ).encode("utf-8")
                req = urllib.request.Request(f"{base}/api/decision/{key}", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                res_post = json.loads(urllib.request.urlopen(req, timeout=3).read().decode("utf-8"))
                self.assertTrue(res_post["ok"] and res_post["persisted"])
                saved = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(len(saved[str(key)]["boxes"]), 1)
                self.assertGreaterEqual(saved[str(key)]["boxes"][0]["x1"], 0.0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_ast_syntax_and_no_hardcoded_user_paths(self) -> None:
        for folder in (V4_DIR, V34_DIR):
            for p in sorted(folder.glob("*.py")):
                txt = p.read_text(encoding="utf-8")
                ast.parse(txt, filename=str(p))
                if folder == V4_DIR:
                    self.assertIsNone(re.search(r"[A-Za-z]:\\Users\\", txt), msg=f"Hardcoded user path in {p}")


if __name__ == "__main__":
    unittest.main()
