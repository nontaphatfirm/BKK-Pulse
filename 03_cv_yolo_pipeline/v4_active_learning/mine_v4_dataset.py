"""Build camera-disjoint V4 frame manifests and a failure-signal audit (CPU only)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from zipfile import ZipFile

FIXED_TEST = [26, 136, 1815, 599, 432, 411, 595, 500, 395, 126]


def allocate_cameras(cams: list[int], seed: int) -> tuple[list[int], list[int], list[int]]:
    missing = sorted(set(FIXED_TEST) - set(cams))
    if missing:
        raise ValueError(f"Required held-out cameras absent: {missing}")
    rest = sorted(set(cams) - set(FIXED_TEST))
    rng = np.random.default_rng(seed)
    extra_test = sorted(rng.choice(rest, size=5, replace=False).tolist())
    test = sorted(FIXED_TEST + extra_test)
    rest = [c for c in rest if c not in extra_test]
    val = sorted(rng.choice(rest, size=10, replace=False).tolist())
    train = sorted(set(rest) - set(val))
    assert (len(train), len(val), len(test)) == (75, 10, 15)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test


def stratified_sample(df: pd.DataFrame, n: int, seed: int, per_cam: int | None = None) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    rng = np.random.default_rng(seed)
    # Spread quota evenly by camera, then sample within coarse time/count strata.
    cams = sorted(df.cam_id.unique())
    pieces = []
    base, extra = divmod(n, len(cams))
    for idx, cam in enumerate(cams):
        g = df[df.cam_id == cam].copy()
        quota = min(len(g), per_cam if per_cam is not None else base + (idx < extra))
        if quota <= 0:
            continue
        hour = pd.to_datetime(g.timestamp).dt.hour
        g['_stratum'] = np.select([hour < 18, hour >= 18], ['day', 'night'], default='day')
        if 'total_vehicle_count' in g:
            q = g.total_vehicle_count.rank(method='first', pct=True)
            g['_stratum'] = g['_stratum'].astype(str) + '_' + pd.cut(q, [0,.33,.67,1], labels=['low','mid','high'], include_lowest=True).astype(str)
        groups = [v for _, v in g.groupby('_stratum', observed=True)]
        chosen=[]
        while len(chosen) < quota and groups:
            nxt=[]
            for part in groups:
                if len(chosen) >= quota: break
                ix=int(rng.integers(len(part))); chosen.append(part.iloc[ix]); part=part.drop(part.index[ix])
                if len(part): nxt.append(part)
            groups=nxt
        pieces.append(pd.DataFrame(chosen))
    out=pd.concat(pieces, ignore_index=True).drop(columns=['_stratum'], errors='ignore')
    if len(out)>n: out=out.sample(n=n, random_state=seed)
    return out


def sample_gold_eval(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Select equal day/night held-out frames, cover every test camera, and pin known failures."""
    if n < 2 or n % 2:
        raise ValueError("Gold evaluation size must be an even number")
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d.timestamp)
    d["_night"] = d.timestamp.dt.hour >= 18
    rng = np.random.default_rng(seed)
    picked: list[pd.Series] = []
    picked_keys: set[tuple[int, pd.Timestamp]] = set()
    counts_by_cam: dict[int, int] = {}
    target_day = target_night = n // 2

    def add(row: pd.Series) -> None:
        key = (int(row.cam_id), pd.Timestamp(row.timestamp))
        if key in picked_keys:
            return
        picked.append(row)
        picked_keys.add(key)
        counts_by_cam[key[0]] = counts_by_cam.get(key[0], 0) + 1

    required = [
        (26, pd.Timestamp("2026-08-25 20:30:42")),
        (26, pd.Timestamp("2026-08-25 21:00:42")),
        (136, pd.Timestamp("2026-08-25 18:36:12")),
    ]
    for cam, ts in required:
        hit = d[(d.cam_id.astype(int) == cam) & (d.timestamp == ts)]
        if hit.empty:
            raise ValueError(f"Required held-out night frame is unavailable: cam={cam} {ts}")
        add(hit.iloc[0])

    cam126_day = d[(d.cam_id.astype(int) == 126) & (~d._night)]
    if cam126_day.empty:
        raise ValueError("No valid daytime held-out frame for blind cam 126")
    add(cam126_day.sort_values(["total_vehicle_count", "failure_score"], ascending=False).iloc[0])
    cam1815_night = d[(d.cam_id.astype(int) == 1815) & d._night]
    if cam1815_night.empty:
        raise ValueError("No valid night held-out frame for cam 1815")
    add(cam1815_night.sort_values(["failure_score", "glare_ratio"], ascending=False).iloc[0])

    def take(cam: int, want_night: bool) -> bool:
        pool = d[(d.cam_id.astype(int) == cam) & (d._night == want_night)].copy()
        if pool.empty:
            return False
        picked_index = pd.MultiIndex.from_tuples(list(picked_keys), names=["cam_id", "timestamp"])
        pool_index = pd.MultiIndex.from_arrays([pool.cam_id.astype(int), pool.timestamp])
        pool = pool.loc[~pool_index.isin(picked_index)]
        if pool.empty:
            return False
        if want_night:
            pool = pool.sort_values(["failure_score", "glare_ratio", "brightness_mean"], ascending=[False, False, True])
        else:
            pool = pool.sort_values(["truck_count", "motorcycle_count", "total_vehicle_count"], ascending=False)
        head = pool.head(min(12, len(pool)))
        add(head.iloc[int(rng.integers(len(head)))])
        return True

    cams = sorted(d.cam_id.astype(int).unique())
    for cam in rng.permutation(cams).tolist():
        cam = int(cam)
        if counts_by_cam.get(cam, 0):
            continue
        need_day = target_day - sum(not bool(row._night) for row in picked)
        need_night = target_night - sum(bool(row._night) for row in picked)
        want_night = need_night / max(target_night, 1) >= need_day / max(target_day, 1)
        if not take(cam, want_night) and not take(cam, not want_night):
            raise ValueError(f"No day/night candidate for held-out camera {cam}")

    while len(picked) < n:
        day_count = sum(not bool(row._night) for row in picked)
        night_count = len(picked) - day_count
        need_day, need_night = target_day - day_count, target_night - night_count
        if need_day <= 0 and need_night <= 0:
            break
        want_night = need_night > need_day
        order = [int(cam) for cam in rng.permutation(cams) if counts_by_cam.get(int(cam), 0) < 2]
        added = False
        for cam in order:
            if take(cam, want_night) or take(cam, not want_night):
                added = True
                break
        if not added:
            raise ValueError("Could not fill balanced gold-eval sample without duplicate frames")

    result = pd.DataFrame(picked).drop(columns=["_night"], errors="ignore")
    if len(result) != n or result.duplicated(["cam_id", "timestamp"]).any():
        raise ValueError("Gold-eval sampler produced a wrong-size or duplicate sample")
    if int((result.timestamp.dt.hour >= 18).sum()) != target_night:
        raise ValueError("Gold-eval night quota was not met")
    if result.cam_id.nunique() != len(cams):
        raise ValueError("Gold-eval sample does not cover every held-out camera")
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--counts', type=Path, default=Path('data/vehicle_counts.parquet'))
    ap.add_argument('--manifest', type=Path, default=Path('Dataset_Clean_V1/image_quality_manifest.parquet'))
    ap.add_argument('--out-dir', type=Path, default=Path('03_cv_yolo_pipeline/v4_active_learning'))
    ap.add_argument('--images-zip', type=Path, default=Path('../_drive_analysis/BKK-Pulse_Drive/Dataset_Clean_V2_Final/cctv_images.zip'))
    ap.add_argument('--seed', type=int, default=20261126)
    ap.add_argument('--day-train', type=int, default=720); ap.add_argument('--night-train', type=int, default=120)
    ap.add_argument('--validation', type=int, default=100); ap.add_argument('--test', type=int, default=24)
    ap.add_argument('--emit-stdout', action='store_true')
    a=ap.parse_args();
    if not a.emit_stdout: a.out_dir.mkdir(parents=True, exist_ok=True)
    counts=pd.read_parquet(a.counts); manifest=pd.read_parquet(a.manifest)
    counts['timestamp']=pd.to_datetime(counts.timestamp); manifest['timestamp']=pd.to_datetime(manifest.timestamp)
    cams=sorted(counts.cam_id.unique().astype(int).tolist())
    if len(cams)!=100: raise ValueError(f'Expected 100 cameras in counts, found {len(cams)}')
    train,val,test=allocate_cameras(cams,a.seed)
    good=manifest[manifest.is_valid.fillna(False) & ~manifest.is_manual_excluded.fillna(False)].copy()
    m=good.merge(counts, on=['cam_id','timestamp'], how='inner', validate='one_to_one')
    m['hour']=m.timestamp.dt.hour
    m['is_night']=m.hour>=18
    m['failure_score']=(m.foreground_ratio.fillna(0)-1.2*m.road_occupancy_ratio.fillna(0))
    m['sampling_reason']=''
    # Hard-night selection favors elevated FG/occupancy mismatch, darkness and glare.
    night=m[(m.cam_id.isin(train)) & (m.is_night | (m.brightness_mean<65) | (m.glare_ratio>.04))].copy()
    night['sampling_reason']='night_hard_failure_signal'
    night=stratified_sample(night,a.night_train,a.seed+1,per_cam=3)
    day=m[(m.cam_id.isin(train)) & (m.hour.between(7,17))].copy()
    # A daytime glare frame may also qualify for the hard-failure sample; keep it only once.
    hard_keys=pd.MultiIndex.from_frame(night[["cam_id","timestamp"]])
    day_keys=pd.MultiIndex.from_frame(day[["cam_id","timestamp"]])
    day=day.loc[~day_keys.isin(hard_keys)].copy()
    day['sampling_reason']='day_clean_stratified'
    day=stratified_sample(day,a.day_train,a.seed+2)
    v=m[m.cam_id.isin(val)].copy(); v['sampling_reason']='validation_stratified'
    v=stratified_sample(v,a.validation,a.seed+3)
    t=m[m.cam_id.isin(test)].copy(); t['sampling_reason']='heldout_test_stratified'
    t=sample_gold_eval(t,a.test,a.seed+4)
    selected=pd.concat([day,night,v,t],ignore_index=True)
    if selected.duplicated(['cam_id','timestamp']).any(): raise ValueError('Selected frame timestamps must be globally unique')
    selected['split']=np.where(selected.cam_id.isin(train),'train',np.where(selected.cam_id.isin(val),'validation','test'))
    selected['image_zip_path']=str(a.images_zip.resolve())
    with ZipFile(a.images_zip) as z: available=set(z.namelist())
    selected['image_zip_member']=selected.clean_rel_path
    selected['image_exists']=selected.clean_rel_path.isin(available)
    if not selected.image_exists.all(): raise ValueError(f'Missing raw images: {(~selected.image_exists).sum()}')
    selected['image_rel_path']=selected.clean_rel_path
    splits={'seed':a.seed,'train_cameras':train,'validation_cameras':val,'test_cameras':test,'counts':{'train_day':len(day),'train_night_hard':len(night),'validation':len(v),'heldout_test':len(t)},'camera_disjoint':True}
    if a.emit_stdout:
        print('@@SPLITS@@'+json.dumps(splits))
        print('@@CSV@@')
        print(selected.to_csv(index=False, lineterminator='\n'), end='')
        audit=m.copy(); audit['night_hard']=audit.is_night | (audit.brightness_mean<65) | (audit.glare_ratio>.04)
        report=['# Friend 60K Failure-Signal Audit','',f'- Rows joined to valid, non-excluded manifest frames: {len(m):,}',f'- Cameras: {m.cam_id.nunique()}',f'- Frames flagged night/dark/glare: {int(audit.night_hard.sum()):,}',f'- High foreground/occupancy mismatch (top 1%): {int((audit.failure_score>=audit.failure_score.quantile(.99)).sum()):,}','', 'Weak-label sampling signals only; these are not verified detector errors or ground truth.']
        print('@@REPORT@@'+'\\n'.join(report))
        return
    selected.to_parquet(a.out_dir/'selected_frames.parquet',index=False)
    (a.out_dir/'selected_frames.csv').write_text(selected.to_csv(index=False, lineterminator='\n'), encoding='utf-8')
    (a.out_dir/'camera_split.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    audit=m.copy(); audit['night_hard']=audit.is_night | (audit.brightness_mean<65) | (audit.glare_ratio>.04)
    report=['# Friend 60K Failure-Signal Audit','',f'- Rows joined to valid, non-excluded manifest frames: {len(m):,}',f'- Cameras: {m.cam_id.nunique()}',f'- Frames flagged night/dark/glare: {int(audit.night_hard.sum()):,}',f'- High foreground/occupancy mismatch (top 1%): {int((audit.failure_score>=audit.failure_score.quantile(.99)).sum()):,}','', 'These are weak-label sampling signals from the existing counts, not verified detector errors or ground truth. Inspect source frames before making accuracy claims.','', '## Selected sample sizes','',json.dumps(splits['counts'],indent=2)]
    (a.out_dir/'FRIEND_60K_FAILURE_AUDIT.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(splits,indent=2))

if __name__=='__main__': main()
