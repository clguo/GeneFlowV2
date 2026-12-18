"""C2-style 80:20 spatial holdout using exact native HEST crop boxes."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.spatial_split import (
    cell_id_sha256, create_spatial_split_manifest, load_split_manifest,
    manifest_sha256, save_split_manifest,
)

BOX = ['crop_x0', 'crop_y0', 'crop_x1', 'crop_y1']


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def exact_box_audit(train, val):
    """Count train rectangles sharing any positive-area region with val.

    KD-tree only finds candidates; the decision uses original half-open boxes.
    Supports different rectangle sizes and excludes edge-only contact.
    """
    if len(train) == 0 or len(val) == 0:
        return 0
    a = train[BOX].to_numpy(dtype=np.float64)
    b = val[BOX].to_numpy(dtype=np.float64)
    ac = (a[:, :2] + a[:, 2:]) / 2
    bc = (b[:, :2] + b[:, 2:]) / 2
    radius = ((a[:, 2:] - a[:, :2]).max() + (b[:, 2:] - b[:, :2]).max()) / 2
    tree = cKDTree(bc)
    hits = 0
    for start in range(0, len(a), 2048):
        nearby = tree.query_ball_point(ac[start:start+2048], r=radius, p=np.inf, workers=1)
        for local, indices in enumerate(nearby):
            if not indices:
                continue
            x = a[start + local]
            y = b[indices]
            overlaps = (x[0] < y[:, 2]) & (x[2] > y[:, 0]) & (x[1] < y[:, 3]) & (x[3] > y[:, 1])
            hits += int(overlaps.any())
    return hits


def split_sample(frame, seed=42):
    ids = frame.pair_id.astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate pair IDs')
    boxes = frame[BOX].to_numpy(dtype=np.float64)
    widths = boxes[:, 2:] - boxes[:, :2]
    if not np.isfinite(boxes).all() or not (widths > 0).all():
        raise ValueError('Nonfinite or invalid crop boxes')
    # Every HEST sample has one native square crop size. Fail rather than
    # silently approximating if a future dataset violates this assumption.
    if not (widths == widths[0, 0]).all():
        raise ValueError('C2 splitter requires a single square native crop size per sample')
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    result = create_spatial_split_manifest(
        ids, dict(zip(ids, centers)), val_fraction=0.2,
        patch_size_pixels=float(widths[0, 0]), seed=seed,
        spatial_key='native_crop_box_center',
    )
    train = frame[frame.pair_id.isin(result['train_cell_ids'])]
    val = frame[frame.pair_id.isin(result['val_cell_ids'])]
    hits = exact_box_audit(train, val)
    if hits:
        raise AssertionError(f'{hits} training crop boxes overlap validation')
    if result['missing_coordinate_count']:
        raise AssertionError('Unexpected missing coordinates')
    # Small samples can only approximate 20% to cell-count granularity.
    if abs(result['val_fraction_retained'] - 0.2) > max(0.002, 2 / result['retained_cell_count']):
        raise AssertionError('Retained split deviates excessively from 80:20')
    result['exact_box_overlap_train_cells'] = hits
    result['manifest_sha256'] = manifest_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    summary = json.loads((root/'dataset_summary.json').read_text())
    if summary['status'] != 'complete_validated':
        raise RuntimeError('Requires completed full dataset validation')
    cfg = json.loads((root/'build_config.json').read_text())
    m = pd.read_parquet(root/'manifest.parquet')
    assert len(m) == summary['pairs'] and m.pair_id.is_unique
    assert set(m.sample_id) == set(cfg['sample_ids'])
    assert np.array_equal(m.rna_row.to_numpy(), np.arange(len(m)))
    out = root/'splits'
    out.mkdir(exist_ok=True)
    c2 = PROJECT/'processed_data/derived/c2_singlecell/split_manifest_seed42.json'
    c2_ref = load_split_manifest(c2)
    assert c2_ref['strategy'] == 'spatial_contiguous_holdout_with_guard_band'
    assert c2_ref['val_fraction_requested'] == 0.2
    aggregate = {key: [] for key in ['train_cell_ids', 'val_cell_ids', 'buffer_dropped_cell_ids']}
    samples = []
    for sid, frame in m.groupby('sample_id', sort=True, observed=True):
        report = json.loads((root/'shards'/sid/'validation.json').read_text())
        assert report['status'] == 'passed' and report['pairs'] == len(frame)
        split = split_sample(frame, args.seed)
        save_split_manifest(split, out/f'{sid}_split.json')
        for key in aggregate:
            aggregate[key].extend(split[key])
        sample = {key: value for key, value in split.items() if not isinstance(value, list)}
        sample.update(sample_id=str(sid), organ=str(frame.organ.iloc[0]))
        samples.append(sample)
        print(sid, 'train', split['train_count'], 'val', split['val_count'],
              'buffer', split['buffer_dropped_count'], 'native_width', split['patch_size_pixels'], flush=True)
    sets = {key: set(ids) for key, ids in aggregate.items()}
    train, val, buffer = sets.values()
    assert not (train & val or train & buffer or val & buffer)
    assert train | val | buffer == set(m.pair_id)
    for key, ids in aggregate.items():
        assert len(ids) == len(sets[key])
        aggregate[key] = sorted(ids)
    retained = len(train) + len(val)
    assert abs(len(val)/retained - 0.2) < 0.002
    manifest = {
        'version': 1, 'strategy': c2_ref['strategy'], 'split_scope': 'per_sample_guarded_spatial',
        'seed': args.seed, 'spatial_key': 'native_crop_box_center', 'coordinate_units': 'native WSI pixels',
        'patch_size_pixels': None, 'patch_size_policy': 'Actual square crop width per sample; see sample_splits',
        'val_fraction_requested': 0.2, 'val_fraction_retained': len(val)/retained,
        'dataset_cell_count': len(m), 'coordinate_cell_count': len(m), 'retained_cell_count': retained,
        'train_count': len(train), 'val_count': len(val), 'buffer_dropped_count': len(buffer),
        'missing_coordinate_count': 0, 'missing_coordinate_cell_ids': [],
        'sample_count': len(samples), 'sample_splits': samples,
        'overlap_audit_train_cells_with_val_overlap': 0,
        'overlap_rule': 'Within each source WSI, exact half-open native crop boxes must have zero positive-area intersection across train and val.',
        'dataset_cell_id_sha256': cell_id_sha256(m.pair_id),
        'source_manifest_file_sha256': file_sha(root/'manifest.parquet'),
        'gene_file_sha256': cfg['gene_file_sha256'],
        'c2_reference_manifest_sha256': c2_ref['manifest_sha256'],
        'evaluation_scope': 'Within-slide spatial holdout; not unseen-patient or unseen-slide generalization.',
        **aggregate,
    }
    manifest['manifest_sha256'] = manifest_sha256(manifest)
    manifest_path = root/f'split_manifest_seed{args.seed}.json'
    save_split_manifest(manifest, manifest_path)
    load_split_manifest(manifest_path, m.pair_id.tolist())
    tables = {}
    for label, ids in [('train',train),('val',val),('buffer',buffer)]:
        table = m[m.pair_id.isin(ids)].copy()
        table['split'] = label
        table.to_parquet(out/f'{label}.parquet', index=False)
        tables[label] = table
    # Global hash audit also catches identical pixels exported under distinct IDs/samples.
    duplicated_hashes = set(tables['train'].image_sha256) & set(tables['val'].image_sha256)
    if duplicated_hashes:
        raise AssertionError(f'{len(duplicated_hashes)} image hashes appear in both train and val; investigate source duplication')
    # Re-read final views, independently of in-memory split construction.
    train_view = pd.read_parquet(out/'train.parquet')
    val_view = pd.read_parquet(out/'val.parquet')
    checked = 0
    for sid in cfg['sample_ids']:
        checked += exact_box_audit(train_view[train_view.sample_id==sid], val_view[val_view.sample_id==sid])
    assert checked == 0
    assert set(train_view.pair_id) == train and set(val_view.pair_id) == val
    class_counts = pd.concat([table.groupby(['organ_id','organ'],observed=True).size().reset_index(name='pairs').assign(split=label)
                              for label,table in tables.items()],ignore_index=True)
    class_counts.to_csv(out/'class_counts.csv',index=False)
    audit = {
        'status': 'passed', 'dataset_pairs': len(m), 'train_pairs': len(train), 'val_pairs': len(val),
        'buffer_excluded_pairs': len(buffer), 'val_fraction_retained': len(val)/retained,
        'sample_count': len(samples), 'seed': args.seed,
        'train_val_pair_id_overlap': len(train & val),
        'train_val_identical_image_hashes': len(duplicated_hashes),
        'train_cells_with_overlapping_val_crop_boxes': checked,
        'all_pairs_accounted_for_exactly_once': True,
        'split_manifest_sha256': manifest['manifest_sha256'],
        'source_manifest_file_sha256': manifest['source_manifest_file_sha256'],
        'artifact_sha256': {str(p.relative_to(root)): file_sha(p) for p in [manifest_path,out/'train.parquet',out/'val.parquet',out/'buffer.parquet']},
        'c2_reference': str(c2), 'c2_reference_manifest_sha256': c2_ref['manifest_sha256'],
        'evaluation_scope': manifest['evaluation_scope'],
        'preprocessing_rule': 'Use the fixed 377-gene order and per-cell library normalization; fit any learned statistics or evaluation model only on train.',
        'sample_summary': [{k:s[k] for k in ['sample_id','organ','train_count','val_count','buffer_dropped_count','patch_size_pixels','val_fraction_retained']} for s in samples],
    }
    dump(out/'audit.json',audit)
    summary['split'] = {'strategy': manifest['strategy'], 'scope': manifest['split_scope'],
                        'manifest': manifest_path.name, 'audit': 'splits/audit.json',
                        'train_count': len(train), 'val_count': len(val), 'buffer_count': len(buffer),
                        'manifest_sha256': manifest['manifest_sha256'], 'status': 'passed'}
    dump(root/'dataset_summary.json',summary)
    print(json.dumps({k:v for k,v in audit.items() if k != 'sample_summary'},indent=2),flush=True)


if __name__ == '__main__':
    main()
