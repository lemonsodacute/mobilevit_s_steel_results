"""Read-only audit of the frozen ROI set. No predictions or checkpoint selection."""
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

LOCK = '24c30d0f721b0a5d4360b46dd22411ca9e8f60c2b131fd192fd1e01fb2313f09'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def views(image):
    for k in range(4):
        view = np.rot90(image, k, axes=(-2, -1))
        yield view
        yield view[..., ::-1]


def norm(images):
    x = images.reshape(len(images), -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def detail_score(x, y):
    # Remove broad illumination gradients before comparing the fine texture.
    def detail(image):
        a = image.astype(np.float32)
        return a - cv2.GaussianBlur(a, (0, 0), 2)
    u, v = norm(np.stack([detail(x), detail(y)]))
    return float(u @ v)


def audit(root):
    base = Path(root)
    folder = base / 'data/processed/manifests'
    lock = (folder / 'MANIFEST_LOCK.json').read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(lock).hexdigest() == LOCK, 'Unexpected manifest lock')
    locked = json.loads(lock)['files']
    for name, item in locked.items():
        data = (base / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == item['sha256'], f'CSV changed: {name}')

    def read(name):
        with (folder / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def pixels(row):
        path = base / row['filepath']
        x = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        require(x is not None and x.shape == (224, 224), f'Invalid ROI: {path}')
        return x

    raw = {r['origin_id']: r for r in read('train_raw')}
    parts = {n: read(n) for n in ['train_aug', 'val', 'test_neu_clean', 'test_enriched']}
    require(len(raw) == 1938 and set(raw) == {r['origin_id'] for r in parts['train_aug']},
            'Offline train does not match train_raw')
    for r in parts['train_aug']:
        src = raw[r['origin_id']]
        require(all(src[k] == r[k] for k in ('source', 'label', 'class_name')), 'Augment label mismatch')
    require({r['filepath'] for r in parts['train_aug'] if r['aug_tag'] == 'raw'} ==
            {r['filepath'] for r in raw.values()}, 'Missing raw training ROI')
    result = {'locked_csv': len(locked), 'partitions': {}, 'overlaps': {}, 'within_duplicates': {},
              'review': [], 'screen': 'D4, NCC >=0.95 at 32 and 224. Flag fine texture NCC >=0.90.',
              'candidates': 0, 'max_texture_correlation': None}
    small, digest, origins = {}, {}, {}
    for name, rows in parts.items():
        hashes = defaultdict(list)
        thumbnails = []
        for row in rows:
            image = pixels(row)
            hashes[hashlib.sha256(image.tobytes()).hexdigest()].append(row)
            thumbnails.append(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA))
        origins[name] = {r['origin_id'] for r in rows}
        digest[name] = set(hashes)
        small[name] = np.stack(thumbnails)
        result['partitions'][name] = dict(rows=len(rows), origins=len(origins[name]), pixel_hashes=len(hashes))
        result['within_duplicates'][name] = [
            [dict(origin_id=r['origin_id'], label=r['class_name'], tag=r['aug_tag']) for r in g]
            for g in hashes.values() if len(g) > 1
        ]

    # Stress views intentionally share their originals with test_neu_clean.
    for a, b in itertools.combinations(parts, 2):
        common = origins[a] & origins[b]
        same = digest[a] & digest[b]
        require(not common and not same, f'Leakage {a} vs {b}: {len(common)} origins, {len(same)} hashes')
        result['overlaps'][a + '/' + b] = {'origins': len(common), 'pixels': len(same)}
        left = norm(small[a])
        for turn, variant in enumerate(views(small[b])):
            right = norm(variant)
            for start in range(0, len(left), 512):
                scores = left[start:start+512] @ right.T
                for i, j in zip(*np.where(scores >= 0.95)):
                    ra, rb = parts[a][start+i], parts[b][j]
                    x, y = pixels(ra), list(views(pixels(rb)))[turn]
                    if np.array_equal(x, y):
                        raise ValueError(f'Transformed duplicate: {ra["filepath"]}, {rb["filepath"]}')
                    u, v = norm(np.stack([x, y]))
                    r = float(u @ v)
                    if r >= 0.95:
                        score = detail_score(x, y)
                        result['candidates'] += 1
                        value = result['max_texture_correlation']
                        result['max_texture_correlation'] = score if value is None else max(score, value)
                        if score >= 0.90:
                            result['review'].append(dict(left=ra['filepath'], right=rb['filepath'],
                                                       d4=turn, correlation=r, detail=score))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, help='Root containing data/processed/manifests')
    parser.add_argument('--out', type=Path, default=Path('data_audit.json'))
    args = parser.parse_args()
    report = audit(args.root)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report['partitions'], report['within_duplicates'], 'Pairs to review:', len(report['review']))
