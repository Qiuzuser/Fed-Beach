"""Scientific invariants for portable shared5 data and QU-only resplitting."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from datautil.covidxr_shared5 import LABELS, GLOBAL_LABELS, GLOBAL_IDS, PROTOCOL, resplit_qu, validate_shared5, load_shared5, _verify_images
from datautil.covidxr_split import CLIENTS, assign_groups
from datautil.prepare_data import fed_covidxr, fed_covidxr_w


def membership():
    rows = []
    for cid, source in enumerate(CLIENTS):
        for label, name in enumerate(LABELS[cid]):
            for i in range(20):
                key = f'{source}:{label}:{i}'
                digest = hashlib.sha256(key.encode()).hexdigest()
                rows.append(dict(sample_id=key, source=source, client=cid, label=label,
                                 local_label=label, label_name=name, global_label=GLOBAL_IDS[cid][label],
                                 patient_key='' if cid == 0 else key, relative_path=key + '.png',
                                 group_id=key, image_family=key, file_sha256=digest, rgb_sha256=digest,
                                 exclusion_reason='', split_origin='original'))
    frame = assign_groups(pd.DataFrame(rows), labels=LABELS)
    frame.loc[(frame.client == 0) & (frame.label == 0), 'split'] = 'train'
    return frame


def test_resplit_preserves_data_other_sources_and_reproducibility():
    original = membership()
    with pytest.raises(ValueError, match='Missing class in QU'):
        validate_shared5(original)
    result = resplit_qu(original)
    validate_shared5(result)
    pd.testing.assert_frame_equal(original[original.client != 0], result[result.client != 0])
    assert original.sample_id.tolist() == result.sample_id.tolist()
    assert (result.loc[result.client == 0, 'patient_key'] == '').all()
    repeated = resplit_qu(original.sample(frac=1, random_state=42))
    assert result.set_index('sample_id').split.to_dict() == repeated.set_index('sample_id').split.to_dict()
    for _, group in result[result.client == 0].groupby('label'):
        assert group.split.value_counts().to_dict() == {'train': 16, 'validation': 2, 'test': 2}


def test_mapping_and_leakage_errors_cannot_pass_validation():
    frame = resplit_qu(membership())
    bad = frame.copy()
    bad.loc[0, 'global_label'] = 4
    with pytest.raises(ValueError, match='global labels'):
        validate_shared5(bad)
    for column in ('image_family', 'patient_key', 'file_sha256'):
        bad = frame.copy()
        train = bad.index[(bad.client == 1) & (bad.split == 'train')][0]
        test = bad.index[(bad.client == 1) & (bad.split == 'test')][0]
        bad.loc[test, column] = bad.loc[train, column]
        with pytest.raises(ValueError, match='leakage'):
            validate_shared5(bad)


def test_unknown_qu_requires_optin_and_never_claims_patient_isolation():
    frame = resplit_qu(membership())
    manifest = dict(allow_qu_unidentified=True, ready_for_training=True, ready_for_strict_patient_training=False)
    with patch('datautil.covidxr_shared5._read_manifest', return_value=(frame, manifest, Path('manifest.json'))), \
            patch('datautil.covidxr_shared5._verify_images') as verify:
        with pytest.raises(ValueError, match='explicit'):
            load_shared5('/unused', '/unused')
        load_shared5('/unused', '/unused', True)
        verify.assert_called_once()
        manifest['ready_for_strict_patient_training'] = True
        with pytest.raises(ValueError, match='misrepresents'):
            load_shared5('/unused', '/unused', True)


def test_portable_images_accept_changed_timestamp_but_detect_same_size_corruption(tmp_path):
    path = tmp_path / 'image.png'
    path.write_bytes(b'image content')
    frame = pd.DataFrame([dict(relative_path=path.name, file_bytes=13, mtime_ns=0,
                               file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
    _verify_images(tmp_path, frame)
    path.write_bytes(b'changed bytes')
    with pytest.raises(ValueError, match='changed'):
        _verify_images(tmp_path, frame)


def test_all_folds_use_dynamic_labels_and_keep_target_out_of_training(tmp_path):
    frame = resplit_qu(membership())
    manifest = dict(protocol=PROTOCOL, split_seed=0, assignments_sha256='fixed',
                    client_labels=[list(x) for x in LABELS], global_labels=list(GLOBAL_LABELS))
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    for fold in range(4):
        args = SimpleNamespace(root_dir='/unused', covidxr_split_dir=str(tmp_path),
                               covidxr_allow_qu_unidentified=True, unseen_client=fold, batch=32)
        with patch('datautil.covidxr_shared5.load_shared5', return_value=(frame, manifest, path)):
            groups = fed_covidxr(args)
            pooled = fed_covidxr_w(args)
        assert args.num_classes == 5
        assert args.client_label_names == [list(x) for x in LABELS]
        target = set(frame[frame.client == fold].sample_id)
        assert set(args.unseen_data.dataset.sample_ids) == target
        assert not target.intersection(pooled.sample_ids)
        selected = frame[(frame.client != fold) & (frame.split == 'train')]
        assert pooled.labels == selected.global_label.tolist()
        for cid in range(4):
            if cid != fold:
                for group in groups:
                    assert set(group[cid].dataset.labels) == set(range(len(LABELS[cid])))
