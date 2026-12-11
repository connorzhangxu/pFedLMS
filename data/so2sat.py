"""Official So2Sat LCZ42 download and lazy paired SAR/optical dataset.

Run from the project root: python -m data.so2sat
The FL split is implemented by dataset_utils.py, not by this reader.
"""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import time
import urllib.request
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
MODE_CHANNELS = {'fusion': 18, 'sar': 8, 'optical': 10}

def input_channels(mode='fusion'):
    if mode not in MODE_CHANNELS:
        raise ValueError(f'Unknown So2Sat mode: {mode}. Choose from {tuple(MODE_CHANNELS)}.')
    return MODE_CHANNELS[mode]
REVISION = 'b5c817486899935e864832b93086cc87f3eee473'
BASE_URL = f'https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42/resolve/{REVISION}/v4'
FILES = {'train': ('training.h5', 16002423246, 'a72f8e834198312360c217b23fc3b9e1af3acd916b046d9bd0f91fa93d402b27', 352366), 'test': ('testing.h5', 1100520239, 'df7c3498bd265d21dbec03f5f618b0a901848536f96f0ff4f4e80be782d17f97', 24188), 'validation': ('validation.h5', 1100208338, 'd8b0ad2030d4b873e0d41bcb69d73f7a9ecd1586d212a869cf7bb1d6f10e59a2', 24119)}

def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()

def _validate_h5(path, mode='fusion'):
    input_channels(mode)
    with h5py.File(path, 'r') as file:
        if 'label' not in file or len(file['label'].shape) != 2:
            raise ValueError(f'{path}: expected label=(N,17).')
        n = file['label'].shape[0]
        if n == 0 or file['label'].shape != (n, 17):
            raise ValueError(f'{path}: expected nonempty label=(N,17).')
        required = [('sen1', 8)] if mode == 'sar' else [('sen2', 10)]
        if mode == 'fusion':
            required = [('sen1', 8), ('sen2', 10)]
        for key, channels in required:
            if key not in file or file[key].shape != (n, 32, 32, channels):
                raise ValueError(f'{path}: {mode} requires {key}=(N,32,32,{channels}) aligned with label. Use the complete official paired HDF5 file.')
            file[key][n - 1]
        file['label'][n - 1]
        return n

@contextmanager
def _prepare_lock(root):
    """Only one sweep process downloads/extracts a split at a time."""
    with (root / '.prepare.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b'0')
                lock.flush()
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

def _download_archive(url, archive, size, digest):
    if archive.exists():
        if archive.stat().st_size == size and _sha256(archive) == digest:
            return
        raise ValueError(f'{archive}: checksum mismatch. Move/remove this file and retry.')
    partial = archive.with_name(archive.name + '.part')
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError(f'{partial}: larger than the official file. Remove it and retry.')
        request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 206:
                    content_range = response.headers.get('Content-Range', '')
                    if not content_range.startswith(f'bytes {offset}-'):
                        raise ValueError(f'Unexpected download range: {content_range}')
                elif response.status == 200:
                    offset = 0
                else:
                    raise OSError(f'Unexpected HTTP status {response.status}')
                print(f'Downloading {archive.name}: {offset / 1000000000.0:.2f}/{size / 1000000000.0:.2f} GB', flush=True)
                last_report = time.monotonic()
                with partial.open('ab' if offset else 'wb') as output:
                    while True:
                        block = response.read(8 * 1024 ** 2)
                        if not block:
                            break
                        output.write(block)
                        offset += len(block)
                        if time.monotonic() - last_report >= 15:
                            print(f'{archive.name}: {offset / 1000000000.0:.2f}/{size / 1000000000.0:.2f} GB', flush=True)
                            last_report = time.monotonic()
            if offset != size:
                raise OSError(f'Incomplete download: {offset}/{size} bytes')
            break
        except (OSError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f'Download failed; partial data retained at {partial}. Rerun to resume.') from error
            print(f'Download interrupted ({type(error).__name__}); resuming...', flush=True)
            time.sleep(2)
    if _sha256(partial) != digest:
        raise ValueError(f'{partial}: SHA256 mismatch. Remove it and retry.')
    partial.replace(archive)

def prepare_so2sat(root='./data/So2Sat', splits=('train', 'test'), mode='fusion'):
    input_channels(mode)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        filename, size, digest, n = FILES[split]
        path = root / filename
        if path.exists():
            _validate_h5(path, mode)
            continue
        with _prepare_lock(root):
            if path.exists():
                _validate_h5(path, mode)
                continue
            archive = root / (filename + '.gz')
            partial = root / (filename + '.gz.part')
            remaining = max(0, size - (archive.stat().st_size if archive.exists() else partial.stat().st_size if partial.exists() else 0))
            unpacked = n * (32 * 32 * 18 + 17) * 8 + 1024 ** 3
            if shutil.disk_usage(root).free < remaining + unpacked:
                raise OSError(f'Not enough disk space in {root}; need approximately {(remaining + unpacked) / 1024 ** 3:.1f} GiB free for {filename}.')
            _download_archive(f'{BASE_URL}/{filename}.gz', archive, size, digest)
            temporary = root / (filename + '.extracting')
            print(f'Extracting {archive.name} (keeping compressed archive)...', flush=True)
            try:
                with gzip.open(archive, 'rb') as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 ** 2)
                _validate_h5(temporary, mode)
                temporary.replace(path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            print(f'Ready: {path}', flush=True)
    return root

class So2Sat(Dataset):
    """Return (float32 CHW, class ID); fusion channels are SAR then optical.

    SAR uses sign(x)*log1p(abs(x)), including signed complex/covariance bands.
    Optical retains the published reflectance units. This fixed transform fits
    no statistics on test data. Concatenate BEFORE augmentation for alignment.
    """

    def __init__(self, root, split='train', transform=None, download=False, mode='fusion'):
        input_channels(mode)
        self.mode = mode
        if split not in FILES:
            raise ValueError(f'Unknown So2Sat split: {split}')
        self.path = str(Path(root).resolve() / FILES[split][0])
        self.transform = transform
        if download:
            prepare_so2sat(root, (split,), mode=mode)
        if not Path(self.path).exists():
            raise FileNotFoundError(f'{self.path} not found. Run python -m data.so2sat first.')
        n = _validate_h5(self.path, mode)
        self.targets = np.empty(n, dtype=np.int64)
        with h5py.File(self.path, 'r') as file:
            for start in range(0, n, 8192):
                labels = file['label'][start:start + 8192]
                if not np.all((labels == 0) | (labels == 1)) or not np.all(labels.sum(1) == 1):
                    raise ValueError(f'{self.path}: labels must be one-hot vectors of length 17.')
                self.targets[start:start + len(labels)] = labels.argmax(1)
        self._file = None
        self._pid = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            self.close()
            self._file = h5py.File(self.path, 'r')
            self._pid = pid
        keys = ('sen1', 'sen2') if self.mode == 'fusion' else ('sen1',) if self.mode == 'sar' else ('sen2',)
        modalities = []
        for key in keys:
            array = np.asarray(self._file[key][index], dtype=np.float32)
            if not np.isfinite(array).all():
                raise ValueError(f'{self.path}: non-finite {key} values at index {index}.')
            if key == 'sen1':
                array = np.sign(array) * np.log1p(np.abs(array))
            modalities.append(torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))))
        image = torch.cat(modalities, dim=0) if len(modalities) > 1 else modalities[0]
        if self.transform is not None:
            image = self.transform(image)
        return (image, int(self.targets[index]))

    def close(self):
        if getattr(self, '_file', None) is not None:
            self._file.close()
            self._file = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_file'], state['_pid'] = (None, None)
        return state

    def __del__(self):
        self.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download/verify/extract official So2Sat LCZ42.')
    parser.add_argument('--root', default='./data/So2Sat', help='Directory containing training.h5 and testing.h5')
    parser.add_argument('--include-validation', action='store_true', help='Also download the separate official validation set')
    parser.add_argument('--mode', choices=tuple(MODE_CHANNELS), default='fusion', help='Required modalities when validating files')
    options = parser.parse_args()
    splits = ('train', 'test', 'validation') if options.include_validation else ('train', 'test')
    prepared = prepare_so2sat(options.root, splits, mode=options.mode)
    for split in splits:
        filename = FILES[split][0]
        print(f'{filename}: {_validate_h5(prepared / filename, options.mode)} samples; {options.mode}, {input_channels(options.mode)} channels, 17 classes.')
