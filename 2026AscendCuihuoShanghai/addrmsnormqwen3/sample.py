import argparse
import os
from pathlib import Path

import numpy as np
import reference
from ml_dtypes import bfloat16


ROOT = Path(__file__).resolve().parent


def get_shape():
    env = os.environ.get('KERNEL_SHAPE')
    if env:
        return [int(x) for x in env.split(',')]
    return [1, 1]


def generate(directory):
    rng = np.random.default_rng(42)
    shape = get_shape()
    cols = shape[-1]
    rows = int(np.prod(shape[:-1]))
    for name in ('input', 'output', 'golden'):
        (directory / name).mkdir(parents=True, exist_ok=True)
    for name in ('y.bin', 'rstd.bin', 'x.bin'):
        (directory / 'output' / name).unlink(missing_ok=True)
        (directory / 'golden' / name).unlink(missing_ok=True)
    x0 = rng.uniform(-2.0, 2.0, shape).astype(np.dtype(bfloat16))
    (directory / 'input' / 'x1.bin').write_bytes(x0.tobytes())
    x1 = rng.uniform(-2.0, 2.0, shape).astype(np.dtype(bfloat16))
    (directory / 'input' / 'x2.bin').write_bytes(x1.tobytes())
    x2 = rng.uniform(0.5, 1.5, [cols]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'gamma.bin').write_bytes(x2.tobytes())
    y, rstd, x = reference.impl(x0, x1, x2, **{'epsilon': 1e-06})
    values = [np.asarray(y).reshape(-1), np.asarray(rstd).reshape(rows), np.asarray(x).reshape(-1)]
    dtypes = [np.dtype(bfloat16), np.dtype('float32'), np.dtype(bfloat16)]
    for name, array, dtype in zip(('y.bin', 'rstd.bin', 'x.bin'), values, dtypes):
        (directory / 'golden' / name).write_bytes(np.asarray(array, dtype=dtype).tobytes())
    print('Sample data generated.')


def verify(directory):
    passed = True
    shape = get_shape()
    cols = shape[-1]
    rows = int(np.prod(shape[:-1]))
    specs = [
        ('y.bin', np.dtype(bfloat16), rows * cols * 2, 0.0156, 0.0156, 0.01),
        ('rstd.bin', np.dtype('float32'), rows * 4, 1.53e-05, 0.000977, 0.01),
        ('x.bin', np.dtype(bfloat16), rows * cols * 2, 0.0156, 0.0156, 0.01),
    ]
    for name, dtype, size, rtol, atol, tol in specs:
        try:
            raw = (directory / 'output' / name).read_bytes()
            golden = (directory / 'golden' / name).read_bytes()
            if len(raw) != size or len(golden) != size:
                raise ValueError('exact byte size mismatch')
            a, b = [np.frombuffer(v, dtype=dtype) for v in (raw, golden)]
            close = np.isclose(a.astype(np.float64), b.astype(np.float64), rtol=rtol, atol=atol, equal_nan=True)
            bad = int(np.count_nonzero(~close))
            ok = bad <= tol * a.size
            print(('PASS' if ok else 'Wrong Answer') + ': ' + name + f', mismatched={bad}/{a.size}')
            passed &= ok
        except (OSError, ValueError) as error:
            print('VERIFY ERROR: ' + name + ': ' + str(error))
            passed = False
    print('PASSED' if passed else 'FAILED')
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('generate', 'verify'))
    parser.add_argument('--directory', type=Path, default=ROOT / 'build-npu')
    args = parser.parse_args()
    try:
        if args.action == 'generate':
            generate(args.directory)
        else:
            raise SystemExit(verify(args.directory))
    except Exception as error:
        print('SAMPLE ERROR: ' + str(error))
        raise SystemExit(2)
