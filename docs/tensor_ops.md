# Tensor operations (CO5)
Code: `src/wastesort/tensor_ops.py`. Tests: `tests/test_tensor_ops.py`.

| IoU of 10,000 box pairs (CPU) | Time |
|---|---|
| Python loop | 1604.4 ms |
| Broadcasting | 0.86 ms |

- `transpose` only changes strides, so `view` fails and `reshape` has to copy.
- An in-place `add_` after `exp` breaks the backward pass.
- `(4, 1) - (4,)` silently gives `(4, 4)`, so shapes are checked first.
