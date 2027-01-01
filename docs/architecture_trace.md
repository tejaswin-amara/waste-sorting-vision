# Request trace (CO1)
`Client -> FastAPI -> decode -> FCOS detector -> box filter -> ConvNeXt classifier -> router -> JSON`

| Stage | Tensor | Device | Median ms | Share |
|---|---|---|---|---|
| decode | HxWx3 uint8 | CPU | 31.9 | 0% |
| detect | 3xhxw float32, long side <= 2000 | CPU | 8924.6 | 97% |
| filter | N x 4 boxes | CPU | 0.8 | 0% |
| classify | N x 3 x 224 x 224, float32 | CPU | 246.6 | 3% |

Measured on a Colab CPU over 8 TACO photos. Network and JSON
time are not included. Triton and TensorRT are not built yet, so they are not in this trace.
