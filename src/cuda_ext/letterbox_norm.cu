// letterbox + BGR->RGB + normalize + HWC->CHW in one pass
#include <c10/cuda/CUDAStream.h>

__global__ void letterbox_kernel(const uint8_t* src, float* dst, int h, int w,
                                 int size, int nh, int nw) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= size || y >= size) return;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float stdv[3] = {0.229f, 0.224f, 0.225f};
  const int rx = x - (size - nw) / 2, ry = y - (size - nh) / 2;
  const bool inside = rx >= 0 && ry >= 0 && rx < nw && ry < nh;
  const float sx = fmaxf((rx + 0.5f) * w / nw - 0.5f, 0.0f);
  const float sy = fmaxf((ry + 0.5f) * h / nh - 0.5f, 0.0f);
  const int x0 = min((int)sx, w - 1), y0 = min((int)sy, h - 1);
  const int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
  const float fx = sx - x0, fy = sy - y0;
  for (int c = 0; c < 3; ++c) {
    float v = 114.0f / 255.0f;
    if (inside) {
      const int s = 2 - c;  // BGR -> RGB
      const float top = src[(y0 * w + x0) * 3 + s] * (1 - fx) + src[(y0 * w + x1) * 3 + s] * fx;
      const float bot = src[(y1 * w + x0) * 3 + s] * (1 - fx) + src[(y1 * w + x1) * 3 + s] * fx;
      v = (top * (1 - fy) + bot * fy) / 255.0f;
    }
    dst[(c * size + y) * size + x] = (v - mean[c]) / stdv[c];
  }
}

torch::Tensor letterbox(torch::Tensor img, int size, int nh, int nw) {
  TORCH_CHECK(img.is_cuda() && img.scalar_type() == torch::kUInt8, "need a CUDA uint8 tensor");
  TORCH_CHECK(img.dim() == 3 && img.size(2) == 3, "need HxWx3");
  TORCH_CHECK(size > 0 && nh > 0 && nw > 0 && nh <= size && nw <= size, "bad sizes");
  img = img.contiguous();
  auto out = torch::empty({3, size, size}, img.options().dtype(torch::kFloat32));
  const dim3 block(32, 8), grid((size + 31) / 32, (size + 7) / 8);
  letterbox_kernel<<<grid, block, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      img.data_ptr<uint8_t>(), out.data_ptr<float>(), img.size(0), img.size(1), size, nh, nw);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  return out;
}
