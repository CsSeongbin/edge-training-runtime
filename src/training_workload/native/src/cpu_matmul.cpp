#include "cpu_matmul.hpp"
#include <cstring>

namespace mobile_ft {
namespace {
char *address(View &view, Bytes index) {
  return static_cast<char *>(view.allocation->data) + view.base + view.tensor.offset + index * 2;
}

float load(View &view, Bytes index) {
  _Float16 value;
  std::memcpy(&value, address(view, index), sizeof(value));
  return static_cast<float>(value);
}

void store(View &view, Bytes index, float value) {
  const auto half = static_cast<_Float16>(value);
  std::memcpy(address(view, index), &half, sizeof(half));
}
}

void cpu_mm_fp16(View &a, View &b, View &out) {
  const auto rank = a.tensor.shape.size();
  const auto rows = a.tensor.shape[rank - 2];
  const auto cols = b.tensor.shape.back();
  const auto reduction = a.tensor.shape.back();
  const auto batches = rank == 3 ? a.tensor.shape[0] : 1;
  const auto position = [rank](const View &view, Bytes batch, Bytes row, Bytes col) {
    const auto &stride = view.tensor.strides;
    return (rank == 3 ? batch * stride[0] : 0) +
           row * stride[rank - 2] + col * stride[rank - 1];
  };
  for (Bytes batch = 0; batch < batches; ++batch) {
    for (Bytes row = 0; row < rows; ++row) {
      for (Bytes col = 0; col < cols; ++col) {
        float sum = 0;
        for (Bytes k = 0; k < reduction; ++k)
          sum += load(a, position(a, batch, row, k)) * load(b, position(b, batch, k, col));
        store(out, position(out, batch, row, col), sum);
      }
    }
  }
}

void cpu_mm_packed_fp16(View &a, View &b, View &out) {
  const auto rows = a.tensor.shape[0];
  const auto cols = out.tensor.shape[1];
  const auto reduction = a.tensor.shape[1];
  const auto blocks = align_up(reduction, 32) / 32;
  for (Bytes row = 0; row < rows; ++row) {
    for (Bytes col = 0; col < cols; ++col) {
      float sum = 0;
      for (Bytes k = 0; k < reduction; ++k) {
        const auto offset = ((col / 32) * blocks + k / 32) * 1024 +
                            (k % 32 / 2) * 64 + 2 * (col % 32) + k % 2;
        sum += load(a, row * reduction + k) * load(b, offset);
      }
      store(out, row * cols + col, sum);
    }
  }
}
}
