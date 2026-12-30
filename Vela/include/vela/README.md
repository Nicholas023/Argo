# 原生 C++ 接入

见 [attention.hpp](attention.hpp)。`AttentionPlan` 绑定创建时的 CUDA 设备。复用计划和内存，调用方负责检查流上的异步错误。

```cpp
#include <vela/attention.hpp>

// Device pointers and a CUDA stream are supplied by the caller.
vela::AttentionPlan plan({3, 8192, 12, 4, 64});
const auto bytes = plan.workspace_bytes();  // allocate scratch once before use
plan.forward({q, k, v, o, lse, nullptr, 0, stream});
plan.backward({q, k, v, o, lse, dO, dQ, dK, dV, scratch, bytes, stream});
```

- B 为 1 至 `min(65535, floor(INT_MAX / (T × H × 64)))`，由[共享限制](limits.hpp)检查 CUDA 网格和元素偏移。T 为 1 至 8192，查询头 H 为 1 至 12，KV 头数必须为 H 的正因数，D 固定为 64。仅支持确定性、完整因果注意力，缩放为 1/8，无 dropout。
- Q、O、dO、dQ 为连续 BF16 `[B,T,H,64]`，K、V、dK、dV 为连续 BF16 `[B,T,KV,64]`，起始地址按 16 字节对齐。`query_stride`、`kv_stride` 只接受零或各自的连续词元步幅（元素数）。不支持任意视图或交错 QKV。
- 行 LSE 为自然对数，连续 FP32 `[B,T,H]`。前向不需要额外工作区。反向需另提供 `4*B*T*H` 字节、按 float 对齐的行内积工作区。
- 调用方保证容量、设备和地址不重叠，保留输入、O 与 LSE 直到反向完成。不同流并发时不得复用仍在写入的缓冲区。参数错误抛出异常，内核提交不等待 GPU 完成。

## 与 Argo 的边界

Windows 已验证 `build.cmd` 路径。另提供 CMake 3.24+ 目标 `Vela::vela`，尚未在本机验证 CMake 构建。示例（假设 Argo 与 Vela 同级）：

```cmake
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../Vela" "${CMAKE_CURRENT_BINARY_DIR}/Vela")
target_link_libraries(wish PRIVATE Vela::vela)
```

Argo 原生解码器已用连续 Q、K、V 接入，仍需满足训练端的前馈索引和内存预算。旧字节模型沿用自己的注意力路径。
