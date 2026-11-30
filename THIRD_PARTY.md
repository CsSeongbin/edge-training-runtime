# Third-party notices

| Component | Location | License |
|---|---|---|
| nlohmann/json 3.12.0 | `src/training_workload/benchmark/json.hpp` | [MIT](licenses/nlohmann-json-MIT.txt) |
| Khronos OpenCL headers | `src/training_workload/native/third_party/opencl/CL/` | [Apache-2.0](licenses/Apache-2.0.txt) |

Android execution uses the platform loader and any device-specific OpenCL and QNN libraries specified by the backend configuration. Device libraries are supplied by the device or its SDK.
