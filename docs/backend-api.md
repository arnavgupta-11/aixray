# Backend API

A backend executes a validated workload. AIXRay ships one backend, `cpu`,
the reference implementation. Further backends (a mock backend with failure
injection, then a real accelerator) implement the same interface.

Header: [`include/aixray/backend.hpp`](../include/aixray/backend.hpp).

## Responsibilities

```text
            aixray run / run_workload()
                       |
  manifest validation  |  load_manifest()              AXR-0xx..2xx
  operation contracts  |  validate_contracts()         AXR-3xx
  capability check     |  check_backend_support()      AXR-402..405, 407, 409
                       |
  allocate HostTensors, generate graph inputs from the seed
                       |
             Backend::execute()  ---------------------  AXR-406 on failure
                       |
  output health check (NaN / Inf)                      AXR-408
```

The engine does everything except the computation. A backend only has to:

1. Describe what it supports (`BackendCapabilities`).
2. Execute the operations in `workload.execution_order`, writing results into
   the provided tensors.

## Capabilities

```cpp
struct BackendCapabilities {
  std::string name;          // used with --backend and in requirements.backends
  std::string kind;          // "reference", "mock" or "accelerator"
  std::string description;
  std::vector<std::pair<OpType, std::vector<DType>>> operations;
  bool strided_tensors;      // false: every tensor must be row-major contiguous
  std::size_t max_rank;
  std::int64_t max_tensor_bytes;  // 0 = no limit
  std::int64_t max_total_bytes;   // 0 = no limit
  bool deterministic;        // same inputs -> bit-identical outputs
};
```

Capabilities are checked before execution, so a backend never receives a
workload it declared it cannot run. Be accurate: an unsupported case that
slips through becomes an `AXR-406` execution failure instead of a clear
capability diagnostic.

## Execution

```cpp
virtual ExecutionStatus execute(const Workload& workload, std::vector<HostTensor>& tensors) = 0;
```

- `tensors[i]` corresponds to `workload.tensors[i]`. Graph inputs hold their
  generated values; all other tensors are zero-filled.
- Each `HostTensor` owns 64-byte-aligned host memory sized for its strides.
  Address elements through `descriptor().strides` (in elements); never assume
  a contiguous layout unless `strided_tensors` is false.
- Write every non-input tensor, including intermediates. Differential testing
  compares intermediates to localize where results diverge.
- Return `ExecutionStatus::failure(message, operation_id)` on error. Do not
  throw; the engine converts stray exceptions into `AXR-406`, but without the
  failing operation.
- A device backend copies inputs to the device, runs, and copies every tensor
  back before returning.

## Registering a backend

```cpp
BackendRegistry registry = BackendRegistry::with_builtin_backends();
registry.add("mybackend", [] { return std::make_unique<MyBackend>(); });
```

Built-in backends are added in `BackendRegistry::with_builtin_backends()`.
Loading backends from shared libraries is planned for Milestone 6 and must
not execute untrusted code without isolation.

## The CPU reference backend

- All six operations for `f32` and `f64`; any strided layout; rank ≤ 8.
- Kernels are in [`src/backend/cpu/cpu_backend.cpp`](../src/backend/cpu/cpu_backend.cpp),
  callable directly through `cpu::run_operation()`.
- Matmul, softmax and layernorm accumulate in double and round once.
- Single-threaded and deterministic. It is written for correctness, not speed.
- Limits: 2 GiB per tensor, 8 GiB in total.

Its correctness is checked against an independent NumPy implementation
(`python/tests/test_cpu_reference.py`), operation by operation, to within
four units in the last place.

## Built-in candidate and test backends

| Backend | Kind | Purpose |
|---|---|---|
| `cpu-fast` | candidate | Loops ordered for the cache (i-k-j matmul), arithmetic in the tensor dtype, one-pass layernorm variance. A realistic "optimized" implementation; it passes the examples within tolerance and fails on inputs where float accumulation or cancellation matters. |
| `mock` | mock | Runs the reference kernels, then applies a fault chosen with options (`inject`, `target`, `magnitude`, `delay_us`). Declares f32-only, contiguous-only capabilities. Not evidence of compatibility with any real device. |

## Backend options

`BackendRegistry::create(name, options)` passes a string map to the factory.
Factories throw `std::invalid_argument` for keys or values they do not accept;
the CLI reports that as `AXR-410`. `cpu` and `cpu-fast` take no options.

## Plugins

A plugin is a shared library exporting four C functions (see
[`include/aixray/plugin.hpp`](../include/aixray/plugin.hpp)):

```cpp
AIXRAY_PLUGIN_EXPORT int aixray_plugin_abi_version();            // return aixray::kPluginAbiVersion
AIXRAY_PLUGIN_EXPORT const char* aixray_plugin_name();           // backend name, e.g. "example"
AIXRAY_PLUGIN_EXPORT aixray::Backend* aixray_plugin_create(const aixray::BackendOptions*);
AIXRAY_PLUGIN_EXPORT void aixray_plugin_destroy(aixray::Backend*);
```

```bash
aixray backends --plugin=build/release/aixray_example_plugin.so
aixray compare examples/valid/matmul_relu.json --candidate=example --plugin=build/release/aixray_example_plugin.so
```

- Plugins exchange C++ objects with AIXRay, so build them against the same
  headers with the same compiler and standard library. A mismatched
  `kPluginAbiVersion` is refused (`AXR-411`).
- Plugins run in the AIXRay process with its privileges. AIXRay loads them
  only when `--plugin` names them, never automatically and never from the web
  app. Load only code you trust.
- The library stays loaded for as long as any backend it created exists.
- [`examples/plugins/example_backend.cpp`](../examples/plugins/example_backend.cpp)
  is a complete plugin (matmul, add, relu; f32; contiguous) built as
  `aixray_example_plugin.so`.

A real GPU backend fits the same interface: copy inputs to the device in
`execute()`, run the kernels in `workload.execution_order`, copy every tensor
back, and declare its dtypes, layouts and memory limits in its capabilities.
