#include <iostream>
#include <math.h>
#include <limits>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/bfloat16.h"
#include "cutlass/util/command_line.h"
#include "cutlass/util/distribution.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/tensor_view_io.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "cutlass/util/reference/device/tensor_fill.h"
#include "helper.h"
using namespace cute;
using ElementA = cutlass::bfloat16_t;
using ElementB = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
using ElementC = cutlass::bfloat16_t;
using ElementD = cutlass::bfloat16_t;
using LayoutC = cutlass::layout::ColumnMajor;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
using ElementAccumulator = float;
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using MmaTileShape_MNK = Shape<_256,_128,_64>;
using ClusterShape_MNK = Shape<_2,_2,_1>;
using FusionOp = cutlass::epilogue::fusion::PerColResAddPerColBiasEltAct<
  cutlass::epilogue::thread::Sigmoid,
  ElementD,
  ElementAccumulator,
  ElementD,
  ElementC,
  ElementAccumulator>;
using Tile_128_64_128 = Shape<_128,_64,_128>;
using Tile_128_256_128 = Shape<_128,_256,_128>;
using Tile_128_128_256 = Shape<_128,_128,_256>;
using Tile_128_256_256 = Shape<_128,_256,_256>;
using Tile_64_256_128 = Shape<_64,_256,_128>;
using Tile_64_128_128 = Shape<_64,_128,_128>;
using Tile_64_128_256 = Shape<_64,_128,_256>;
using Cluster_1x1x1 = Shape<_1,_1,_1>;
using Cluster_1x2x1 = Shape<_1,_2,_1>;
using Cluster_2x1x1 = Shape<_2,_1,_1>;
using Cluster_2x2x1 = Shape<_2,_2,_1>;
using Cluster_1x4x1 = Shape<_1,_4,_1>;
template <typename MShape, typename CShape, typename LayoutC_>
struct BuildGemm {
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    MShape,
    CShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementAccumulator,
    ElementC,
    LayoutC_,
    AlignmentC,
    ElementD,
    LayoutC_,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    FusionOp>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    MShape, CShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

__global__ void col_bias_to_matrix(ElementC* C, const ElementD* bias, int m, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = m * n;
  for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
    int col = i / m;
    C[i] = ElementC(bias[col]);
  }
}

uint64_t seed;
cutlass::DeviceAllocation<ElementA> block_A;
cutlass::DeviceAllocation<ElementB> block_B;
cutlass::DeviceAllocation<ElementC> block_C;
cutlass::DeviceAllocation<ElementD> block_D;
cutlass::DeviceAllocation<ElementD> block_bias;
cutlass::DeviceAllocation<ElementD> block_bias0;
double last_runtime_ms = std::numeric_limits<double>::infinity();

struct Options {
  bool help;
  float alpha, beta;
  int iterations;
  int m, n, k;
  int swizzle;
  Options(): help(false), m(1), n(256), k(7168), alpha(1.f), beta(0.f), iterations(10), swizzle(0) {}
  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);
    if (cmd.check_cmd_line_flag("help")) { help = true; return; }
    cmd.get_cmd_line_argument("m", m);
    cmd.get_cmd_line_argument("n", n);
    cmd.get_cmd_line_argument("k", k);
    cmd.get_cmd_line_argument("alpha", alpha, 1.f);
    cmd.get_cmd_line_argument("beta", beta, 0.f);
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_argument("swizzle", swizzle);
  }
  std::ostream & print_usage(std::ostream &out) const {
    out << "70_blackwell_bf16_gemm_bias_sigmoid\n\n";
    return out;
  }
  double gflops(double runtime_s) const {
    uint64_t flop = uint64_t(2) * m * n * k;
    double gflop = double(flop) / double(1.0e9);
    return gflop / runtime_s;
  }
};
template <typename T>
__global__ void fill_kernel(T* ptr, size_t size, uint64_t seed) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t x = (seed ^ (idx + 1)) | 1ull;
  for (size_t i = idx; i < size; i += size_t(blockDim.x) * gridDim.x) {
    x = x * 2862933555777941757ull + 3037000493ull;
    float v = float((x >> 33) & 1023) / 512.f - 1.f;
    ptr[i] = T(v);
  }
}

template <class Element>
bool initialize_block(cutlass::DeviceAllocation<Element>& block, uint64_t seed_v=2023) {
  size_t n = block.size();
  int threads = 256;
  int blocks = int((n + threads - 1) / threads);
  blocks = blocks > 0 ? blocks : 1;
  fill_kernel<Element><<<blocks, threads>>>(block.get(), n, seed_v);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  return true;
}
void initialize(const Options &options) {
  block_A.reset(options.m * options.k);
  block_B.reset(options.k * options.n);
  block_C.reset(options.m * options.n);
  block_D.reset(options.m * options.n);
  block_bias.reset(options.n);
  block_bias0.reset(options.n);
  initialize_block(block_A, seed + 2023);
  initialize_block(block_B, seed + 2022);
  initialize_block(block_bias, seed + 2020);
  CUDA_CHECK(cudaMemset(block_bias0.get(), 0, options.n * sizeof(ElementD)));

}
template <typename GemmT>
typename GemmT::Arguments args_from_options(const Options &options) {
  using CollectiveEpilogueT = typename GemmT::GemmKernel::CollectiveEpilogue;
  using FusionCallbacksT = typename CollectiveEpilogueT::FusionCallbacks;
  using EpilogueArgsT = typename FusionCallbacksT::Arguments;
  EpilogueArgsT epi{};
  epi.alpha = ElementAccumulator(1.f);
  epi.beta = ElementAccumulator(0.f);
  epi.bias_ptr = block_bias.get();
  using StrideAT = typename GemmT::GemmKernel::StrideA;
  using StrideBT = typename GemmT::GemmKernel::StrideB;
  using StrideCT = typename GemmT::GemmKernel::StrideC;
  using StrideDT = typename GemmT::GemmKernel::StrideD;
  auto stride_A_T = cutlass::make_cute_packed_stride(StrideAT{}, {options.m, options.k, 1});
  auto stride_B_T = cutlass::make_cute_packed_stride(StrideBT{}, {options.n, options.k, 1});
  auto stride_C_T = cutlass::make_cute_packed_stride(StrideCT{}, {options.m, options.n, 1});
  auto stride_D_T = cutlass::make_cute_packed_stride(StrideDT{}, {options.m, options.n, 1});
  typename GemmT::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {options.m, options.n, options.k, 1},
    {block_A.get(), stride_A_T, block_B.get(), stride_B_T},
    {epi, block_C.get(), stride_C_T, block_D.get(), stride_D_T}
  };
  arguments.scheduler.max_swizzle_size = options.swizzle;
  return arguments;
}

template <typename GemmT>
int run(Options &options) {
  initialize(options);
  GemmT gemm;
  auto arguments = args_from_options<GemmT>(options);
  size_t workspace_size = GemmT::get_workspace_size(arguments);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);
  auto status = gemm.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    last_runtime_ms = std::numeric_limits<double>::infinity();
    return 0;
  }
  CUTLASS_CHECK(gemm.initialize(arguments, workspace.get()));
  CUTLASS_CHECK(gemm.run());
  if (options.iterations > 0) {
    GpuTimer timer; timer.start();
    for (int iter = 0; iter < options.iterations; ++iter) {
      CUTLASS_CHECK(gemm.run());
    }
    timer.stop();
    float elapsed_ms = timer.elapsed_millis();
    double avg_runtime_ms = double(elapsed_ms) / double(options.iterations);
    last_runtime_ms = avg_runtime_ms;
  } else {
    last_runtime_ms = std::numeric_limits<double>::infinity();
  }
  return 0;
}

template <typename MShape, typename CShape>
int run_one(Options &options) {
  return run<typename BuildGemm<MShape, CShape, LayoutC>::Gemm>(options);
}

using RunnerFn = int(*)(Options&);

constexpr int CONFIG_COUNT = 13;
static RunnerFn configs[CONFIG_COUNT] = {
  &run_one<Tile_64_256_128,   Cluster_1x1x1>,
  &run_one<Tile_64_256_128,   Cluster_1x2x1>,
  &run_one<Tile_64_256_128,   Cluster_2x1x1>,
  &run_one<Tile_128_64_128,   Cluster_1x1x1>,
  &run_one<Tile_128_64_128,   Cluster_1x2x1>,
  &run_one<Tile_128_64_128,   Cluster_2x1x1>,
  &run_one<Tile_128_64_128,   Cluster_2x2x1>,
  &run_one<Tile_128_256_128,  Cluster_2x1x1>,
  &run_one<Tile_128_256_128,  Cluster_2x2x1>,
  &run_one<Tile_128_128_256,  Cluster_2x1x1>,
  &run_one<Tile_128_128_256,  Cluster_2x2x1>,
  &run_one<Tile_64_128_256,   Cluster_2x2x1>,
  &run_one<Tile_64_128_128,   Cluster_2x2x1>,
};
static const char* config_names[CONFIG_COUNT] = {
  "CTA(64,256,128) x CL(1,1,1)",
  "CTA(64,256,128) x CL(1,2,1)",
  "CTA(64,256,128) x CL(2,1,1)",
  "CTA(128,64,128) x CL(1,1,1)",
  "CTA(128,64,128) x CL(1,2,1)",
  "CTA(128,64,128) x CL(2,1,1)",
  "CTA(128,64,128) x CL(2,2,1)",
  "CTA(128,256,128) x CL(2,1,1)",
  "CTA(128,256,128) x CL(2,2,1)",
  "CTA(128,128,256) x CL(2,1,1)",
  "CTA(128,128,256) x CL(2,2,1)",
  "CTA(64,128,256) x CL(2,2,1)",
  "CTA(64,128,128) x CL(2,2,1)",
};

int main(int argc, char const **args) {
  if (__CUDACC_VER_MAJOR__ < 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 8)) { return 0; }
  cudaDeviceProp props; int current_device_id; CUDA_CHECK(cudaGetDevice(&current_device_id)); CUDA_CHECK(cudaGetDeviceProperties(&props, current_device_id));
  if (props.major != 10 || props.minor != 0) { return 0; }
  Options options; options.parse(argc, args); if (options.help) { options.print_usage(std::cout) << std::endl; return 0; }
  int m_values[] = {1,2,4,8,16,32,64,128,256,512,1024};
  int m_count = int(sizeof(m_values)/sizeof(m_values[0]));
  for (int mi = 0; mi < m_count; ++mi) {
    options.m = m_values[mi];
    double best_ms = std::numeric_limits<double>::infinity();
    int best_idx = -1;
    for (int i = 0; i < CONFIG_COUNT; ++i) {
      configs[i](options);
      if (last_runtime_ms < best_ms) {
        best_ms = last_runtime_ms;
        best_idx = i;
      }
    }
    if (best_idx >= 0) {
      std::cout << options.m << "x" << options.n << "x" << options.k << " " << config_names[best_idx] << " " << std::fixed << std::setprecision(3) << best_ms << " ms" << std::endl;
    }
  }
  return 0;
}
