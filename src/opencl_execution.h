#pragma once

#include "opencl_runtime_internal.h"

#include <plamatrix/backend/v1/opencl_execution.h>

#include <type_traits>
#include <string>

namespace plapoint
{
namespace opencl
{
namespace detail
{

/// Bound serial work assigned to one OpenCL work-item to avoid driver watchdog resets.
inline constexpr int maximumSequentialReductionItems = 262144;

using ::plamatrix::backend::v1::opencl::byteSize;
using ::plamatrix::backend::v1::opencl::CommandQueue;
using ::plamatrix::backend::v1::opencl::CompiledKernel;
using ::plamatrix::backend::v1::opencl::DeviceBuffer;
using ::plamatrix::backend::v1::opencl::inOutVector;
using ::plamatrix::backend::v1::opencl::inputVector;
using ::plamatrix::backend::v1::opencl::kernelArg;
using ::plamatrix::backend::v1::opencl::kernelBufferArg;
using ::plamatrix::backend::v1::opencl::readVector;
using ::plamatrix::backend::v1::opencl::requireFp64;

template <typename Scalar>
std::string realBuildOptions()
{
    return std::is_same_v<Scalar, double> ? "-DPLAPOINT_REAL_DOUBLE=1" : "";
}

} // namespace detail
} // namespace opencl
} // namespace plapoint
