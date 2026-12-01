// Explicit template instantiations for common types
// This reduces compilation time for downstream users

#include <plapoint/core/point_cloud.h>
#include <plapoint/search/kdtree.h>
#include <plapoint/filters/filter.h>
#include <plapoint/filters/voxel_grid.h>
#include <plapoint/filters/statistical_outlier_removal.h>
#include <plapoint/filters/radius_outlier_removal.h>
#include <plapoint/filters/uniform_downsample.h>
#include <plapoint/features/normal_estimation.h>
#include <plapoint/features/normal_refinement.h>
#include <plapoint/registration/icp.h>
#include <plapoint/core/processing_policy.h>
#include <plapoint/opencl/opencl_runtime.h>
#ifdef PLAPOINT_WITH_CUDA
#include <plapoint/gpu/cuda_check.h>
#endif
#include <plamatrix/backend/v1/device.h>

namespace plapoint {

bool isProcessingDeviceAvailable(ProcessingDevice device) noexcept
{
    switch (device)
    {
    case ProcessingDevice::CPU:
    case ProcessingDevice::Auto:
        return true;
    case ProcessingDevice::CUDA:
#ifdef PLAPOINT_WITH_CUDA
        return gpu::hasUsableCudaDevice();
#else
        return false;
#endif
    case ProcessingDevice::OpenCL:
#ifdef PLAPOINT_WITH_OPENCL
        return opencl::hasUsableOpenClDevice();
#else
        return false;
#endif
    }
    return false;
}

// PointCloud
template class plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU>;
template class plapoint::internal::DeviceCloud<double, plamatrix::backend::v1::Device::CPU>;

// KdTree
template class search::internal::DeviceKdTree<float, plamatrix::backend::v1::Device::CPU>;
template class search::internal::DeviceKdTree<double, plamatrix::backend::v1::Device::CPU>;

// Filters
template class Filter<float,  plamatrix::backend::v1::Device::CPU>;
template class Filter<double, plamatrix::backend::v1::Device::CPU>;

template class VoxelGrid<float,  plamatrix::backend::v1::Device::CPU>;
template class VoxelGrid<double, plamatrix::backend::v1::Device::CPU>;

template class StatisticalOutlierRemoval<float,  plamatrix::backend::v1::Device::CPU>;
template class StatisticalOutlierRemoval<double, plamatrix::backend::v1::Device::CPU>;

template class RadiusOutlierRemoval<float,  plamatrix::backend::v1::Device::CPU>;
template class RadiusOutlierRemoval<double, plamatrix::backend::v1::Device::CPU>;

template class UniformDownsample<float,  plamatrix::backend::v1::Device::CPU>;
template class UniformDownsample<double, plamatrix::backend::v1::Device::CPU>;

// Features
template class MatrixNormalEstimation<float,  plamatrix::backend::v1::Device::CPU>;
template class MatrixNormalEstimation<double, plamatrix::backend::v1::Device::CPU>;

template class NormalRefinement<float,  plamatrix::backend::v1::Device::CPU>;
template class NormalRefinement<double, plamatrix::backend::v1::Device::CPU>;

// Registration
template class MatrixIterativeClosestPoint<float,  plamatrix::backend::v1::Device::CPU>;
template class MatrixIterativeClosestPoint<double, plamatrix::backend::v1::Device::CPU>;

} // namespace plapoint
