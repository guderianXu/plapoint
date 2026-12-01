#pragma once

#ifdef PLAPOINT_WITH_CUDA

#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>

#include <plamatrix/backend/v1/resident_matrix.h>
#include <plamatrix/backend/v1/small_matrix.h>
#include <plamatrix/backend/v1/device.h>
#include <plamatrix/backend/v1/execution.h>

#include <plapoint/core/point_cloud.h>
#include <plapoint/gpu/spatial_index.h>

namespace plapoint
{
namespace gpu
{

template <typename Scalar>
class NormalEstimationGpuWorkspace
{
public:
    NormalEstimationGpuWorkspace() = default;
    NormalEstimationGpuWorkspace(const NormalEstimationGpuWorkspace&) = delete;
    NormalEstimationGpuWorkspace& operator=(const NormalEstimationGpuWorkspace&) = delete;
    NormalEstimationGpuWorkspace(NormalEstimationGpuWorkspace&&) noexcept = default;
    NormalEstimationGpuWorkspace& operator=(NormalEstimationGpuWorkspace&&) = default;

    /// Consume device-side eigensolver status after synchronizing the owning stream.
    void checkStatus()
    {
        _eigenWorkspace.checkStatus("estimateNormalsAsync");
    }

    /// Release stream reuse ownership after synchronizing and checking status.
    void resetStream()
    {
        _eigenWorkspace.reserveBytes(_eigenWorkspace.capacityBytes());
        _queryWorkspace = GpuSpatialQueryWorkspace<Scalar>();
    }

private:
    template <typename OtherScalar>
    friend void estimateNormalsAsync(
        const plapoint::internal::DeviceCloud<OtherScalar, plamatrix::backend::v1::Device::GPU>&,
        const GpuSpatialIndex<OtherScalar>&,
        int,
        plamatrix::backend::v1::ResidentMatrix<OtherScalar>&,
        NormalEstimationGpuWorkspace<OtherScalar>&,
        cudaStream_t);

    void resize(plamatrix::Index rows, const std::shared_ptr<plamatrix::backend::v1::ExecutionContext>& context)
    {
        if (!context)
        {
            throw std::invalid_argument("NormalEstimationGpuWorkspace requires a cloud execution context");
        }
        if (_context && _context != context)
        {
            _eigenWorkspace.reserveBytes(_eigenWorkspace.capacityBytes());
            _queryWorkspace = GpuSpatialQueryWorkspace<Scalar>();
            _covariances.reset();
            _eigenvalues.reset();
            _eigenvectors.reset();
        }
        _context = context;
        if (_covariances && _covariances->rows() == rows)
        {
            return;
        }
        _covariances = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(rows, 6, *context);
        _eigenvalues = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(rows, 3, *context);
        _eigenvectors = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(rows, 9, *context);
    }

    void bindStream(cudaStream_t stream)
    {
        if (_eigenWorkspace.capacityBytes() == 0)
        {
            _eigenWorkspace.reserveBytes(2 * sizeof(plamatrix::Index));
        }
        _eigenWorkspace.reserveBytesAsync(_eigenWorkspace.capacityBytes(), stream);
    }

    GpuSpatialQueryWorkspace<Scalar> _queryWorkspace;
    std::shared_ptr<plamatrix::backend::v1::ExecutionContext> _context;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _covariances;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _eigenvalues;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _eigenvectors;
    plamatrix::backend::v1::SymmetricEigh3x3Workspace _eigenWorkspace;
};

/// Enqueue indexed KNN normal estimation without staging point or neighbor vectors on the host.
/// The index must match the cloud. Synchronize stream and call workspace.checkStatus().
template <typename Scalar>
void estimateNormalsAsync(
    const plapoint::internal::DeviceCloud<Scalar, plamatrix::backend::v1::Device::GPU>& cloud,
    const GpuSpatialIndex<Scalar>& index,
    int k,
    plamatrix::backend::v1::ResidentMatrix<Scalar>& normals,
    NormalEstimationGpuWorkspace<Scalar>& workspace,
    cudaStream_t stream);

} // namespace gpu
} // namespace plapoint

#endif
