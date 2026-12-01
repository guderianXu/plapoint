#pragma once

#include <plapoint/core/point_cloud.h>
#ifdef PLAPOINT_WITH_CUDA
#include <plapoint/gpu/cuda_check.h>
#include <plapoint/gpu/icp.h>
#endif
#include <plapoint/search/kdtree.h>
#include <plamatrix/backend/v1/resident_matrix.h>
#include <plamatrix/backend/v1/small_matrix.h>
#include <plamatrix/backend/v1/device.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace plapoint {

template <typename Scalar, plamatrix::backend::v1::Device Dev>
class MatrixIterativeClosestPoint
{
public:
    using PointCloudType = plapoint::internal::DeviceCloud<Scalar, Dev>;
    using Matrix4 = plamatrix::Matrix<Scalar, 4, 4>;

    void setInputSource(const std::shared_ptr<const PointCloudType>& cloud) { _source = cloud; }

    void setInputTarget(const std::shared_ptr<const PointCloudType>& cloud)
    {
#ifdef PLAPOINT_WITH_CUDA
        if constexpr (Dev == plamatrix::backend::v1::Device::GPU)
        {
            const bool same_target = _target == cloud;
            _target = cloud;
            if (!same_target)
            {
                invalidateGpuTargetWorkspaceCache();
            }
            return;
        }
#endif
        _target = cloud;
    }

    /// Set the maximum number of ICP iterations. Throws if n is not positive.
    void setMaxIterations(int n)
    {
        if (n <= 0)
        {
            throw std::invalid_argument("ICP: max iterations must be positive");
        }
        _max_iter = n;
    }

    /// PCL-compatible alias for setMaxIterations().
    void setMaximumIterations(int n) { setMaxIterations(n); }

    /// Return the configured maximum number of ICP iterations.
    int getMaximumIterations() const { return _max_iter; }

    /// Set convergence tolerance on the incremental transform. Throws if eps is not finite and positive.
    void setTransformationEpsilon(Scalar eps)
    {
        if (!std::isfinite(eps) || eps < Scalar(0)
            || (eps == Scalar(0) && !_squared_convergence))
        {
            throw std::invalid_argument("ICP: transformation epsilon must be positive");
        }
        _eps = eps;
    }

    /// Set an optional convergence tolerance on the incremental rotation angle in radians. Zero disables it.
    void setTransformationRotationEpsilon(Scalar eps)
    {
        if (!std::isfinite(eps) || eps < Scalar(0))
        {
            throw std::invalid_argument("ICP: rotation epsilon must be finite and non-negative");
        }
        _rotation_eps = eps;
    }

    /// Use PCL's squared-translation and rotation-cosine convergence contract.
    /// Intended for the point-type public API; legacy scalar/device callers retain their thresholds.
    void setSquaredConvergenceMode(bool enabled) { _squared_convergence = enabled; }

    /// Set an optional convergence tolerance on RMSE change between iterations. Zero disables it.
    void setEuclideanFitnessEpsilon(Scalar eps)
    {
        if (!std::isfinite(eps) || eps < Scalar(0))
        {
            throw std::invalid_argument("ICP: euclidean fitness epsilon must be finite and non-negative");
        }
        _euclidean_fitness_eps = eps;
    }

    /// Set the largest accepted source-target correspondence distance. Positive infinity disables the limit.
    void setMaxCorrespondenceDistance(Scalar distance)
    {
        if (std::isnan(distance) || distance <= Scalar(0))
        {
            throw std::invalid_argument("ICP: max correspondence distance must be positive");
        }
        _max_corr_dist = distance;
    }

    Scalar getMaxCorrespondenceDistance() const { return _max_corr_dist; }

    /// Set the minimum required inlier correspondence ratio for convergence. Throws unless score is in [0, 1].
    void setMinFitnessScore(Scalar score)
    {
        if (!std::isfinite(score) || score < Scalar(0) || score > Scalar(1))
        {
            throw std::invalid_argument("ICP: minimum fitness score must be in [0, 1]");
        }
        _min_fitness_score = score;
    }

    /// Keep only reciprocal source-target nearest-neighbor correspondences.
    void setUseReciprocalCorrespondences(bool enabled) { _use_reciprocal_correspondences = enabled; }

    bool getUseReciprocalCorrespondences() const { return _use_reciprocal_correspondences; }

    /// Keep only the closest source correspondence for each target index.
    void setUseOneToOneCorrespondences(bool enabled) { _use_one_to_one_correspondences = enabled; }

    bool getUseOneToOneCorrespondences() const { return _use_one_to_one_correspondences; }

    /// Keep the lowest-distance correspondence fraction relative to the source size. One disables trimming.
    void setTrimmedOverlapRatio(Scalar ratio)
    {
        if (!std::isfinite(ratio) || ratio <= Scalar(0) || ratio > Scalar(1))
        {
            throw std::invalid_argument("ICP: trimmed overlap ratio must be in (0, 1]");
        }
        _trimmed_overlap_ratio = ratio;
    }

    Scalar getTrimmedOverlapRatio() const { return _trimmed_overlap_ratio; }

    /// Enable or disable final post-transform fitness/RMSE recomputation. Enabled by default.
    /// Disable only for throughput paths that do not consume final metrics.
    void setComputeFinalMetrics(bool enabled) { _compute_final_metrics = enabled; }

#ifdef PLAPOINT_WITH_CUDA
    /// Enable a GPU-only fast path that treats source[i] as corresponding to target[i] when point counts match.
    /// Use only for ordered or paired clouds where same-index correspondences are part of the input contract.
    void setGpuAssumeOrderedCorrespondences(bool enabled) { _gpu_assume_ordered_correspondences = enabled; }

    /// After a full-coverage same-index GPU step, use same-index correspondences for following iterations.
    /// Enable only when the caller expects same-index correspondences to remain valid after each rigid step.
    void setGpuAssumeOrderedCorrespondencesAfterSameIndexStep(bool enabled)
    {
        _gpu_assume_ordered_correspondences_after_same_index_step = enabled;
    }

    /// Probe exact same-index matches for finite-radius first-iteration GPU alignment before nearest-neighbor search.
    /// Enable only when source[i] is expected to equal target[i] often enough to pay an extra O(N) failed probe.
    void setGpuProbeExactPointwiseOnFiniteRadius(bool enabled)
    {
        _gpu_probe_exact_pointwise_on_finite_radius = enabled;
    }

    /// Probe transformed same-index exact matches before reusing a cached target spatial grid.
    /// Enable only when transformed source[i] is expected to equal target[i] often enough to pay an extra O(N) probe.
    void setGpuProbeTransformedExactPointwiseOnCacheHit(bool enabled)
    {
        _gpu_probe_transformed_exact_pointwise_on_cache_hit = enabled;
    }

    /// Cache full-coverage same-index GPU ICP results even when residuals are nonzero.
    /// Enable only when source[i] to target[i] pairing is part of the caller's input contract.
    void setGpuCacheFullCoverageResidualResults(bool enabled)
    {
        _gpu_cache_full_coverage_residual_results = enabled;
    }

    /// Preallocate reusable GPU ICP workspaces for the current source, target, and iteration settings.
    /// This moves allocation cost out of the first align() call without building target-grid contents.
    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    reserveGpuWorkspace()
    {
        if (!_source)
        {
            throw std::runtime_error("ICP: source cloud not set");
        }
        if (!_target)
        {
            throw std::runtime_error("ICP: target cloud not set");
        }
        const int source_count = checkedInt(_source->size(), "ICP: source point count exceeds int range");
        const int target_count = checkedInt(_target->size(), "ICP: target point count exceeds int range");
        if (source_count <= 0)
        {
            throw std::invalid_argument("ICP: source cloud must not be empty");
        }
        if (target_count <= 0)
        {
            throw std::invalid_argument("ICP: target cloud must not be empty");
        }

        reserveGpuStepTransformBuffer();
        if (_max_iter > 1)
        {
            reserveGpuAccumulatedTransformBuffer();
            reserveGpuNextTransformBuffer();
        }
        reserveGpuAlignmentStepWorkspace(source_count);
        if (_max_iter > 1)
        {
            reserveGpuStatsAndStepWorkspace(_gpu_terminal_stats_workspace, source_count);
        }
        if (_compute_final_metrics)
        {
            reserveGpuResidualStatsWorkspace(_gpu_final_stats_workspace, source_count);
        }
        reserveGpuTargetSpatialGridWorkspace(target_count);
    }

    /// Build the reusable finite-radius target spatial index before the first align() call.
    /// Returns false when the configured radius or target size selects a different search path.
    /// The target must not have an outstanding legacy mutable points() alias.
    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    prepareGpuTargetSpatialIndex()
    {
        if (!_target)
        {
            throw std::runtime_error("ICP: target cloud not set");
        }
        _target->validate();
        const int target_count = checkedInt(
            _target->size(), "ICP: target point count exceeds int range");
        if (target_count <= 0)
        {
            throw std::invalid_argument("ICP: target cloud must not be empty");
        }
        if (!_target->pointCachesReusable())
        {
            throw std::runtime_error(
                "ICP: cannot prepare a reusable target index after mutable points() access; "
                "use editPoints() for bounded mutations");
        }

        const Scalar* target_points = refreshGpuTargetWorkspaceCacheForCurrentTarget();
        return gpu::detail::prepareIcpTargetSpatialGridColumnMajor(
            target_points,
            target_count,
            _max_corr_dist,
            _gpu_stats_workspace);
    }
#endif

    /// Align the source cloud to the target cloud and write the transformed source to output.
    /// Throws for missing/empty clouds, too few valid correspondences, or degenerate correspondence geometry.
    void align(PointCloudType& output)
    {
        alignImpl(&output);
    }

    /// Align with an initial source-to-target transform guess.
    void align(PointCloudType& output,
               const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& initial_guess)
    {
        alignImpl(&output, &initial_guess);
    }

    /// Align the source cloud to the target cloud without materializing an aligned output cloud.
    /// The final transformation and metrics remain available through the getter methods.
    void align()
    {
        alignImpl(nullptr);
    }

    /// Align with an initial source-to-target transform guess without materializing output.
    void align(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& initial_guess)
    {
        alignImpl(nullptr, &initial_guess);
    }

private:
    static plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>
    transformPoints(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& transform,
                    const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& points)
    {
        if (transform.rows() != 4 || transform.cols() != 4 || points.cols() != 3)
        {
            throw std::invalid_argument("ICP: transformation requires a 4x4 matrix and Nx3 points");
        }
        return (points * transform.template block<3, 3>(0, 0).transpose()).rowwise()
             + transform.template block<3, 1>(0, 3).transpose();
    }

    void alignImpl(PointCloudType* output,
                   const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>* initial_guess = nullptr)
    {
        if (!_source)
            throw std::runtime_error("ICP: source cloud not set");
        if (!_target)
            throw std::runtime_error("ICP: target cloud not set");
        if (_source->size() == 0) throw std::invalid_argument("ICP: source cloud must not be empty");
        if (_target->size() == 0) throw std::invalid_argument("ICP: target cloud must not be empty");

        if constexpr (Dev == plamatrix::backend::v1::Device::GPU)
        {
#ifndef PLAPOINT_WITH_CUDA
            throw std::runtime_error("PlaPoint was built without CUDA support");
#else
            const auto& source_context = _source->executionContext();
            const auto& target_context = _target->executionContext();
            if (source_context->device().index != target_context->device().index)
            {
                throw std::invalid_argument("ICP: source and target must be on the same CUDA device");
            }
            PLAPOINT_CHECK_CUDA(cudaSetDevice(static_cast<int>(source_context->device().index)));
            if (initial_guess || gpuRequiresCpuStagedAlignment())
            {
                alignGpuViaCpu(output, initial_guess);
                return;
            }
            alignGpu(output);
            // align() is synchronous, including terminal output kernels when final metrics are disabled.
            // Resident output may be read on a different, nonblocking context stream immediately afterward.
            PLAPOINT_CHECK_CUDA(cudaStreamSynchronize(nullptr));
            return;
#endif
        }

        // Build KD-tree on target
        auto tree = std::make_shared<search::internal::DeviceKdTree<Scalar, Dev>>();
        tree->setInputCloud(_target);
        tree->build();

        int n = checkedInt(_source->size(), "ICP: source point count exceeds int range");
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> src = copyCpuMatrix(_source->pointsCpu());
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> tgt = copyCpuMatrix(_target->pointsCpu());
        validateFinitePointMatrix(src, "ICP: source cloud contains non-finite point");
        if (initial_guess)
        {
            validateTransformMatrix(*initial_guess, "ICP: initial guess must be a finite 4x4 matrix");
        }

        // Accumulate transform as 4x4 identity
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> T_acc =
            initial_guess ? copyCpuMatrix(*initial_guess) : identity4x4();

        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> cur = src;
        if (initial_guess)
        {
            cur = transformPoints(*initial_guess, cur);
            validateFinitePointMatrix(cur, "ICP: initial guess produced non-finite source point");
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        Scalar previous_rmse = std::numeric_limits<Scalar>::infinity();

        for (int iter = 0; iter < _max_iter; ++iter)
        {
            // Find correspondences: batch KNN (GPU-accelerated when Dev == GPU)
            std::vector<int> corr(static_cast<std::size_t>(n), -1);
            std::vector<int> active_indices;
            active_indices.reserve(static_cast<std::size_t>(n));
            std::shared_ptr<PointCloudType> reciprocal_source_cloud;
            std::shared_ptr<search::internal::DeviceKdTree<Scalar, Dev>> reciprocal_tree;
            prepareReciprocalSearchTree(cur, reciprocal_source_cloud, reciprocal_tree);
            collectCorrespondences(cur, tgt, *tree, reciprocal_tree.get(), corr, active_indices);

            if (active_indices.size() < 3)
            {
                throw std::runtime_error("ICP: fewer than 3 correspondences within max distance");
            }
            if (!hasNonCollinearGeometry(cur, active_indices))
            {
                throw std::runtime_error("ICP: correspondence geometry is degenerate");
            }
            std::vector<int> active_target_indices;
            active_target_indices.reserve(active_indices.size());
            for (int i : active_indices)
            {
                active_target_indices.push_back(corr[static_cast<std::size_t>(i)]);
            }
            if (!hasNonCollinearGeometry(tgt, active_target_indices))
            {
                throw std::runtime_error("ICP: target correspondence geometry is degenerate");
            }
            const int active_n = static_cast<int>(active_indices.size());
            updateResidualMetrics(cur, tgt, corr, active_indices, n);
            if (!_squared_convergence && std::isfinite(_final_rmse) && _final_rmse <= _eps)
            {
                _converged = active_indices.size() >= 3 && _fitness_score >= _min_fitness_score;
                break;
            }

            // Compute centroids in double to avoid overflowing float-scale accumulators.
            double src_ct[3]{0.0, 0.0, 0.0};
            double tgt_ct[3]{0.0, 0.0, 0.0};
            for (int i : active_indices)
            {
                int j = corr[static_cast<std::size_t>(i)];
                src_ct[0] += static_cast<double>(cur(i, 0));
                src_ct[1] += static_cast<double>(cur(i, 1));
                src_ct[2] += static_cast<double>(cur(i, 2));
                tgt_ct[0] += static_cast<double>(tgt(j, 0));
                tgt_ct[1] += static_cast<double>(tgt(j, 1));
                tgt_ct[2] += static_cast<double>(tgt(j, 2));
            }
            for (int c = 0; c < 3; ++c)
            {
                src_ct[c] /= static_cast<double>(active_n);
                tgt_ct[c] /= static_cast<double>(active_n);
                (void)finiteScalarFromDouble(src_ct[c], "ICP: correspondence centroid is not representable");
                (void)finiteScalarFromDouble(tgt_ct[c], "ICP: correspondence centroid is not representable");
            }

            // Cross-covariance H (3x3)
            double h_acc[3][3]{};
            for (int i : active_indices)
            {
                int j = corr[static_cast<std::size_t>(i)];
                const double sx = static_cast<double>(cur(i, 0)) - src_ct[0];
                const double sy = static_cast<double>(cur(i, 1)) - src_ct[1];
                const double sz = static_cast<double>(cur(i, 2)) - src_ct[2];
                const double tx = static_cast<double>(tgt(j, 0)) - tgt_ct[0];
                const double ty = static_cast<double>(tgt(j, 1)) - tgt_ct[1];
                const double tz = static_cast<double>(tgt(j, 2)) - tgt_ct[2];
                h_acc[0][0] += sx * tx; h_acc[0][1] += sx * ty; h_acc[0][2] += sx * tz;
                h_acc[1][0] += sy * tx; h_acc[1][1] += sy * ty; h_acc[1][2] += sy * tz;
                h_acc[2][0] += sz * tx; h_acc[2][1] += sz * ty; h_acc[2][2] += sz * tz;
            }
            std::array<Scalar, 9> h{};
            for (int r = 0; r < 3; ++r)
            {
                for (int c = 0; c < 3; ++c)
                {
                    h[static_cast<std::size_t>(r * 3 + c)] = finiteScalarFromDouble(
                        h_acc[r][c], "ICP: cross-covariance is not representable");
                }
            }

            std::array<Scalar, 9> u{};
            std::array<Scalar, 3> singular_values{};
            std::array<Scalar, 9> vt{};
            plamatrix::backend::v1::svd3x3(h, &u, &singular_values, &vt);
            const auto U = [&u](int row, int column)
            {
                return u[static_cast<std::size_t>(row * 3 + column)];
            };
            const auto Vt = [&vt](int row, int column)
            {
                return vt[static_cast<std::size_t>(row * 3 + column)];
            };

            // R = V * U^T
            Scalar r00 = Vt(0,0)*U(0,0) + Vt(1,0)*U(0,1) + Vt(2,0)*U(0,2);
            Scalar r01 = Vt(0,0)*U(1,0) + Vt(1,0)*U(1,1) + Vt(2,0)*U(1,2);
            Scalar r02 = Vt(0,0)*U(2,0) + Vt(1,0)*U(2,1) + Vt(2,0)*U(2,2);
            Scalar r10 = Vt(0,1)*U(0,0) + Vt(1,1)*U(0,1) + Vt(2,1)*U(0,2);
            Scalar r11 = Vt(0,1)*U(1,0) + Vt(1,1)*U(1,1) + Vt(2,1)*U(1,2);
            Scalar r12 = Vt(0,1)*U(2,0) + Vt(1,1)*U(2,1) + Vt(2,1)*U(2,2);
            Scalar r20 = Vt(0,2)*U(0,0) + Vt(1,2)*U(0,1) + Vt(2,2)*U(0,2);
            Scalar r21 = Vt(0,2)*U(1,0) + Vt(1,2)*U(1,1) + Vt(2,2)*U(1,2);
            Scalar r22 = Vt(0,2)*U(2,0) + Vt(1,2)*U(2,1) + Vt(2,2)*U(2,2);

            // Handle reflection case
            Scalar det = r00*(r11*r22 - r12*r21) - r01*(r10*r22 - r12*r20) + r02*(r10*r21 - r11*r20);
            if (det < 0)
            {
                // Flip sign on last column of V
                r00 = Vt(0,0)*U(0,0) + Vt(1,0)*U(0,1) - Vt(2,0)*U(0,2);
                r01 = Vt(0,0)*U(1,0) + Vt(1,0)*U(1,1) - Vt(2,0)*U(1,2);
                r02 = Vt(0,0)*U(2,0) + Vt(1,0)*U(2,1) - Vt(2,0)*U(2,2);
                r10 = Vt(0,1)*U(0,0) + Vt(1,1)*U(0,1) - Vt(2,1)*U(0,2);
                r11 = Vt(0,1)*U(1,0) + Vt(1,1)*U(1,1) - Vt(2,1)*U(1,2);
                r12 = Vt(0,1)*U(2,0) + Vt(1,1)*U(2,1) - Vt(2,1)*U(2,2);
                r20 = Vt(0,2)*U(0,0) + Vt(1,2)*U(0,1) - Vt(2,2)*U(0,2);
                r21 = Vt(0,2)*U(1,0) + Vt(1,2)*U(1,1) - Vt(2,2)*U(1,2);
                r22 = Vt(0,2)*U(2,0) + Vt(1,2)*U(2,1) - Vt(2,2)*U(2,2);
            }

            const double tx_d = tgt_ct[0] - (static_cast<double>(r00) * src_ct[0]
                                           + static_cast<double>(r01) * src_ct[1]
                                           + static_cast<double>(r02) * src_ct[2]);
            const double ty_d = tgt_ct[1] - (static_cast<double>(r10) * src_ct[0]
                                           + static_cast<double>(r11) * src_ct[1]
                                           + static_cast<double>(r12) * src_ct[2]);
            const double tz_d = tgt_ct[2] - (static_cast<double>(r20) * src_ct[0]
                                           + static_cast<double>(r21) * src_ct[1]
                                           + static_cast<double>(r22) * src_ct[2]);
            Scalar tx = finiteScalarFromDouble(tx_d, "ICP: transform step is not representable");
            Scalar ty = finiteScalarFromDouble(ty_d, "ICP: transform step is not representable");
            Scalar tz = finiteScalarFromDouble(tz_d, "ICP: transform step is not representable");

            // Build step transform 4x4
            plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> T_step(4, 4);
            T_step.setZero();
            T_step.operator()(0, 0) = r00;
            T_step.operator()(0, 1) = r01;
            T_step.operator()(0, 2) = r02;
            T_step.operator()(0, 3) = tx;
            T_step.operator()(1, 0) = r10;
            T_step.operator()(1, 1) = r11;
            T_step.operator()(1, 2) = r12;
            T_step.operator()(1, 3) = ty;
            T_step.operator()(2, 0) = r20; T_step.operator()(2, 1) = r21; T_step.operator()(2, 2) = r22; T_step.operator()(2, 3) = tz;
            T_step.operator()(3, 0) = 0;   T_step.operator()(3, 1) = 0;   T_step.operator()(3, 2) = 0;   T_step.operator()(3, 3) = 1;

            T_acc = multiply4x4(T_step, T_acc);
            cur = transformPoints(T_step, cur);
            validateFinitePointMatrix(cur, "ICP: transformed source contains non-finite point");
            std::size_t convergence_active_count = active_indices.size();
            if (_compute_final_metrics)
            {
                std::vector<int> final_corr(static_cast<std::size_t>(n), -1);
                std::vector<int> final_active_indices;
                final_active_indices.reserve(static_cast<std::size_t>(n));
                std::shared_ptr<PointCloudType> final_reciprocal_source_cloud;
                std::shared_ptr<search::internal::DeviceKdTree<Scalar, Dev>> final_reciprocal_tree;
                prepareReciprocalSearchTree(cur, final_reciprocal_source_cloud, final_reciprocal_tree);
                collectCorrespondences(cur, tgt, *tree, final_reciprocal_tree.get(), final_corr, final_active_indices);
                convergence_active_count = final_active_indices.size();
                if (final_active_indices.empty())
                {
                    _fitness_score = Scalar(0);
                    _final_rmse = std::numeric_limits<Scalar>::infinity();
                }
                else
                {
                    updateResidualMetrics(cur, tgt, final_corr, final_active_indices, n);
                }
            }

            // Convergence check
            Scalar delta = std::abs(r00-1) + std::abs(r11-1) + std::abs(r22-1)
                         + std::abs(r01) + std::abs(r02) + std::abs(r10)
                         + std::abs(r12) + std::abs(r20) + std::abs(r21)
                         + std::abs(tx) + std::abs(ty) + std::abs(tz);
            const Scalar rotation_delta = rotationAngleFromMatrix(r00, r11, r22);
            bool transform_converged = delta < _eps ||
                (_rotation_eps > Scalar(0) && rotation_delta <= _rotation_eps);
            if (_squared_convergence)
            {
                const double translation_squared = static_cast<double>(tx) * tx
                    + static_cast<double>(ty) * ty + static_cast<double>(tz) * tz;
                const double rotation_cosine = std::clamp(
                    (static_cast<double>(r00) + r11 + r22 - 1.0) * 0.5, -1.0, 1.0);
                transform_converged = translation_squared <= static_cast<double>(_eps)
                    && rotation_cosine >= static_cast<double>(_rotation_eps);
            }
            const bool fitness_converged =
                _euclidean_fitness_eps > Scalar(0) &&
                std::isfinite(previous_rmse) &&
                std::isfinite(_final_rmse) &&
                (_squared_convergence
                     ? std::abs(static_cast<double>(_final_rmse) * _final_rmse
                                - static_cast<double>(previous_rmse) * previous_rmse)
                         <= _euclidean_fitness_eps
                     : std::abs(_final_rmse - previous_rmse) <= _euclidean_fitness_eps);
            previous_rmse = _final_rmse;
            if (transform_converged || fitness_converged)
            {
                _converged = convergence_active_count >= 3 && _fitness_score >= _min_fitness_score;
                break;
            }
        }

        _final_T = std::move(T_acc);
        _final_T_cpu_valid = true;
        if (output)
        {
            auto aligned = transformPoints(_final_T, src);
            validateFinitePointMatrix(aligned, "ICP: aligned output contains non-finite point");
            if constexpr (Dev == plamatrix::backend::v1::Device::CPU)
            {
                *output = PointCloudType(std::move(aligned));
            }
            else
            {
                *output =
                    PointCloudType(plamatrix::backend::v1::ResidentMatrix<Scalar>::copyFrom(aligned, _source->executionContext()),
                                   _source->executionContext());
            }
        }
    }

public:
    /// Return the final 4x4 source-to-target transform on CPU.
    const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& getFinalTransformation() const
    {
#ifdef PLAPOINT_WITH_CUDA
        if constexpr (Dev == plamatrix::backend::v1::Device::GPU)
        {
            if (!_final_T_cpu_valid)
            {
                if (!_final_T_gpu_valid || !_gpu_T_acc)
                {
                    throw std::runtime_error("ICP: final transformation is not available");
                }
                _final_T = _gpu_T_acc->toHostMatrix();
                _final_T_cpu_valid = true;
            }
        }
#endif
        return _final_T;
    }

#ifdef PLAPOINT_WITH_CUDA
    /// Return the final 4x4 source-to-target transform on GPU after GPU align().
    /// Throws if align() has not populated a GPU final transform.
    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, const plamatrix::backend::v1::ResidentMatrix<Scalar>&>
    getFinalTransformationDevice() const
    {
        if (!_final_T_gpu_valid || !_gpu_T_acc)
        {
            throw std::runtime_error("ICP: GPU final transformation is not available");
        }
        return *_gpu_T_acc;
    }
#endif

    /// Return true only if the transform converged and the final fitness meets the configured minimum.
    bool hasConverged() const { return _converged; }

    /// Return the final inlier correspondence ratio relative to the source point count.
    Scalar getFitnessScore() const { return _fitness_score; }

    /// Return the RMSE over the final accepted correspondences.
    Scalar getFinalRmse() const { return _final_rmse; }

private:
#ifdef PLAPOINT_WITH_CUDA
    bool gpuRequiresCpuStagedAlignment() const
    {
        return _use_reciprocal_correspondences ||
               _use_one_to_one_correspondences ||
               _trimmed_overlap_ratio < Scalar(1) ||
               _euclidean_fitness_eps > Scalar(0) ||
               _rotation_eps > Scalar(0);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    alignGpuViaCpu(PointCloudType* output,
                   const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>* initial_guess)
    {
        using CpuCloud = plapoint::internal::DeviceCloud<Scalar, plamatrix::backend::v1::Device::CPU>;
        auto cpu_source = std::make_shared<CpuCloud>(_source->toCpu());
        auto cpu_target = std::make_shared<CpuCloud>(_target->toCpu());

        MatrixIterativeClosestPoint<Scalar, plamatrix::backend::v1::Device::CPU> cpu_icp;
        cpu_icp.setInputSource(cpu_source);
        cpu_icp.setInputTarget(cpu_target);
        cpu_icp.setMaxIterations(_max_iter);
        cpu_icp.setTransformationEpsilon(_eps);
        cpu_icp.setTransformationRotationEpsilon(_rotation_eps);
        cpu_icp.setEuclideanFitnessEpsilon(_euclidean_fitness_eps);
        cpu_icp.setMaxCorrespondenceDistance(_max_corr_dist);
        cpu_icp.setMinFitnessScore(_min_fitness_score);
        cpu_icp.setUseReciprocalCorrespondences(_use_reciprocal_correspondences);
        cpu_icp.setUseOneToOneCorrespondences(_use_one_to_one_correspondences);
        cpu_icp.setTrimmedOverlapRatio(_trimmed_overlap_ratio);
        cpu_icp.setComputeFinalMetrics(_compute_final_metrics);

        CpuCloud cpu_output;
        if (output)
        {
            if (initial_guess)
            {
                cpu_icp.align(cpu_output, *initial_guess);
            }
            else
            {
                cpu_icp.align(cpu_output);
            }
            *output = cpu_output.toGpu(_source->executionContext());
        }
        else if (initial_guess)
        {
            cpu_icp.align(*initial_guess);
        }
        else
        {
            cpu_icp.align();
        }

        _converged = cpu_icp.hasConverged();
        _fitness_score = cpu_icp.getFitnessScore();
        _final_rmse = cpu_icp.getFinalRmse();
        _final_T = copyCpuMatrix(cpu_icp.getFinalTransformation());
        _final_T_cpu_valid = true;
        _gpu_T_acc = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(
            plamatrix::backend::v1::ResidentMatrix<Scalar>::copyFrom(_final_T, _source->executionContext()));
        _final_T_gpu_valid = true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    alignGpu(PointCloudType* output)
    {
        const int source_count = checkedInt(_source->size(), "ICP: source point count exceeds int range");
        const int target_count = checkedInt(_target->size(), "ICP: target point count exceeds int range");
        const Scalar* target_points = refreshGpuTargetWorkspaceCacheForCurrentTarget();
        const Scalar* source_points = _source->points().data();
        const bool output_aliases_target = output && outputAliasesGpuTarget(*output);
        bool final_points_written_to_output = false;

        if (tryReuseGpuSameBufferIdentityResult(output, source_count, source_points, output_aliases_target))
        {
            return;
        }
        if (tryReuseGpuExactIdentityResult(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryReuseGpuFullCoverageTransformResult(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSmallTargetSingleStepTerminal(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSingleStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSmallTargetTwoStepTransformOnly(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuTwoStepTransformOnly(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuThreeStepTransformOnly(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuBatchedTransformOnly(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuTwoStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuThreeStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuFourStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuFiveStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSixStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSevenStepFinalMetrics(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }
        if (tryAlignGpuSmallTargetTwoStepTerminal(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target))
        {
            return;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);

        const Scalar* cur_points = source_points;
        bool current_points_use_accumulated_transform = false;
        bool next_points_in_a = true;
        bool previous_step_can_use_transformed_exact_pointwise = false;
        bool previous_step_can_use_ordered_correspondences = false;
        bool accumulated_transform_has_nonidentity_step = false;

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;

        for (int iter = 0; iter < _max_iter; ++iter)
        {
            gpu::IcpAlignmentStepResult<Scalar> stats_and_step;
            gpu::IcpResidualStats<Scalar> fused_terminal_final_stats;
            Scalar* fused_terminal_output_points = nullptr;
            bool fused_terminal_final_metrics = false;
            bool alignment_step_accumulated_transform = false;
            const bool assume_ordered_correspondences_for_step =
                _gpu_assume_ordered_correspondences ||
                (_gpu_assume_ordered_correspondences_after_same_index_step &&
                    previous_step_can_use_ordered_correspondences);
            if (current_points_use_accumulated_transform)
            {
                const bool auto_probe_transformed_exact_pointwise =
                    previous_step_can_use_transformed_exact_pointwise &&
                    source_count == target_count;
                const bool probe_transformed_exact_pointwise =
                    _gpu_probe_transformed_exact_pointwise_on_cache_hit ||
                    auto_probe_transformed_exact_pointwise;
                const bool defer_accumulated_transform =
                    probe_transformed_exact_pointwise && iter + 1 == _max_iter;
                const bool fused_terminal_can_write_target_alias_output =
                    output_aliases_target &&
                    output &&
                    canReuseGpuOutputPointBuffer(*output, source_count);
                const bool try_fused_terminal_final_metrics =
                    _compute_final_metrics &&
                    iter + 1 == _max_iter &&
                    (!output || !output_aliases_target || fused_terminal_can_write_target_alias_output) &&
                    !assume_ordered_correspondences_for_step &&
                    !probe_transformed_exact_pointwise;
                if (try_fused_terminal_final_metrics)
                {
                    reserveGpuNextTransformBuffer();
                    Scalar* candidate_output_points = nullptr;
                    if (output)
                    {
                        if (output_aliases_target)
                        {
                            // The small-target terminal kernel loads the whole target tile into shared memory before
                            // writing output, so an already-sized target buffer can be overwritten safely.
                            candidate_output_points = output->pointsForInternalWrite().data();
                        }
                        else
                        {
                            candidate_output_points = prepareGpuOutputPointBuffer(*output, source_count);
                        }
                    }
                    const auto terminal_result =
                        gpu::detail::
                            computeTransformedSmallTargetTerminalAlignmentAndResidualColumnMajorWithReservedWorkspace(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            target_points,
                            target_count,
                            _max_corr_dist,
                            _gpu_stats_workspace,
                            _gpu_T_step->data(),
                            _gpu_T_acc->data(),
                            _gpu_next_T_acc->data(),
                            0,
                            candidate_output_points);
                    if (terminal_result.launched)
                    {
                        stats_and_step = terminal_result.alignment_step;
                        fused_terminal_final_stats = terminal_result.residual_stats;
                        fused_terminal_output_points = candidate_output_points;
                        fused_terminal_final_metrics = true;
                        alignment_step_accumulated_transform = true;
                        final_points_written_to_output = candidate_output_points != nullptr;
                        if (candidate_output_points && output_aliases_target)
                        {
                            invalidateGpuTargetWorkspaceCache();
                        }
                    }
                }
                if (!fused_terminal_final_metrics && defer_accumulated_transform)
                {
                    stats_and_step =
                        gpu::detail::computeTransformedIcpAlignmentStepColumnMajorWithReservedWorkspace(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            target_points,
                            target_count,
                            _max_corr_dist,
                            _gpu_stats_workspace,
                            _gpu_T_step->data(),
                            0,
                            assume_ordered_correspondences_for_step,
                            probe_transformed_exact_pointwise);
                }
                else if (!fused_terminal_final_metrics)
                {
                    reserveGpuNextTransformBuffer();
                    stats_and_step =
                        gpu::detail::
                            computeTransformedIcpAlignmentStepAndAccumulateTransformColumnMajorWithReservedWorkspace(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            target_points,
                            target_count,
                            _max_corr_dist,
                            _gpu_stats_workspace,
                            _gpu_T_step->data(),
                            _gpu_T_acc->data(),
                            _gpu_next_T_acc->data(),
                            0,
                            assume_ordered_correspondences_for_step,
                            probe_transformed_exact_pointwise);
                    alignment_step_accumulated_transform = true;
                }
            }
            else
            {
                stats_and_step = gpu::detail::computeIcpAlignmentStepColumnMajorWithReservedWorkspace(
                    cur_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_T_step->data(),
                    0,
                    assume_ordered_correspondences_for_step,
                    _gpu_probe_exact_pointwise_on_finite_radius);
            }
            const auto& stats = stats_and_step;
            if (stats.invalid_source_count > 0)
            {
                throw std::invalid_argument(iter == 0
                    ? "ICP: source cloud contains non-finite point"
                    : "ICP: transformed source contains non-finite point");
            }
            if (stats.active_count < 3)
            {
                throw std::runtime_error("ICP: fewer than 3 correspondences within max distance");
            }
            if (!stats.src_has_non_collinear_geometry)
            {
                throw std::runtime_error("ICP: correspondence geometry is degenerate");
            }
            if (!stats.tgt_has_non_collinear_geometry)
            {
                throw std::runtime_error("ICP: target correspondence geometry is degenerate");
            }

            if (!stats_and_step.step_valid)
            {
                throw std::runtime_error("ICP: transform step is not representable");
            }
            previous_step_can_use_transformed_exact_pointwise =
                stats.active_count == source_count &&
                stats.all_correspondences_same_index &&
                stats.step_maps_correspondences_exactly;
            previous_step_can_use_ordered_correspondences =
                stats.active_count == source_count &&
                source_count == target_count &&
                stats.all_correspondences_same_index;
            const auto step_result = stats_and_step.step;
            const Scalar* step_transform = _gpu_T_step->data();
            const bool terminal_iteration = step_result.delta < _eps || iter + 1 == _max_iter;
            const bool terminal_identity_step = terminal_iteration && step_result.delta == Scalar(0);
            const double terminal_step_residual_sq_sum =
                std::isfinite(stats.step_residual_sq_sum)
                    ? std::max(0.0, stats.step_residual_sq_sum)
                    : stats.step_residual_sq_sum;
            const double max_corr_dist_as_double = static_cast<double>(_max_corr_dist);
            const double max_corr_dist_sq = max_corr_dist_as_double * max_corr_dist_as_double;
            const bool terminal_final_metrics_can_reuse_exact_step =
                terminal_iteration &&
                _compute_final_metrics &&
                stats.active_count == source_count &&
                stats.step_maps_correspondences_exactly;
            const bool terminal_final_metrics_can_reuse_ordered_step_base =
                terminal_iteration &&
                _compute_final_metrics &&
                assume_ordered_correspondences_for_step &&
                source_count == target_count &&
                stats.active_count == source_count &&
                std::isfinite(stats.step_residual_sq_sum);
            const bool terminal_final_metrics_can_reuse_ordered_infinite_step =
                terminal_final_metrics_can_reuse_ordered_step_base &&
                !std::isfinite(_max_corr_dist);
            const bool terminal_final_metrics_can_reuse_ordered_finite_step =
                terminal_final_metrics_can_reuse_ordered_step_base &&
                std::isfinite(_max_corr_dist) &&
                terminal_step_residual_sq_sum <= max_corr_dist_sq;
            const bool terminal_final_metrics_can_reuse_alignment_step =
                terminal_final_metrics_can_reuse_exact_step ||
                terminal_final_metrics_can_reuse_ordered_infinite_step ||
                terminal_final_metrics_can_reuse_ordered_finite_step;
            const bool terminal_final_metrics_can_use_ordered_correspondences =
                terminal_iteration &&
                _compute_final_metrics &&
                assume_ordered_correspondences_for_step &&
                source_count == target_count;
            const bool terminal_final_metrics_can_use_target_snapshot =
                terminal_iteration &&
                _compute_final_metrics &&
                !terminal_final_metrics_can_use_ordered_correspondences &&
                gpuFinalMetricsCanUseCachedTargetSpatialGridSnapshot(target_points, target_count);
            const int target_spatial_grid_snapshot_cell_count =
                terminal_final_metrics_can_use_target_snapshot
                    ? _gpu_stats_workspace.targetSpatialGridCellCount()
                    : 0;
            const bool terminal_ordered_final_metrics_can_overwrite_target_output =
                terminal_final_metrics_can_use_ordered_correspondences &&
                output_aliases_target &&
                output &&
                canReuseGpuOutputPointBuffer(*output, source_count);
            const bool terminal_output_needs_target_points =
                output_aliases_target &&
                _compute_final_metrics &&
                !terminal_ordered_final_metrics_can_overwrite_target_output &&
                !terminal_final_metrics_can_use_target_snapshot;
            Scalar* transform_output_points = fused_terminal_output_points;
            bool defer_target_workspace_cache_invalidation = false;
            if (!transform_output_points &&
                terminal_iteration &&
                !terminal_identity_step &&
                output &&
                !terminal_output_needs_target_points)
            {
                transform_output_points = prepareGpuOutputPointBuffer(*output, source_count);
                if (output_aliases_target)
                {
                    if (terminal_final_metrics_can_use_target_snapshot)
                    {
                        defer_target_workspace_cache_invalidation = true;
                    }
                    else
                    {
                        invalidateGpuTargetWorkspaceCache();
                    }
                }
                final_points_written_to_output = true;
            }
            else if (!transform_output_points &&
                     terminal_iteration &&
                     !terminal_identity_step &&
                     output)
            {
                transform_output_points = gpuPointScratchBuffer(source_count, next_points_in_a);
            }
            if (!terminal_identity_step)
            {
                if (iter == 0)
                {
                    if (!terminal_iteration)
                    {
                        reserveGpuAccumulatedTransformBuffer();
                    }
                    std::swap(_gpu_T_acc, _gpu_T_step);
                }
                else
                {
                    if (!current_points_use_accumulated_transform || !alignment_step_accumulated_transform)
                    {
                        reserveGpuNextTransformBuffer();
                        gpu::multiplyTransform4x4Async(
                            step_transform,
                            _gpu_T_acc->data(),
                            _gpu_next_T_acc->data(),
                            0);
                    }
                    std::swap(_gpu_T_acc, _gpu_next_T_acc);
                }
                accumulated_transform_has_nonidentity_step = true;
            }

            if (terminal_identity_step)
            {
                if (iter == 0)
                {
                    std::swap(_gpu_T_acc, _gpu_T_step);
                }
                updateResidualMetricsFromGpuStats(stats, source_count);
                _converged = stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                if (canCacheGpuSameBufferIdentityResult(source_count, source_points, target_points, stats.active_count))
                {
                    markGpuSameBufferIdentityResultCache(source_count, source_points);
                }
                else
                {
                    invalidateGpuSameBufferIdentityResultCache();
                }
                if (canCacheGpuExactIdentityResult(
                        source_count,
                        target_count,
                        source_points,
                        target_points,
                        stats.active_count,
                        stats.step_maps_correspondences_exactly))
                {
                    markGpuExactIdentityResultCache(source_count, target_count, source_points, target_points);
                }
                else
                {
                    invalidateGpuExactIdentityResultCache();
                }
                if (!output_aliases_target &&
                    canCacheGpuFullCoverageTransformResult(
                        source_count,
                        target_count,
                        source_points,
                        target_points,
                        stats.active_count,
                        stats.step_maps_correspondences_exactly,
                        stats.all_correspondences_same_index,
                        accumulated_transform_has_nonidentity_step,
                        terminal_step_residual_sq_sum))
                {
                    markGpuFullCoverageTransformResultCache(
                        source_count,
                        target_count,
                        source_points,
                        target_points);
                    invalidateGpuFullCoverageTransformOutputCache();
                    invalidateGpuIdentityOutputCache();
                }
                else
                {
                    invalidateGpuFullCoverageTransformResultCache();
                }
                break;
            }
            else if (terminal_iteration && _compute_final_metrics)
            {
                invalidateGpuSameBufferIdentityResultCache();
                invalidateGpuExactIdentityResultCache();
                if (terminal_final_metrics_can_reuse_alignment_step)
                {
                    if (transform_output_points)
                    {
                        gpu::transformPointsColumnMajorAsync(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            transform_output_points,
                            0);
                        cur_points = transform_output_points;
                        current_points_use_accumulated_transform = false;
                    }
                    else
                    {
                        cur_points = source_points;
                        current_points_use_accumulated_transform = true;
                    }
                    if (defer_target_workspace_cache_invalidation)
                    {
                        invalidateGpuTargetWorkspaceCache();
                    }
                    updateResidualMetricsFromActiveCountAndResidualSqSum(
                        stats.active_count,
                        source_count,
                        terminal_final_metrics_can_reuse_exact_step ? 0.0 : terminal_step_residual_sq_sum);
                    const bool terminal_step_converged = step_result.delta < _eps;
                    if (terminal_step_converged)
                    {
                        _converged = stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                    }
                    if (!output_aliases_target &&
                        canCacheGpuFullCoverageTransformResult(
                            source_count,
                            target_count,
                            source_points,
                            target_points,
                            stats.active_count,
                            stats.step_maps_correspondences_exactly,
                            stats.all_correspondences_same_index,
                            accumulated_transform_has_nonidentity_step,
                            terminal_step_residual_sq_sum))
                    {
                        markGpuFullCoverageTransformResultCache(
                            source_count,
                            target_count,
                            source_points,
                            target_points);
                        if (output && transform_output_points && !output_aliases_target)
                        {
                            markGpuFullCoverageTransformOutputCache(
                                *output,
                                source_count,
                                source_points,
                                target_points);
                        }
                        else
                        {
                            invalidateGpuFullCoverageTransformOutputCache();
                        }
                        invalidateGpuIdentityOutputCache();
                    }
                    else
                    {
                        invalidateGpuFullCoverageTransformResultCache();
                    }

                    if (terminal_step_converged)
                    {
                        break;
                    }
                }
                else
                {
                    gpu::IcpResidualStats<Scalar> final_stats;
                    if (fused_terminal_final_metrics)
                    {
                        final_stats = fused_terminal_final_stats;
                    }
                    else
                    {
                        try
                        {
                            if (terminal_final_metrics_can_use_ordered_correspondences)
                            {
                                final_stats =
                                    gpu::detail::transformPointsAndComputeOrderedIcpResidualStatsColumnMajorWithReservedWorkspace(
                                        _gpu_T_acc->data(),
                                        source_points,
                                        source_count,
                                        target_points,
                                        target_count,
                                        _max_corr_dist,
                                        transform_output_points,
                                        _gpu_stats_workspace);
                            }
                            else if (terminal_final_metrics_can_use_target_snapshot)
                            {
                                final_stats =
                                    gpu::detail::
                                        transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                                            _gpu_T_acc->data(),
                                            source_points,
                                            source_count,
                                            _max_corr_dist,
                                            transform_output_points,
                                            _gpu_stats_workspace,
                                            target_spatial_grid_snapshot_cell_count);
                            }
                            else
                            {
                                final_stats =
                                    gpu::detail::transformPointsAndComputeIcpResidualStatsColumnMajorWithReservedWorkspace(
                                        _gpu_T_acc->data(),
                                        source_points,
                                        source_count,
                                        target_points,
                                        target_count,
                                        _max_corr_dist,
                                        transform_output_points,
                                        _gpu_stats_workspace);
                            }
                        }
                        catch (...)
                        {
                            if (defer_target_workspace_cache_invalidation)
                            {
                                invalidateGpuTargetWorkspaceCache();
                            }
                            throw;
                        }
                    }
                    if (defer_target_workspace_cache_invalidation)
                    {
                        invalidateGpuTargetWorkspaceCache();
                    }
                    if (transform_output_points)
                    {
                        cur_points = transform_output_points;
                        current_points_use_accumulated_transform = false;
                    }
                    else
                    {
                        cur_points = source_points;
                        current_points_use_accumulated_transform = true;
                    }
                    if (final_stats.invalid_source_count > 0)
                    {
                        throw std::invalid_argument("ICP: transformed source contains non-finite point");
                    }
                    if (final_stats.active_count == 0)
                    {
                        _fitness_score = Scalar(0);
                        _final_rmse = std::numeric_limits<Scalar>::infinity();
                    }
                    else
                    {
                        updateResidualMetricsFromGpuStats(final_stats, source_count);
                    }

                    const bool terminal_step_converged = step_result.delta < _eps;
                    if (terminal_step_converged)
                    {
                        _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                    }
                    if (!output_aliases_target &&
                        canCacheGpuFullCoverageTransformResult(
                            source_count,
                            target_count,
                            source_points,
                            target_points,
                            stats.active_count,
                            stats.step_maps_correspondences_exactly,
                            stats.all_correspondences_same_index,
                            accumulated_transform_has_nonidentity_step,
                            terminal_step_residual_sq_sum))
                    {
                        markGpuFullCoverageTransformResultCache(
                            source_count,
                            target_count,
                            source_points,
                            target_points);
                        if (output &&
                            transform_output_points &&
                            final_points_written_to_output &&
                            !output_aliases_target)
                        {
                            markGpuFullCoverageTransformOutputCache(
                                *output,
                                source_count,
                                source_points,
                                target_points);
                        }
                        else
                        {
                            invalidateGpuFullCoverageTransformOutputCache();
                        }
                        invalidateGpuIdentityOutputCache();
                    }
                    else
                    {
                        invalidateGpuFullCoverageTransformResultCache();
                    }

                    if (terminal_step_converged)
                    {
                        break;
                    }
                }
            }
            else
            {
                invalidateGpuSameBufferIdentityResultCache();
                invalidateGpuExactIdentityResultCache();
                if (terminal_iteration)
                {
                    if (transform_output_points)
                    {
                        gpu::transformPointsColumnMajorAsync(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            transform_output_points,
                            0);
                        cur_points = transform_output_points;
                        current_points_use_accumulated_transform = false;
                    }
                    else
                    {
                        cur_points = source_points;
                        current_points_use_accumulated_transform = true;
                    }
                }
                else
                {
                    cur_points = source_points;
                    current_points_use_accumulated_transform = true;
                }
                if (terminal_iteration && !_compute_final_metrics)
                {
                    updateResidualMetricsFromGpuStats(stats, source_count);
                    const bool terminal_step_converged = step_result.delta < _eps;
                    if (terminal_step_converged)
                    {
                        _converged = stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                    }
                    if (!output_aliases_target &&
                        canCacheGpuFullCoverageTransformResult(
                            source_count,
                            target_count,
                            source_points,
                            target_points,
                            stats.active_count,
                            stats.step_maps_correspondences_exactly,
                            stats.all_correspondences_same_index,
                            accumulated_transform_has_nonidentity_step,
                            terminal_step_residual_sq_sum))
                    {
                        markGpuFullCoverageTransformResultCache(
                            source_count,
                            target_count,
                            source_points,
                            target_points);
                        if (output &&
                            transform_output_points &&
                            final_points_written_to_output &&
                            !output_aliases_target)
                        {
                            markGpuFullCoverageTransformOutputCache(
                                *output,
                                source_count,
                                source_points,
                                target_points);
                        }
                        else
                        {
                            invalidateGpuFullCoverageTransformOutputCache();
                        }
                        invalidateGpuIdentityOutputCache();
                    }
                    else
                    {
                        invalidateGpuFullCoverageTransformResultCache();
                    }
                }
                else
                {
                    invalidateGpuFullCoverageTransformResultCache();
                }
            }

            if (!terminal_iteration)
            {
                next_points_in_a = !next_points_in_a;
            }
            else if (step_result.delta < _eps)
            {
                _converged = stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                break;
            }
        }

        _final_T_gpu_valid = true;
        if (output && !final_points_written_to_output)
        {
            const bool output_has_cached_identity_source =
                !current_points_use_accumulated_transform &&
                cur_points == source_points &&
                gpuOutputAlreadyContainsIdentitySource(*output, source_count, source_points);
            if (output_has_cached_identity_source)
            {
                // Output already contains this exact identity result from a previous align() call.
            }
            else if (current_points_use_accumulated_transform)
            {
                Scalar* output_points = prepareGpuOutputPointBuffer(*output, source_count);
                if (output_aliases_target)
                {
                    invalidateGpuTargetWorkspaceCache();
                }
                gpu::transformPointsColumnMajorAsync(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    output_points,
                    0);
                invalidateGpuIdentityOutputCache();
                if (!output_aliases_target &&
                    gpuFullCoverageTransformResultCacheMatches(
                        source_count,
                        target_count,
                        source_points,
                        target_points))
                {
                    markGpuFullCoverageTransformOutputCache(*output, source_count, source_points, target_points);
                }
                else
                {
                    invalidateGpuFullCoverageTransformOutputCache();
                }
            }
            else if (!gpuOutputAlreadyContainsCurrentPoints(*output, source_count, cur_points))
            {
                Scalar* output_points = prepareGpuOutputPointBuffer(*output, source_count);
                if (output_points != cur_points)
                {
                    if (output_aliases_target)
                    {
                        invalidateGpuTargetWorkspaceCache();
                    }
#ifdef PLAPOINT_ENABLE_TESTING
                    ++_gpu_output_device_to_device_copy_async_count;
#endif
                    PLAPOINT_CHECK_CUDA(cudaMemcpyAsync(
                        output_points,
                        cur_points,
                        static_cast<std::size_t>(source_count) * 3u * sizeof(Scalar),
                        cudaMemcpyDeviceToDevice,
                        0));
                    if (cur_points == source_points)
                    {
                        markGpuIdentityOutputCache(*output, source_count, source_points);
                    }
                    else
                    {
                        invalidateGpuIdentityOutputCache();
                    }
                    invalidateGpuFullCoverageTransformOutputCache();
                }
                else if (cur_points == source_points)
                {
                    markGpuIdentityOutputCache(*output, source_count, source_points);
                    invalidateGpuFullCoverageTransformOutputCache();
                }
                else
                {
                    invalidateGpuIdentityOutputCache();
                    invalidateGpuFullCoverageTransformOutputCache();
                }
            }
            else if (cur_points == source_points)
            {
                markGpuIdentityOutputCache(*output, source_count, source_points);
                invalidateGpuFullCoverageTransformOutputCache();
            }
            else
            {
                invalidateGpuIdentityOutputCache();
                invalidateGpuFullCoverageTransformOutputCache();
            }
        }
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSingleStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 1 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_count == target_count ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();
        if (output_aliases_source && !canReuseGpuOutputPointBuffer(*output, source_count))
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchIcpAlignmentStepColumnMajorWithReservedWorkspace(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_T_step->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;

        const int target_spatial_grid_snapshot_cell_count =
            _gpu_stats_workspace.targetSpatialGridCellCount();
        if (target_spatial_grid_snapshot_cell_count <= 0)
        {
            throw std::runtime_error("ICP: target spatial-grid snapshot unavailable for single-step final metrics");
        }

        const bool defer_output_write = output_aliases_source || output_aliases_target;
        Scalar* output_points =
            output && !defer_output_write ? prepareGpuOutputPointBuffer(*output, source_count) : nullptr;
        const bool residual_launched =
            gpu::detail::
                launchTransformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_step->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    output_points,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    target_spatial_grid_snapshot_cell_count);
        if (!residual_launched)
        {
            throw std::runtime_error("ICP: single-step final residual metrics were not launched");
        }

        const auto terminal_result =
            gpu::detail::copyIcpAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& stats = terminal_result.alignment_step;
        handleGpuAlignmentStepPreconditions(stats, 0);

        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        std::swap(_gpu_T_acc, _gpu_T_step);

        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }

        const bool terminal_step_converged = stats.step.delta < _eps;
        if (terminal_step_converged)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double step_residual_sq_sum =
            std::isfinite(stats.step_residual_sq_sum)
                ? std::max(0.0, stats.step_residual_sq_sum)
                : stats.step_residual_sq_sum;
        if (!output_aliases_source &&
            !output_aliases_target &&
            canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                stats.active_count,
                stats.step_maps_correspondences_exactly,
                stats.all_correspondences_same_index,
                stats.step.delta != Scalar(0),
                step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            if (output)
            {
                markGpuFullCoverageTransformOutputCache(*output, source_count, source_points, target_points);
            }
            else
            {
                invalidateGpuFullCoverageTransformOutputCache();
            }
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        if (defer_output_write)
        {
            writeGpuFinalTransformOutputIfRequested(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSmallTargetTwoStepTransformOnly(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (_compute_final_metrics ||
            _max_iter != 2 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            source_count > small_target_tile_capacity ||
            target_count <= 0 ||
            target_count > small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        if (output_aliases_target &&
            output &&
            !canReuseGpuOutputPointBuffer(*output, source_count))
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchSmallTargetTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto two_step_result =
            gpu::detail::copySmallTargetTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        return finishGpuTwoStepTransformOnlyAlignment(
            two_step_result,
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuTwoStepTransformOnly(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (_compute_final_metrics ||
            _max_iter != 2 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();
        if (output_aliases_source || output_aliases_target)
        {
            if (!output || !canReuseGpuOutputPointBuffer(*output, source_count))
            {
                return false;
            }
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        return finishGpuTwoStepTransformOnlyAlignment(
            two_step_result,
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    finishGpuTwoStepTransformOnlyAlignment(
        const gpu::IcpTwoStepAlignmentResult<Scalar>& two_step_result,
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        const bool output_aliases_source = output == _source.get();
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        const bool first_step_terminal = first_step.step.delta < _eps;
        if (first_step_terminal)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            updateResidualMetricsFromGpuStats(first_step, source_count);
            _converged = first_step.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const double first_step_residual_sq_sum =
                std::isfinite(first_step.step_residual_sq_sum)
                    ? std::max(0.0, first_step.step_residual_sq_sum)
                    : first_step.step_residual_sq_sum;
            if (!output_aliases_source &&
                !output_aliases_target &&
                canCacheGpuFullCoverageTransformResult(
                    source_count,
                    target_count,
                    source_points,
                    target_points,
                    first_step.active_count,
                    first_step.step_maps_correspondences_exactly,
                    first_step.all_correspondences_same_index,
                    first_step.step.delta != Scalar(0),
                    first_step_residual_sq_sum))
            {
                markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
                invalidateGpuFullCoverageTransformOutputCache();
                invalidateGpuIdentityOutputCache();
            }
            else
            {
                invalidateGpuFullCoverageTransformResultCache();
            }
            writeGpuFinalTransformOutputIfRequested(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        updateResidualMetricsFromGpuStats(second_step, source_count);
        const bool second_step_converged = second_step.step.delta < _eps;
        if (second_step_converged)
        {
            _converged = second_step.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double second_step_residual_sq_sum =
            std::isfinite(second_step.step_residual_sq_sum)
                ? std::max(0.0, second_step.step_residual_sq_sum)
                : second_step.step_residual_sq_sum;
        if (!output_aliases_source &&
            !output_aliases_target &&
            canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                second_step.active_count,
                second_step.step_maps_correspondences_exactly,
                second_step.all_correspondences_same_index,
                true,
                second_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }
        writeGpuFinalTransformOutputIfRequested(
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuThreeStepTransformOnly(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (_compute_final_metrics ||
            _max_iter != 3 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= 0 ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();
        if (output_aliases_source || output_aliases_target)
        {
            if (!output || !canReuseGpuOutputPointBuffer(*output, source_count))
            {
                return false;
            }
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        const auto& second_step = two_step_result.second_alignment_step;
        if (first_step.step.delta < _eps)
        {
            return finishGpuTwoStepTransformOnlyAlignment(
                two_step_result,
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }

        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            return finishGpuTwoStepTransformOnlyAlignment(
                two_step_result,
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }

        const auto third_step =
            gpu::detail::computeTransformedIcpAlignmentStepAndAccumulateTransformColumnMajorWithReservedWorkspace(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_T_step->data(),
                _gpu_T_acc->data(),
                _gpu_next_T_acc->data(),
                0);
        handleGpuAlignmentStepPreconditions(third_step, 2);
        std::swap(_gpu_T_acc, _gpu_next_T_acc);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        updateResidualMetricsFromGpuStats(third_step, source_count);
        if (third_step.step.delta < _eps)
        {
            _converged = third_step.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double third_step_residual_sq_sum =
            std::isfinite(third_step.step_residual_sq_sum)
                ? std::max(0.0, third_step.step_residual_sq_sum)
                : third_step.step_residual_sq_sum;
        if (!output_aliases_source &&
            !output_aliases_target &&
            canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                third_step.active_count,
                third_step.step_maps_correspondences_exactly,
                third_step.all_correspondences_same_index,
                true,
                third_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }
        writeGpuFinalTransformOutputIfRequested(
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuBatchedTransformOnly(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (_compute_final_metrics ||
            _max_iter < 4 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= 0 ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();
        if (output_aliases_source || output_aliases_target)
        {
            if (!output || !canReuseGpuOutputPointBuffer(*output, source_count))
            {
                return false;
            }
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        handleGpuAlignmentStepPreconditions(two_step_result.first_alignment_step, 0);
        if (two_step_result.first_alignment_step.step.delta < _eps)
        {
            return finishGpuTwoStepTransformOnlyAlignment(
                two_step_result,
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }
        handleGpuAlignmentStepPreconditions(two_step_result.second_alignment_step, 1);
        if (two_step_result.second_alignment_step.step.delta < _eps)
        {
            return finishGpuTwoStepTransformOnlyAlignment(
                two_step_result,
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }

        int batch_start_iter = 2;
        for (; batch_start_iter + 1 < _max_iter; batch_start_iter += 2)
        {
            const bool transformed_batch_launched =
                gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_terminal_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_next_T_acc->data(),
                    _gpu_T_acc->data());
            if (!transformed_batch_launched)
            {
                return false;
            }
            two_step_result =
                gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                    _gpu_stats_workspace,
                    _gpu_terminal_stats_workspace);
            handleGpuAlignmentStepPreconditions(two_step_result.first_alignment_step, batch_start_iter);
            if (two_step_result.first_alignment_step.step.delta < _eps)
            {
                std::swap(_gpu_T_acc, _gpu_next_T_acc);
                const auto& terminal_step = two_step_result.first_alignment_step;
                invalidateGpuSameBufferIdentityResultCache();
                invalidateGpuExactIdentityResultCache();
                updateResidualMetricsFromGpuStats(terminal_step, source_count);
                _converged = terminal_step.active_count >= 3 && _fitness_score >= _min_fitness_score;
                const double terminal_step_residual_sq_sum =
                    std::isfinite(terminal_step.step_residual_sq_sum)
                        ? std::max(0.0, terminal_step.step_residual_sq_sum)
                        : terminal_step.step_residual_sq_sum;
                if (!output_aliases_source &&
                    !output_aliases_target &&
                    canCacheGpuFullCoverageTransformResult(
                        source_count,
                        target_count,
                        source_points,
                        target_points,
                        terminal_step.active_count,
                        terminal_step.step_maps_correspondences_exactly,
                        terminal_step.all_correspondences_same_index,
                        true,
                        terminal_step_residual_sq_sum))
                {
                    markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
                    invalidateGpuFullCoverageTransformOutputCache();
                    invalidateGpuIdentityOutputCache();
                }
                else
                {
                    invalidateGpuFullCoverageTransformResultCache();
                }
                writeGpuFinalTransformOutputIfRequested(
                    output,
                    source_count,
                    target_count,
                    source_points,
                    target_points,
                    output_aliases_target);
                _final_T_cpu_valid = false;
                _final_T_gpu_valid = true;
                return true;
            }
            handleGpuAlignmentStepPreconditions(two_step_result.second_alignment_step, batch_start_iter + 1);
            if (two_step_result.second_alignment_step.step.delta < _eps ||
                batch_start_iter + 2 == _max_iter)
            {
                return finishGpuTwoStepTransformOnlyAlignment(
                    two_step_result,
                    output,
                    source_count,
                    target_count,
                    source_points,
                    target_points,
                    output_aliases_target);
            }
        }
        if (batch_start_iter < _max_iter)
        {
            const auto terminal_step =
                gpu::detail::computeTransformedIcpAlignmentStepAndAccumulateTransformColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_T_acc->data(),
                    _gpu_next_T_acc->data(),
                    0);
            handleGpuAlignmentStepPreconditions(terminal_step, batch_start_iter);
            std::swap(_gpu_T_acc, _gpu_next_T_acc);
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            updateResidualMetricsFromGpuStats(terminal_step, source_count);
            if (terminal_step.step.delta < _eps)
            {
                _converged = terminal_step.active_count >= 3 && _fitness_score >= _min_fitness_score;
            }
            const double terminal_step_residual_sq_sum =
                std::isfinite(terminal_step.step_residual_sq_sum)
                    ? std::max(0.0, terminal_step.step_residual_sq_sum)
                    : terminal_step.step_residual_sq_sum;
            if (!output_aliases_source &&
                !output_aliases_target &&
                canCacheGpuFullCoverageTransformResult(
                    source_count,
                    target_count,
                    source_points,
                    target_points,
                    terminal_step.active_count,
                    terminal_step.step_maps_correspondences_exactly,
                    terminal_step.all_correspondences_same_index,
                    true,
                    terminal_step_residual_sq_sum))
            {
                markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
                invalidateGpuFullCoverageTransformOutputCache();
                invalidateGpuIdentityOutputCache();
            }
            else
            {
                invalidateGpuFullCoverageTransformResultCache();
            }
            writeGpuFinalTransformOutputIfRequested(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }
        return false;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuTwoStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 2 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();
        if (output_aliases_source || output_aliases_target)
        {
            if (!output || !canReuseGpuOutputPointBuffer(*output, source_count))
            {
                return false;
            }
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        gpu::IcpTwoStepAlignmentResult<Scalar> two_step_result;
        gpu::IcpResidualStats<Scalar> final_stats;
        bool final_stats_precomputed = false;
        const bool final_metrics_can_use_target_snapshot =
            gpuFinalMetricsCanUseCachedTargetSpatialGridSnapshot(target_points, target_count);
        Scalar* output_points = nullptr;
        const bool defer_output_write = output_aliases_source || output_aliases_target;
        const bool can_precompute_final_metrics =
            final_metrics_can_use_target_snapshot;
        if (can_precompute_final_metrics)
        {
            if (output && !defer_output_write)
            {
                output_points = prepareGpuOutputPointBuffer(*output, source_count);
            }
            const bool residual_launched =
                gpu::detail::
                    launchTransformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                        _gpu_T_acc->data(),
                        source_points,
                        source_count,
                        _max_corr_dist,
                        output_points,
                        _gpu_stats_workspace,
                        _gpu_final_stats_workspace,
                        _gpu_stats_workspace.targetSpatialGridCellCount());
            if (residual_launched)
            {
                const auto combined_result =
                    gpu::detail::copyIcpTwoStepAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                        _gpu_stats_workspace,
                        _gpu_terminal_stats_workspace,
                        _gpu_final_stats_workspace);
                two_step_result.first_alignment_step = combined_result.first_alignment_step;
                two_step_result.second_alignment_step = combined_result.second_alignment_step;
                two_step_result.launched = combined_result.launched;
                final_stats = combined_result.residual_stats;
                final_stats_precomputed = true;
            }
        }
        if (!final_stats_precomputed)
        {
            two_step_result =
                gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                    _gpu_stats_workspace,
                    _gpu_terminal_stats_workspace);
        }

        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();

        if (output_aliases_target && !final_metrics_can_use_target_snapshot)
        {
            throw std::runtime_error("ICP: target spatial-grid snapshot unavailable for target-aliased final metrics");
        }
        if (output && !output_points && !final_stats_precomputed)
        {
            output_points = prepareGpuOutputPointBuffer(*output, source_count);
        }
        if (!final_stats_precomputed)
        {
            try
            {
                if (final_metrics_can_use_target_snapshot)
                {
                    final_stats =
                        gpu::detail::
                            transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                                _gpu_T_acc->data(),
                                source_points,
                                source_count,
                                _max_corr_dist,
                                output_points,
                                _gpu_stats_workspace,
                                _gpu_stats_workspace.targetSpatialGridCellCount());
                }
                else
                {
                    final_stats =
                        gpu::detail::transformPointsAndComputeIcpResidualStatsColumnMajorWithReservedWorkspace(
                            _gpu_T_acc->data(),
                            source_points,
                            source_count,
                            target_points,
                            target_count,
                            _max_corr_dist,
                            output_points,
                            _gpu_stats_workspace);
                }
            }
            catch (...)
            {
                if (output_points && output_aliases_target)
                {
                    invalidateGpuTargetWorkspaceCache();
                }
                throw;
            }
        }
        if (output_points && output_aliases_target)
        {
            invalidateGpuTargetWorkspaceCache();
        }
        if (final_stats_precomputed && output && !output_points)
        {
            writeGpuFinalTransformOutputIfRequested(
                output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }

        const bool terminal_step_converged = second_step.step.delta < _eps;
        if (terminal_step_converged)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double second_step_residual_sq_sum =
            std::isfinite(second_step.step_residual_sq_sum)
                ? std::max(0.0, second_step.step_residual_sq_sum)
                : second_step.step_residual_sq_sum;
        if (!output_aliases_source &&
            !output_aliases_target &&
            canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                second_step.active_count,
                second_step.step_maps_correspondences_exactly,
                second_step.all_correspondences_same_index,
                true,
                second_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            if (output && !defer_output_write)
            {
                markGpuFullCoverageTransformOutputCache(*output, source_count, source_points, target_points);
            }
            else
            {
                invalidateGpuFullCoverageTransformOutputCache();
            }
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
            if (output)
            {
                invalidateGpuIdentityOutputCache();
            }
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuThreeStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 3 ||
            output ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            gpu::IcpResidualStats<Scalar> final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool terminal_launched =
            gpu::detail::
                launchTransformedIcpTerminalAlignmentAndResidualWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_T_acc->data(),
                    _gpu_next_T_acc->data());
        if (!terminal_launched)
        {
            throw std::runtime_error("ICP: three-step terminal final metrics were not launched");
        }
        const auto terminal_result =
            gpu::detail::copyIcpAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& terminal_step = terminal_result.alignment_step;
        handleGpuAlignmentStepPreconditions(terminal_step, 2);
        std::swap(_gpu_T_acc, _gpu_next_T_acc);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        if (terminal_step.step.delta < _eps)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double terminal_step_residual_sq_sum =
            std::isfinite(terminal_step.step_residual_sq_sum)
                ? std::max(0.0, terminal_step.step_residual_sq_sum)
                : terminal_step.step_residual_sq_sum;
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                terminal_step.active_count,
                terminal_step.step_maps_correspondences_exactly,
                terminal_step.all_correspondences_same_index,
                true,
                terminal_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuFourStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 4 ||
            output ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool second_batch_launched =
            gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!second_batch_launched)
        {
            throw std::runtime_error("ICP: four-step terminal alignment batch was not launched");
        }
        const bool residual_launched =
            gpu::detail::
                launchTransformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
        if (!residual_launched)
        {
            throw std::runtime_error("ICP: four-step terminal final metrics were not launched");
        }
        const auto combined_result =
            gpu::detail::copyIcpTwoStepAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& third_step = combined_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(third_step, 2);
        if (third_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_next_T_acc);
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& fourth_step = combined_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(fourth_step, 3);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = combined_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        if (fourth_step.step.delta < _eps)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double fourth_step_residual_sq_sum =
            std::isfinite(fourth_step.step_residual_sq_sum)
                ? std::max(0.0, fourth_step.step_residual_sq_sum)
                : fourth_step.step_residual_sq_sum;
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                fourth_step.active_count,
                fourth_step.step_maps_correspondences_exactly,
                fourth_step.all_correspondences_same_index,
                true,
                fourth_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuFiveStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 5 ||
            output ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool second_batch_launched =
            gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!second_batch_launched)
        {
            throw std::runtime_error("ICP: five-step intermediate alignment batch was not launched");
        }
        two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& third_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(third_step, 2);
        if (third_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_next_T_acc);
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& fourth_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(fourth_step, 3);
        if (fourth_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool terminal_launched =
            gpu::detail::
                launchTransformedIcpTerminalAlignmentAndResidualWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_T_acc->data(),
                    _gpu_next_T_acc->data());
        if (!terminal_launched)
        {
            throw std::runtime_error("ICP: five-step terminal final metrics were not launched");
        }
        const auto terminal_result =
            gpu::detail::copyIcpAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& fifth_step = terminal_result.alignment_step;
        handleGpuAlignmentStepPreconditions(fifth_step, 4);
        std::swap(_gpu_T_acc, _gpu_next_T_acc);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        if (fifth_step.step.delta < _eps)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double fifth_step_residual_sq_sum =
            std::isfinite(fifth_step.step_residual_sq_sum)
                ? std::max(0.0, fifth_step.step_residual_sq_sum)
                : fifth_step.step_residual_sq_sum;
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                fifth_step.active_count,
                fifth_step.step_maps_correspondences_exactly,
                fifth_step.all_correspondences_same_index,
                true,
                fifth_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSixStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 6 ||
            output ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool second_batch_launched =
            gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!second_batch_launched)
        {
            throw std::runtime_error("ICP: six-step intermediate alignment batch was not launched");
        }
        two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& third_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(third_step, 2);
        if (third_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_next_T_acc);
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& fourth_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(fourth_step, 3);
        if (fourth_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const bool third_batch_launched =
            gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!third_batch_launched)
        {
            throw std::runtime_error("ICP: six-step terminal alignment batch was not launched");
        }
        const bool residual_launched =
            gpu::detail::
                launchTransformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
        if (!residual_launched)
        {
            throw std::runtime_error("ICP: six-step terminal final metrics were not launched");
        }
        const auto combined_result =
            gpu::detail::copyIcpTwoStepAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& fifth_step = combined_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(fifth_step, 4);
        if (fifth_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_next_T_acc);
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& sixth_step = combined_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(sixth_step, 5);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = combined_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        if (sixth_step.step.delta < _eps)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double sixth_step_residual_sq_sum =
            std::isfinite(sixth_step.step_residual_sq_sum)
                ? std::max(0.0, sixth_step.step_residual_sq_sum)
                : sixth_step.step_residual_sq_sum;
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                sixth_step.active_count,
                sixth_step.step_maps_correspondences_exactly,
                sixth_step.all_correspondences_same_index,
                true,
                sixth_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSevenStepFinalMetrics(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 7 ||
            output ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            target_count <= small_target_tile_capacity ||
            source_points == target_points ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool first_batch_launched =
            gpu::detail::launchIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!first_batch_launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        auto two_step_result =
            gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        const auto& first_step = two_step_result.first_alignment_step;
        handleGpuAlignmentStepPreconditions(first_step, 0);
        if (first_step.step.delta < _eps)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                first_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& second_step = two_step_result.second_alignment_step;
        handleGpuAlignmentStepPreconditions(second_step, 1);
        if (second_step.step.delta < _eps)
        {
            invalidateGpuSameBufferIdentityResultCache();
            invalidateGpuExactIdentityResultCache();
            const auto final_stats =
                gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    _max_corr_dist,
                    nullptr,
                    _gpu_stats_workspace,
                    _gpu_stats_workspace.targetSpatialGridCellCount());
            if (final_stats.invalid_source_count > 0)
            {
                throw std::invalid_argument("ICP: transformed source contains non-finite point");
            }
            if (final_stats.active_count == 0)
            {
                _fitness_score = Scalar(0);
                _final_rmse = std::numeric_limits<Scalar>::infinity();
            }
            else
            {
                updateResidualMetricsFromGpuStats(final_stats, source_count);
            }
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
            invalidateGpuFullCoverageTransformResultCache();
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        for (int batch_start_iter = 2; batch_start_iter < 6; batch_start_iter += 2)
        {
            const bool transformed_batch_launched =
                gpu::detail::launchTransformedIcpTwoStepAlignmentColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_terminal_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_next_T_acc->data(),
                    _gpu_T_acc->data());
            if (!transformed_batch_launched)
            {
                throw std::runtime_error("ICP: seven-step intermediate alignment batch was not launched");
            }
            two_step_result =
                gpu::detail::copyIcpTwoStepAlignmentResultFromReservedWorkspaces<Scalar>(
                    _gpu_stats_workspace,
                    _gpu_terminal_stats_workspace);
            const auto& first_batch_step = two_step_result.first_alignment_step;
            handleGpuAlignmentStepPreconditions(first_batch_step, batch_start_iter);
            if (first_batch_step.step.delta < _eps)
            {
                std::swap(_gpu_T_acc, _gpu_next_T_acc);
                invalidateGpuSameBufferIdentityResultCache();
                invalidateGpuExactIdentityResultCache();
                const auto final_stats =
                    gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                        _gpu_T_acc->data(),
                        source_points,
                        source_count,
                        _max_corr_dist,
                        nullptr,
                        _gpu_stats_workspace,
                        _gpu_stats_workspace.targetSpatialGridCellCount());
                if (final_stats.invalid_source_count > 0)
                {
                    throw std::invalid_argument("ICP: transformed source contains non-finite point");
                }
                if (final_stats.active_count == 0)
                {
                    _fitness_score = Scalar(0);
                    _final_rmse = std::numeric_limits<Scalar>::infinity();
                }
                else
                {
                    updateResidualMetricsFromGpuStats(final_stats, source_count);
                }
                _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                invalidateGpuFullCoverageTransformResultCache();
                _final_T_cpu_valid = false;
                _final_T_gpu_valid = true;
                return true;
            }

            const auto& second_batch_step = two_step_result.second_alignment_step;
            handleGpuAlignmentStepPreconditions(second_batch_step, batch_start_iter + 1);
            if (second_batch_step.step.delta < _eps)
            {
                invalidateGpuSameBufferIdentityResultCache();
                invalidateGpuExactIdentityResultCache();
                const auto final_stats =
                    gpu::detail::transformPointsAndComputeIcpResidualStatsWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspace(
                        _gpu_T_acc->data(),
                        source_points,
                        source_count,
                        _max_corr_dist,
                        nullptr,
                        _gpu_stats_workspace,
                        _gpu_stats_workspace.targetSpatialGridCellCount());
                if (final_stats.invalid_source_count > 0)
                {
                    throw std::invalid_argument("ICP: transformed source contains non-finite point");
                }
                if (final_stats.active_count == 0)
                {
                    _fitness_score = Scalar(0);
                    _final_rmse = std::numeric_limits<Scalar>::infinity();
                }
                else
                {
                    updateResidualMetricsFromGpuStats(final_stats, source_count);
                }
                _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
                invalidateGpuFullCoverageTransformResultCache();
                _final_T_cpu_valid = false;
                _final_T_gpu_valid = true;
                return true;
            }
        }

        const bool terminal_launched =
            gpu::detail::
                launchTransformedIcpTerminalAlignmentAndResidualWithTargetSpatialGridSnapshotColumnMajorWithReservedWorkspaces(
                    _gpu_T_acc->data(),
                    source_points,
                    source_count,
                    target_points,
                    target_count,
                    _max_corr_dist,
                    _gpu_stats_workspace,
                    _gpu_final_stats_workspace,
                    _gpu_T_step->data(),
                    _gpu_T_acc->data(),
                    _gpu_next_T_acc->data());
        if (!terminal_launched)
        {
            throw std::runtime_error("ICP: seven-step terminal final metrics were not launched");
        }
        const auto terminal_result =
            gpu::detail::copyIcpAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_final_stats_workspace);
        const auto& seventh_step = terminal_result.alignment_step;
        handleGpuAlignmentStepPreconditions(seventh_step, 6);
        std::swap(_gpu_T_acc, _gpu_next_T_acc);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        if (seventh_step.step.delta < _eps)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double seventh_step_residual_sq_sum =
            std::isfinite(seventh_step.step_residual_sq_sum)
                ? std::max(0.0, seventh_step.step_residual_sq_sum)
                : seventh_step.step_residual_sq_sum;
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                seventh_step.active_count,
                seventh_step.step_maps_correspondences_exactly,
                seventh_step.all_correspondences_same_index,
                true,
                seventh_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSmallTargetSingleStepTerminal(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 1 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius ||
            _gpu_probe_transformed_exact_pointwise_on_cache_hit)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            source_count > small_target_tile_capacity ||
            target_count <= 0 ||
            target_count > small_target_tile_capacity ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        if (output_aliases_target &&
            output &&
            !canReuseGpuOutputPointBuffer(*output, source_count))
        {
            return false;
        }
        if (output_aliases_target && output && source_points == target_points)
        {
            return false;
        }
        const bool output_aliases_source = output == _source.get();

        reserveGpuStepTransformBuffer();
        Scalar* output_points = nullptr;
        if (output)
        {
            output_points = output_aliases_target
                ? output->pointsForInternalWrite().data()
                : prepareGpuOutputPointBuffer(*output, source_count);
        }

        const bool launched =
            gpu::detail::launchSmallTargetSingleStepTerminalAlignmentAndResidualColumnMajorWithReservedWorkspace(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_T_step->data(),
                0,
                output_points);
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto terminal_result =
            gpu::detail::copySmallTargetTerminalAlignmentAndResidualResultFromReservedWorkspace<Scalar>(
                _gpu_stats_workspace);
        if (output_points && output_aliases_target)
        {
            invalidateGpuTargetWorkspaceCache();
        }

        const auto& alignment_step = terminal_result.alignment_step;
        handleGpuAlignmentStepPreconditions(alignment_step, 0);
        std::swap(_gpu_T_acc, _gpu_T_step);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();

        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }

        const bool terminal_step_converged = alignment_step.step.delta < _eps;
        if (terminal_step_converged)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        const double terminal_step_residual_sq_sum =
            std::isfinite(alignment_step.step_residual_sq_sum)
                ? std::max(0.0, alignment_step.step_residual_sq_sum)
                : alignment_step.step_residual_sq_sum;
        if (!output_aliases_source &&
            !output_aliases_target &&
            canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                alignment_step.active_count,
                alignment_step.step_maps_correspondences_exactly,
                alignment_step.all_correspondences_same_index,
                alignment_step.step.delta != Scalar(0),
                terminal_step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            if (output && output_points)
            {
                markGpuFullCoverageTransformOutputCache(*output, source_count, source_points, target_points);
            }
            else
            {
                invalidateGpuFullCoverageTransformOutputCache();
            }
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }

        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryAlignGpuSmallTargetTwoStepTerminal(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!_compute_final_metrics ||
            _max_iter != 2 ||
            _gpu_assume_ordered_correspondences ||
            _gpu_assume_ordered_correspondences_after_same_index_step ||
            _gpu_probe_exact_pointwise_on_finite_radius)
        {
            return false;
        }
        constexpr int small_target_tile_capacity = 128;
        const double max_corr_dist = static_cast<double>(_max_corr_dist);
        if (source_count <= 0 ||
            source_count > small_target_tile_capacity ||
            target_count <= 0 ||
            target_count > small_target_tile_capacity ||
            !std::isfinite(max_corr_dist) ||
            max_corr_dist <= 0.0)
        {
            return false;
        }
        if (output_aliases_target &&
            output &&
            !canReuseGpuOutputPointBuffer(*output, source_count))
        {
            return false;
        }

        reserveGpuStepTransformBuffer();
        reserveGpuAccumulatedTransformBuffer();
        reserveGpuNextTransformBuffer();
        reserveGpuAlignmentStepWorkspace(source_count);
        const bool launched =
            gpu::detail::launchSmallTargetTwoStepTerminalAlignmentAndResidualColumnMajorWithReservedWorkspaces(
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace,
                _gpu_T_step->data(),
                _gpu_next_T_acc->data(),
                _gpu_T_acc->data());
        if (!launched)
        {
            return false;
        }

        _converged = false;
        _fitness_score = Scalar(0);
        _final_rmse = std::numeric_limits<Scalar>::infinity();
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = false;
        const auto two_step_result =
            gpu::detail::copySmallTargetTwoStepTerminalAlignmentAndResidualResultFromReservedWorkspaces<Scalar>(
                _gpu_stats_workspace,
                _gpu_terminal_stats_workspace);
        handleGpuAlignmentStepPreconditions(two_step_result.first_alignment_step, 0);

        const bool first_step_terminal = two_step_result.first_alignment_step.step.delta < _eps;
        if (first_step_terminal)
        {
            std::swap(_gpu_T_acc, _gpu_T_step);
            finishGpuSingleStepTerminalMetrics(
                two_step_result.first_alignment_step,
                source_count,
                target_count,
                source_points,
                target_points,
                output,
                output_aliases_target);
            _final_T_cpu_valid = false;
            _final_T_gpu_valid = true;
            return true;
        }

        const auto& terminal_result = two_step_result.terminal_result;
        handleGpuAlignmentStepPreconditions(terminal_result.alignment_step, 1);
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        const auto& final_stats = terminal_result.residual_stats;
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }

        const bool terminal_step_converged = terminal_result.alignment_step.step.delta < _eps;
        if (terminal_step_converged)
        {
            _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        }
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                terminal_result.alignment_step.active_count,
                terminal_result.alignment_step.step_maps_correspondences_exactly,
                terminal_result.alignment_step.all_correspondences_same_index,
                true,
                terminal_result.alignment_step.step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }
        writeGpuFinalTransformOutputIfRequested(
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        return true;
    }

    void handleGpuAlignmentStepPreconditions(
        const gpu::IcpAlignmentStepResult<Scalar>& stats,
        int iter) const
    {
        if (stats.invalid_source_count > 0)
        {
            throw std::invalid_argument(iter == 0
                ? "ICP: source cloud contains non-finite point"
                : "ICP: transformed source contains non-finite point");
        }
        if (stats.active_count < 3)
        {
            throw std::runtime_error("ICP: fewer than 3 correspondences within max distance");
        }
        if (!stats.src_has_non_collinear_geometry)
        {
            throw std::runtime_error("ICP: correspondence geometry is degenerate");
        }
        if (!stats.tgt_has_non_collinear_geometry)
        {
            throw std::runtime_error("ICP: target correspondence geometry is degenerate");
        }
        if (!stats.step_valid)
        {
            throw std::runtime_error("ICP: transform step is not representable");
        }
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    finishGpuSingleStepTerminalMetrics(
        const gpu::IcpAlignmentStepResult<Scalar>& step,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        PointCloudType* output,
        bool output_aliases_target)
    {
        const auto final_stats =
            gpu::detail::transformPointsAndComputeIcpResidualStatsColumnMajorWithReservedWorkspace(
                _gpu_T_acc->data(),
                source_points,
                source_count,
                target_points,
                target_count,
                _max_corr_dist,
                nullptr,
                _gpu_terminal_stats_workspace);
        if (final_stats.invalid_source_count > 0)
        {
            throw std::invalid_argument("ICP: transformed source contains non-finite point");
        }
        if (final_stats.active_count == 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
        }
        else
        {
            updateResidualMetricsFromGpuStats(final_stats, source_count);
        }
        _converged = final_stats.active_count >= 3 && _fitness_score >= _min_fitness_score;
        invalidateGpuSameBufferIdentityResultCache();
        invalidateGpuExactIdentityResultCache();
        if (canCacheGpuFullCoverageTransformResult(
                source_count,
                target_count,
                source_points,
                target_points,
                step.active_count,
                step.step_maps_correspondences_exactly,
                step.all_correspondences_same_index,
                step.step.delta != Scalar(0),
                step.step_residual_sq_sum))
        {
            markGpuFullCoverageTransformResultCache(source_count, target_count, source_points, target_points);
            invalidateGpuFullCoverageTransformOutputCache();
            invalidateGpuIdentityOutputCache();
        }
        else
        {
            invalidateGpuFullCoverageTransformResultCache();
        }
        writeGpuFinalTransformOutputIfRequested(
            output,
            source_count,
            target_count,
            source_points,
            target_points,
            output_aliases_target);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    writeGpuFinalTransformOutputIfRequested(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!output)
        {
            return;
        }

        Scalar* output_points = prepareGpuOutputPointBuffer(*output, source_count);
        if (output_aliases_target)
        {
            invalidateGpuTargetWorkspaceCache();
        }
        gpu::transformPointsColumnMajorAsync(
            _gpu_T_acc->data(),
            source_points,
            source_count,
            output_points,
            0);
        invalidateGpuIdentityOutputCache();
        if (!output_aliases_target &&
            gpuFullCoverageTransformResultCacheMatches(
                source_count,
                target_count,
                source_points,
                target_points))
        {
            markGpuFullCoverageTransformOutputCache(*output, source_count, source_points, target_points);
        }
        else
        {
            invalidateGpuFullCoverageTransformOutputCache();
        }
    }

    const Scalar* refreshGpuTargetWorkspaceCacheForCurrentTarget()
    {
        const auto& target_points = _target->points();
        const Scalar* target_points_data = target_points.data();
        const std::uint64_t target_points_version = _target->pointsVersion();
        if (!_target->pointCachesReusable() ||
            _gpu_target_cache_points != target_points_data ||
            _gpu_target_cache_points_version != target_points_version)
        {
            _gpu_stats_workspace.invalidateTargetSpatialGridCache();
            _gpu_target_cache_points = target_points_data;
            _gpu_target_cache_points_version = target_points_version;
        }
        return target_points_data;
    }

    void invalidateGpuTargetWorkspaceCache()
    {
        _gpu_stats_workspace.invalidateTargetSpatialGridCache();
        _gpu_target_cache_points = nullptr;
        _gpu_target_cache_points_version = 0;
    }

    Scalar* gpuPointScratchBuffer(int point_count, bool use_first_buffer)
    {
        if (use_first_buffer)
        {
            reserveGpuPointScratchBuffer(point_count, _gpu_points_a, _gpu_points_a_point_capacity);
            return _gpu_points_a->data();
        }
        reserveGpuPointScratchBuffer(point_count, _gpu_points_b, _gpu_points_b_point_capacity);
        return _gpu_points_b->data();
    }

    bool outputAliasesGpuTarget(const PointCloudType& output) const
    {
        const auto* output_address = static_cast<const PointCloudType*>(&output);
        return output_address == _target.get();
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    canReuseGpuOutputPointBuffer(const PointCloudType& output, int point_count) const
    {
        const auto& output_points = output.points();
        return output_points.rows() == point_count &&
               output_points.cols() == 3 &&
               !output.hasNormals() &&
               !output.hasColors() &&
               !output.hasIntensities() &&
               !output.hasScalarFields() &&
               !output.hasTextureCoords() &&
               !output.hasFaces() &&
               !output.hasFaceTextureIndices() &&
               output.materialLibraryFile().empty() &&
               output.textureImageFile().empty();
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, Scalar*>
    prepareGpuOutputPointBuffer(PointCloudType& output, int point_count)
    {
        if (!canReuseGpuOutputPointBuffer(output, point_count))
        {
            plamatrix::backend::v1::ResidentMatrix<Scalar> points(point_count, 3, _source->executionContext());
            output = PointCloudType(std::move(points), _source->executionContext());
        }
        return output.pointsForInternalWrite().data();
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuFinalMetricsCanUseCachedTargetSpatialGridSnapshot(
        const Scalar* target_points,
        int target_count) const
    {
        const double cell_size = static_cast<double>(_max_corr_dist);
        return std::isfinite(cell_size) &&
               cell_size > 0.0 &&
               _gpu_stats_workspace.template targetSpatialGridCacheMatchesForScalar<Scalar>(
                   target_points,
                   target_count,
                   cell_size) &&
               _gpu_stats_workspace.targetSpatialGridCellCount() > 0;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuOutputAlreadyContainsCurrentPoints(
        const PointCloudType& output,
        int point_count,
        const Scalar* current_points) const
    {
        return canReuseGpuOutputPointBuffer(output, point_count) &&
               output.points().data() == current_points;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryReuseGpuSameBufferIdentityResult(
        PointCloudType* output,
        int source_count,
        const Scalar* source_points,
        bool output_aliases_target)
    {
        if (!gpuSameBufferIdentityResultCacheMatches(source_count, source_points))
        {
            return false;
        }

        _converged = true;
        _fitness_score = Scalar(1);
        _final_rmse = Scalar(0);
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        if (output)
        {
            writeGpuIdentitySourceOutput(*output, source_count, source_points, output_aliases_target);
        }
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryReuseGpuExactIdentityResult(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!gpuExactIdentityResultCacheMatches(source_count, target_count, source_points, target_points))
        {
            return false;
        }

        _converged = true;
        _fitness_score = Scalar(1);
        _final_rmse = Scalar(0);
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        if (output)
        {
            writeGpuIdentitySourceOutput(*output, source_count, source_points, output_aliases_target);
        }
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    tryReuseGpuFullCoverageTransformResult(
        PointCloudType* output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (!gpuFullCoverageTransformResultCacheMatches(source_count, target_count, source_points, target_points))
        {
            return false;
        }

        _converged = _gpu_full_coverage_transform_result_cache_converged;
        _fitness_score = _gpu_full_coverage_transform_result_cache_fitness_score;
        _final_rmse = _gpu_full_coverage_transform_result_cache_final_rmse;
        _final_T_cpu_valid = false;
        _final_T_gpu_valid = true;
        if (output)
        {
            writeGpuFullCoverageTransformOutput(
                *output,
                source_count,
                target_count,
                source_points,
                target_points,
                output_aliases_target);
        }
        return true;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    canCacheGpuSameBufferIdentityResult(
        int source_count,
        const Scalar* source_points,
        const Scalar* target_points,
        int active_count) const
    {
        return _source.get() == _target.get() &&
               source_count > 0 &&
               active_count == source_count &&
               source_points == target_points;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    canCacheGpuExactIdentityResult(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        int active_count,
        bool step_maps_correspondences_exactly) const
    {
        return _source.get() != _target.get() &&
               source_count > 0 &&
               target_count > 0 &&
               active_count == source_count &&
               step_maps_correspondences_exactly &&
               source_points != nullptr &&
               target_points != nullptr;
    }

    bool residualMetricIsNumericallyExact(Scalar rmse) const
    {
        return std::isfinite(rmse) &&
               std::abs(static_cast<double>(rmse)) <= gpuFullCoverageExactResidualTolerance();
    }

    bool stepResidualIsNumericallyExact(int active_count, double residual_sq_sum) const
    {
        if (active_count <= 0 || !std::isfinite(residual_sq_sum))
        {
            return false;
        }
        const double residual_rms = std::sqrt(std::max(0.0, residual_sq_sum) / static_cast<double>(active_count));
        return residual_rms <= gpuFullCoverageExactResidualTolerance();
    }

    static constexpr double gpuFullCoverageExactResidualTolerance()
    {
        if constexpr (std::is_same_v<Scalar, float>)
        {
            return 1.0e-5;
        }
        else
        {
            return 1.0e-12;
        }
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    canCacheGpuFullCoverageTransformResult(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        int active_count,
        bool step_maps_correspondences_exactly,
        bool all_correspondences_same_index,
        bool final_transform_has_nonidentity_step,
        double step_residual_sq_sum) const
    {
        const bool full_coverage_exact =
            active_count == source_count && step_maps_correspondences_exactly;
        const bool same_index_residual_is_cacheable =
            _gpu_cache_full_coverage_residual_results ||
            (_compute_final_metrics
                ? residualMetricIsNumericallyExact(_final_rmse)
                : stepResidualIsNumericallyExact(active_count, step_residual_sq_sum));
        const bool full_coverage_same_index =
            active_count == source_count &&
            all_correspondences_same_index &&
            same_index_residual_is_cacheable;
        return _source.get() != _target.get() &&
               source_count > 0 &&
               target_count > 0 &&
               (full_coverage_exact || full_coverage_same_index) &&
               final_transform_has_nonidentity_step &&
               source_points != nullptr &&
               target_points != nullptr &&
               _fitness_score == Scalar(1) &&
               std::isfinite(_final_rmse);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuSameBufferIdentityResultCacheMatches(int source_count, const Scalar* source_points) const
    {
        return _source->pointCachesReusable() &&
               _gpu_same_buffer_identity_result_cache_cloud == _source.get() &&
               _source.get() == _target.get() &&
               _gpu_same_buffer_identity_result_cache_point_count == source_count &&
               _gpu_same_buffer_identity_result_cache_points == source_points &&
               _gpu_same_buffer_identity_result_cache_points_version == _source->pointsVersion() &&
               _gpu_T_acc != nullptr;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuExactIdentityResultCacheMatches(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points) const
    {
        return _source->pointCachesReusable() &&
               _target->pointCachesReusable() &&
               _gpu_exact_identity_result_cache_source == _source.get() &&
               _gpu_exact_identity_result_cache_target == _target.get() &&
               _gpu_exact_identity_result_cache_source_points == source_points &&
               _gpu_exact_identity_result_cache_target_points == target_points &&
               _gpu_exact_identity_result_cache_source_points_version == _source->pointsVersion() &&
               _gpu_exact_identity_result_cache_target_points_version == _target->pointsVersion() &&
               _gpu_exact_identity_result_cache_source_count == source_count &&
               _gpu_exact_identity_result_cache_target_count == target_count &&
               _gpu_T_acc != nullptr;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuFullCoverageTransformResultCacheMatches(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points) const
    {
        return _source->pointCachesReusable() &&
               _target->pointCachesReusable() &&
               _gpu_full_coverage_transform_result_cache_source == _source.get() &&
               _gpu_full_coverage_transform_result_cache_target == _target.get() &&
               _gpu_full_coverage_transform_result_cache_source_points == source_points &&
               _gpu_full_coverage_transform_result_cache_target_points == target_points &&
               _gpu_full_coverage_transform_result_cache_source_points_version == _source->pointsVersion() &&
               _gpu_full_coverage_transform_result_cache_target_points_version == _target->pointsVersion() &&
               _gpu_full_coverage_transform_result_cache_source_count == source_count &&
               _gpu_full_coverage_transform_result_cache_target_count == target_count &&
               _gpu_full_coverage_transform_result_cache_max_corr_dist == _max_corr_dist &&
               _gpu_full_coverage_transform_result_cache_max_iter == _max_iter &&
               _gpu_full_coverage_transform_result_cache_eps == _eps &&
               _gpu_full_coverage_transform_result_cache_min_fitness_score == _min_fitness_score &&
               _gpu_full_coverage_transform_result_cache_assume_ordered == _gpu_assume_ordered_correspondences &&
               _gpu_full_coverage_transform_result_cache_assume_ordered_after_same_index_step ==
                   _gpu_assume_ordered_correspondences_after_same_index_step &&
               _gpu_full_coverage_transform_result_cache_probe_exact == _gpu_probe_exact_pointwise_on_finite_radius &&
               _gpu_full_coverage_transform_result_cache_probe_transformed_exact ==
                   _gpu_probe_transformed_exact_pointwise_on_cache_hit &&
               _gpu_full_coverage_transform_result_cache_compute_final_metrics == _compute_final_metrics &&
               _gpu_full_coverage_transform_result_cache_cache_residual_results ==
                   _gpu_cache_full_coverage_residual_results &&
               _gpu_T_acc != nullptr;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    markGpuSameBufferIdentityResultCache(int source_count, const Scalar* source_points)
    {
        _gpu_same_buffer_identity_result_cache_cloud = _source.get();
        _gpu_same_buffer_identity_result_cache_points = source_points;
        _gpu_same_buffer_identity_result_cache_points_version = _source->pointsVersion();
        _gpu_same_buffer_identity_result_cache_point_count = source_count;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    markGpuExactIdentityResultCache(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points)
    {
        _gpu_exact_identity_result_cache_source = _source.get();
        _gpu_exact_identity_result_cache_target = _target.get();
        _gpu_exact_identity_result_cache_source_points = source_points;
        _gpu_exact_identity_result_cache_target_points = target_points;
        _gpu_exact_identity_result_cache_source_points_version = _source->pointsVersion();
        _gpu_exact_identity_result_cache_target_points_version = _target->pointsVersion();
        _gpu_exact_identity_result_cache_source_count = source_count;
        _gpu_exact_identity_result_cache_target_count = target_count;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    markGpuFullCoverageTransformResultCache(
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points)
    {
        _gpu_full_coverage_transform_result_cache_source = _source.get();
        _gpu_full_coverage_transform_result_cache_target = _target.get();
        _gpu_full_coverage_transform_result_cache_source_points = source_points;
        _gpu_full_coverage_transform_result_cache_target_points = target_points;
        _gpu_full_coverage_transform_result_cache_source_points_version = _source->pointsVersion();
        _gpu_full_coverage_transform_result_cache_target_points_version = _target->pointsVersion();
        _gpu_full_coverage_transform_result_cache_source_count = source_count;
        _gpu_full_coverage_transform_result_cache_target_count = target_count;
        _gpu_full_coverage_transform_result_cache_max_corr_dist = _max_corr_dist;
        _gpu_full_coverage_transform_result_cache_max_iter = _max_iter;
        _gpu_full_coverage_transform_result_cache_eps = _eps;
        _gpu_full_coverage_transform_result_cache_min_fitness_score = _min_fitness_score;
        _gpu_full_coverage_transform_result_cache_assume_ordered = _gpu_assume_ordered_correspondences;
        _gpu_full_coverage_transform_result_cache_assume_ordered_after_same_index_step =
            _gpu_assume_ordered_correspondences_after_same_index_step;
        _gpu_full_coverage_transform_result_cache_probe_exact = _gpu_probe_exact_pointwise_on_finite_radius;
        _gpu_full_coverage_transform_result_cache_probe_transformed_exact =
            _gpu_probe_transformed_exact_pointwise_on_cache_hit;
        _gpu_full_coverage_transform_result_cache_compute_final_metrics = _compute_final_metrics;
        _gpu_full_coverage_transform_result_cache_cache_residual_results =
            _gpu_cache_full_coverage_residual_results;
        _gpu_full_coverage_transform_result_cache_converged = _converged;
        _gpu_full_coverage_transform_result_cache_fitness_score = _fitness_score;
        _gpu_full_coverage_transform_result_cache_final_rmse = _final_rmse;
    }

    void invalidateGpuSameBufferIdentityResultCache()
    {
        _gpu_same_buffer_identity_result_cache_cloud = nullptr;
        _gpu_same_buffer_identity_result_cache_points = nullptr;
        _gpu_same_buffer_identity_result_cache_points_version = 0;
        _gpu_same_buffer_identity_result_cache_point_count = 0;
    }

    void invalidateGpuExactIdentityResultCache()
    {
        _gpu_exact_identity_result_cache_source = nullptr;
        _gpu_exact_identity_result_cache_target = nullptr;
        _gpu_exact_identity_result_cache_source_points = nullptr;
        _gpu_exact_identity_result_cache_target_points = nullptr;
        _gpu_exact_identity_result_cache_source_points_version = 0;
        _gpu_exact_identity_result_cache_target_points_version = 0;
        _gpu_exact_identity_result_cache_source_count = 0;
        _gpu_exact_identity_result_cache_target_count = 0;
    }

    void invalidateGpuFullCoverageTransformResultCache()
    {
        _gpu_full_coverage_transform_result_cache_source = nullptr;
        _gpu_full_coverage_transform_result_cache_target = nullptr;
        _gpu_full_coverage_transform_result_cache_source_points = nullptr;
        _gpu_full_coverage_transform_result_cache_target_points = nullptr;
        _gpu_full_coverage_transform_result_cache_source_points_version = 0;
        _gpu_full_coverage_transform_result_cache_target_points_version = 0;
        _gpu_full_coverage_transform_result_cache_source_count = 0;
        _gpu_full_coverage_transform_result_cache_target_count = 0;
        _gpu_full_coverage_transform_result_cache_max_corr_dist = Scalar(0);
        _gpu_full_coverage_transform_result_cache_max_iter = 0;
        _gpu_full_coverage_transform_result_cache_eps = Scalar(0);
        _gpu_full_coverage_transform_result_cache_min_fitness_score = Scalar(0);
        _gpu_full_coverage_transform_result_cache_assume_ordered = false;
        _gpu_full_coverage_transform_result_cache_assume_ordered_after_same_index_step = false;
        _gpu_full_coverage_transform_result_cache_probe_exact = false;
        _gpu_full_coverage_transform_result_cache_probe_transformed_exact = false;
        _gpu_full_coverage_transform_result_cache_compute_final_metrics = false;
        _gpu_full_coverage_transform_result_cache_cache_residual_results = false;
        _gpu_full_coverage_transform_result_cache_converged = false;
        _gpu_full_coverage_transform_result_cache_fitness_score = Scalar(0);
        _gpu_full_coverage_transform_result_cache_final_rmse = std::numeric_limits<Scalar>::infinity();
        invalidateGpuFullCoverageTransformOutputCache();
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    writeGpuIdentitySourceOutput(
        PointCloudType& output,
        int source_count,
        const Scalar* source_points,
        bool output_aliases_target)
    {
        if (gpuOutputAlreadyContainsIdentitySource(output, source_count, source_points))
        {
            return;
        }
        if (gpuOutputAlreadyContainsCurrentPoints(output, source_count, source_points))
        {
            markGpuIdentityOutputCache(output, source_count, source_points);
            return;
        }

        Scalar* output_points = prepareGpuOutputPointBuffer(output, source_count);
        if (output_points != source_points)
        {
            if (output_aliases_target)
            {
                invalidateGpuTargetWorkspaceCache();
            }
#ifdef PLAPOINT_ENABLE_TESTING
            ++_gpu_output_device_to_device_copy_async_count;
#endif
            PLAPOINT_CHECK_CUDA(cudaMemcpyAsync(
                output_points,
                source_points,
                static_cast<std::size_t>(source_count) * 3u * sizeof(Scalar),
                cudaMemcpyDeviceToDevice,
                0));
        }
        markGpuIdentityOutputCache(output, source_count, source_points);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    writeGpuFullCoverageTransformOutput(
        PointCloudType& output,
        int source_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points,
        bool output_aliases_target)
    {
        if (gpuFullCoverageTransformOutputCacheMatches(
                output,
                source_count,
                target_count,
                source_points,
                target_points))
        {
            return;
        }

        Scalar* output_points = prepareGpuOutputPointBuffer(output, source_count);
        if (output_aliases_target)
        {
            invalidateGpuTargetWorkspaceCache();
        }
        gpu::transformPointsColumnMajorAsync(
            _gpu_T_acc->data(),
            source_points,
            source_count,
            output_points,
            0);
        invalidateGpuIdentityOutputCache();
        if (output_aliases_target)
        {
            invalidateGpuFullCoverageTransformOutputCache();
        }
        else
        {
            markGpuFullCoverageTransformOutputCache(output, source_count, source_points, target_points);
        }
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuOutputAlreadyContainsIdentitySource(
        const PointCloudType& output,
        int point_count,
        const Scalar* source_points) const
    {
        return _source->pointCachesReusable() &&
               output.pointCachesReusable() &&
               canReuseGpuOutputPointBuffer(output, point_count) &&
               _gpu_identity_output_cache_output == &output &&
               _gpu_identity_output_cache_point_count == point_count &&
               _gpu_identity_output_cache_source_points == source_points &&
               _gpu_identity_output_cache_source_points_version == _source->pointsVersion() &&
               _gpu_identity_output_cache_output_points == output.points().data() &&
               _gpu_identity_output_cache_output_points_version == output.pointsVersion();
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    markGpuIdentityOutputCache(
        const PointCloudType& output,
        int point_count,
        const Scalar* source_points)
    {
        _gpu_identity_output_cache_output = &output;
        _gpu_identity_output_cache_output_points = output.points().data();
        _gpu_identity_output_cache_output_points_version = output.pointsVersion();
        _gpu_identity_output_cache_source_points = source_points;
        _gpu_identity_output_cache_source_points_version = _source->pointsVersion();
        _gpu_identity_output_cache_point_count = point_count;
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, bool>
    gpuFullCoverageTransformOutputCacheMatches(
        const PointCloudType& output,
        int point_count,
        int target_count,
        const Scalar* source_points,
        const Scalar* target_points) const
    {
        return _source->pointCachesReusable() &&
               _target->pointCachesReusable() &&
               output.pointCachesReusable() &&
               canReuseGpuOutputPointBuffer(output, point_count) &&
               _gpu_full_coverage_transform_output_cache_output == &output &&
               _gpu_full_coverage_transform_output_cache_output_points == output.points().data() &&
               _gpu_full_coverage_transform_output_cache_output_points_version == output.pointsVersion() &&
               _gpu_full_coverage_transform_output_cache_source == _source.get() &&
               _gpu_full_coverage_transform_output_cache_target == _target.get() &&
               _gpu_full_coverage_transform_output_cache_source_points == source_points &&
               _gpu_full_coverage_transform_output_cache_target_points == target_points &&
               _gpu_full_coverage_transform_output_cache_source_points_version == _source->pointsVersion() &&
               _gpu_full_coverage_transform_output_cache_target_points_version == _target->pointsVersion() &&
               _gpu_full_coverage_transform_output_cache_point_count == point_count &&
               gpuFullCoverageTransformResultCacheMatches(point_count, target_count, source_points, target_points);
    }

    template <plamatrix::backend::v1::Device D = Dev>
    std::enable_if_t<D == plamatrix::backend::v1::Device::GPU, void>
    markGpuFullCoverageTransformOutputCache(
        const PointCloudType& output,
        int point_count,
        const Scalar* source_points,
        const Scalar* target_points)
    {
        _gpu_full_coverage_transform_output_cache_output = &output;
        _gpu_full_coverage_transform_output_cache_output_points = output.points().data();
        _gpu_full_coverage_transform_output_cache_output_points_version = output.pointsVersion();
        _gpu_full_coverage_transform_output_cache_source = _source.get();
        _gpu_full_coverage_transform_output_cache_target = _target.get();
        _gpu_full_coverage_transform_output_cache_source_points = source_points;
        _gpu_full_coverage_transform_output_cache_target_points = target_points;
        _gpu_full_coverage_transform_output_cache_source_points_version = _source->pointsVersion();
        _gpu_full_coverage_transform_output_cache_target_points_version = _target->pointsVersion();
        _gpu_full_coverage_transform_output_cache_point_count = point_count;
    }

    void invalidateGpuFullCoverageTransformOutputCache()
    {
        _gpu_full_coverage_transform_output_cache_output = nullptr;
        _gpu_full_coverage_transform_output_cache_output_points = nullptr;
        _gpu_full_coverage_transform_output_cache_output_points_version = 0;
        _gpu_full_coverage_transform_output_cache_source = nullptr;
        _gpu_full_coverage_transform_output_cache_target = nullptr;
        _gpu_full_coverage_transform_output_cache_source_points = nullptr;
        _gpu_full_coverage_transform_output_cache_target_points = nullptr;
        _gpu_full_coverage_transform_output_cache_source_points_version = 0;
        _gpu_full_coverage_transform_output_cache_target_points_version = 0;
        _gpu_full_coverage_transform_output_cache_point_count = 0;
    }

    void invalidateGpuIdentityOutputCache()
    {
        _gpu_identity_output_cache_output = nullptr;
        _gpu_identity_output_cache_output_points = nullptr;
        _gpu_identity_output_cache_output_points_version = 0;
        _gpu_identity_output_cache_source_points = nullptr;
        _gpu_identity_output_cache_source_points_version = 0;
        _gpu_identity_output_cache_point_count = 0;
    }

    void reserveGpuPointBuffer(int point_count, std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>>& buffer)
    {
#ifdef PLAPOINT_ENABLE_TESTING
        ++_gpu_point_scratch_reserve_check_count;
#endif
        if (!buffer || buffer->rows() != point_count || buffer->cols() != 3)
        {
            buffer = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(point_count, 3, _source->executionContext());
        }
    }

    void reserveGpuPointScratchBuffer(int point_count,
                                      std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>>& buffer,
                                      int& reserved_point_capacity)
    {
        if (!buffer ||
            buffer->cols() != 3 ||
            buffer->rows() < point_count ||
            !gpuPointScratchBufferReservationMatches(point_count, reserved_point_capacity))
        {
            reserveGpuPointBuffer(point_count, buffer);
            reserved_point_capacity = std::max(reserved_point_capacity, point_count);
        }
    }

    bool gpuPointScratchBufferReservationMatches(int point_count, int reserved_point_capacity) const
    {
        return point_count > 0 && reserved_point_capacity >= point_count;
    }

    void reserveGpuStepTransformBuffer()
    {
        if (_gpu_T_step)
        {
            return;
        }
#ifdef PLAPOINT_ENABLE_TESTING
        ++_gpu_step_transform_reserve_check_count;
#endif
        _gpu_T_step = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(4, 4, _source->executionContext());
    }

    bool gpuAlignmentStepWorkspaceReservationMatches(int source_count) const
    {
        return source_count > 0 && _gpu_alignment_step_workspace_source_capacity >= source_count;
    }

    void reserveGpuAlignmentStepWorkspaceStorage(
        gpu::IcpCorrespondenceStatsWorkspace& workspace,
        int source_count)
    {
        if constexpr (std::is_same_v<Scalar, float>)
        {
            workspace.reserveFloatAlignmentStep(source_count);
        }
        else
        {
            workspace.reserveDoubleAlignmentStep(source_count);
        }
    }

    void reserveGpuAlignmentStepWorkspace(int source_count)
    {
        if (gpuAlignmentStepWorkspaceReservationMatches(source_count))
        {
            return;
        }
        reserveGpuAlignmentStepWorkspaceStorage(_gpu_stats_workspace, source_count);
        _gpu_alignment_step_workspace_source_capacity =
            std::max(_gpu_alignment_step_workspace_source_capacity, source_count);
    }

    void reserveGpuStatsAndStepWorkspace(
        gpu::IcpCorrespondenceStatsWorkspace& workspace,
        int source_count)
    {
        workspace.reserveStatsAndStep(source_count);
    }

    void reserveGpuResidualStatsWorkspace(
        gpu::IcpCorrespondenceStatsWorkspace& workspace,
        int source_count)
    {
        workspace.reserveResidualStats(source_count);
    }

    static constexpr int gpuTargetSpatialGridMinTargetCount()
    {
        return 128;
    }

    bool gpuTargetSpatialGridWorkspaceReservationMatches(int target_count) const
    {
        return target_count > 0 && _gpu_stats_workspace.targetSpatialGridCapacity() >= target_count;
    }

    void reserveGpuTargetSpatialGridWorkspace(int target_count)
    {
        if (target_count < gpuTargetSpatialGridMinTargetCount() ||
            gpuTargetSpatialGridWorkspaceReservationMatches(target_count))
        {
            return;
        }
        _gpu_stats_workspace.template reserveTargetSpatialGridForScalar<Scalar>(target_count);
    }

    void reserveGpuAccumulatedTransformBuffer()
    {
        if (_gpu_T_acc)
        {
            return;
        }
#ifdef PLAPOINT_ENABLE_TESTING
        ++_gpu_accumulated_transform_reserve_check_count;
#endif
        _gpu_T_acc = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(4, 4, _source->executionContext());
    }

    void reserveGpuNextTransformBuffer()
    {
        if (_gpu_next_T_acc)
        {
            return;
        }
#ifdef PLAPOINT_ENABLE_TESTING
        ++_gpu_next_transform_reserve_check_count;
#endif
        _gpu_next_T_acc = std::make_unique<plamatrix::backend::v1::ResidentMatrix<Scalar>>(4, 4, _source->executionContext());
    }

    template <typename GpuStats>
    void updateResidualMetricsFromGpuStats(const GpuStats& stats, int source_count)
    {
#if defined(PLAPOINT_WITH_CUDA) && defined(PLAPOINT_ENABLE_TESTING)
        ++_gpu_metric_update_count;
#endif
        if (stats.active_count <= 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
            return;
        }
        if (!std::isfinite(stats.residual_sq_sum))
        {
            throw std::runtime_error("ICP: residual distance is not finite");
        }

        const double rmse = std::sqrt(stats.residual_sq_sum / static_cast<double>(stats.active_count));
        _fitness_score = static_cast<Scalar>(stats.active_count) / static_cast<Scalar>(source_count);
        _final_rmse = metricScalarFromDouble(rmse);
    }

    void updateResidualMetricsFromActiveCountAndResidualSqSum(
        int active_count,
        int source_count,
        double residual_sq_sum)
    {
#if defined(PLAPOINT_WITH_CUDA) && defined(PLAPOINT_ENABLE_TESTING)
        ++_gpu_metric_update_count;
#endif
        if (active_count <= 0)
        {
            _fitness_score = Scalar(0);
            _final_rmse = std::numeric_limits<Scalar>::infinity();
            return;
        }
        if (!std::isfinite(residual_sq_sum))
        {
            throw std::runtime_error("ICP: residual distance is not finite");
        }
        const double rmse = std::sqrt(residual_sq_sum / static_cast<double>(active_count));
        _fitness_score = static_cast<Scalar>(active_count) / static_cast<Scalar>(source_count);
        _final_rmse = metricScalarFromDouble(rmse);
    }

    static void validateGpuStepTransformStatsInput(
        const gpu::IcpCorrespondenceStats<Scalar>& stats)
    {
        const double max_scalar = static_cast<double>(std::numeric_limits<Scalar>::max());
        for (int c = 0; c < 3; ++c)
        {
            if (!std::isfinite(stats.src_centroid[c]) || std::abs(stats.src_centroid[c]) > max_scalar ||
                !std::isfinite(stats.tgt_centroid[c]) || std::abs(stats.tgt_centroid[c]) > max_scalar)
            {
                throw std::runtime_error("ICP: correspondence centroid is not representable");
            }
        }
        for (int idx = 0; idx < 9; ++idx)
        {
            if (!std::isfinite(stats.cross_covariance[idx]) ||
                std::abs(stats.cross_covariance[idx]) > max_scalar)
            {
                throw std::runtime_error("ICP: cross-covariance is not representable");
            }
        }
    }

#endif

    static plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> identity4x4()
    {
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> I(4, 4);
        I.setZero();
        I(0, 0) = 1;
        I(1, 1) = 1;
        I(2, 2) = 1;
        I(3, 3) = 1;
        return I;
    }

    static plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>
    copyCpuMatrix(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& matrix)
    {
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> copy(matrix.rows(), matrix.cols());
        for (plamatrix::Index i = 0; i < matrix.rows(); ++i)
            for (plamatrix::Index j = 0; j < matrix.cols(); ++j)
                copy(i, j) = matrix(i, j);
        return copy;
    }

    static plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>
    multiply4x4(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& A,
                const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& B)
    {
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> C(4, 4);
        C.setZero();
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                double sum = 0.0;
                for (int k = 0; k < 4; ++k)
                {
                    sum += static_cast<double>(A(i, k)) * static_cast<double>(B(k, j));
                }
                C(i, j) = finiteScalarFromDouble(sum, "ICP: accumulated transform is not representable");
            }
        }
        return C;
    }

    static void
    validateFinitePointMatrix(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& points,
                              const char* message)
    {
        for (plamatrix::Index r = 0; r < points.rows(); ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                if (!std::isfinite(points(r, c)))
                {
                    throw std::invalid_argument(message);
                }
            }
        }
    }

    static void
    validateTransformMatrix(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& transform,
                            const char* message)
    {
        if (transform.rows() != 4 || transform.cols() != 4)
        {
            throw std::invalid_argument(message);
        }
        for (plamatrix::Index r = 0; r < transform.rows(); ++r)
        {
            for (plamatrix::Index c = 0; c < transform.cols(); ++c)
            {
                if (!std::isfinite(transform(r, c)))
                {
                    throw std::invalid_argument(message);
                }
            }
        }
    }

    static Scalar rotationAngleFromMatrix(Scalar r00, Scalar r11, Scalar r22)
    {
        const double cos_angle = std::clamp(
            (static_cast<double>(r00) + static_cast<double>(r11) + static_cast<double>(r22) - 1.0) * 0.5,
            -1.0,
            1.0);
        return static_cast<Scalar>(std::acos(cos_angle));
    }

    static bool hasNonCollinearGeometry(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& points,
                                        const std::vector<int>& active_indices)
    {
        if (active_indices.size() < 3)
        {
            return false;
        }

        long double coord_scale = 0.0L;
        for (int idx : active_indices)
        {
            for (int c = 0; c < 3; ++c)
            {
                const long double value = static_cast<long double>(points(idx, c));
                if (!std::isfinite(value))
                {
                    return false;
                }
                coord_scale = std::max(coord_scale, std::abs(value));
            }
        }
        if (coord_scale <= 0.0L)
        {
            return false;
        }
        const auto normalized = [&](int idx, int c) -> long double {
            return static_cast<long double>(points(idx, c)) / coord_scale;
        };

        const int axis_a = active_indices.front();
        int axis_b = axis_a;
        long double max_len = 0.0L;
        for (int idx : active_indices)
        {
            const long double dx = normalized(idx, 0) - normalized(axis_a, 0);
            const long double dy = normalized(idx, 1) - normalized(axis_a, 1);
            const long double dz = normalized(idx, 2) - normalized(axis_a, 2);
            const long double len = std::hypot(dx, dy, dz);
            if (std::isfinite(len) && len > max_len)
            {
                max_len = len;
                axis_b = idx;
            }
        }
        if (max_len <= 0.0L)
        {
            return false;
        }

        const long double ax = normalized(axis_b, 0) - normalized(axis_a, 0);
        const long double ay = normalized(axis_b, 1) - normalized(axis_a, 1);
        const long double az = normalized(axis_b, 2) - normalized(axis_a, 2);
        const long double inv_a = 1.0L / max_len;
        const long double anx = ax * inv_a;
        const long double any = ay * inv_a;
        const long double anz = az * inv_a;
        long double max_cross = 0.0L;
        for (int idx : active_indices)
        {
            const long double bx = normalized(idx, 0) - normalized(axis_a, 0);
            const long double by = normalized(idx, 1) - normalized(axis_a, 1);
            const long double bz = normalized(idx, 2) - normalized(axis_a, 2);
            const long double b_len = std::hypot(bx, by, bz);
            if (!std::isfinite(b_len) || b_len <= 0.0L)
            {
                continue;
            }
            const long double inv_b = 1.0L / b_len;
            const long double bnx = bx * inv_b;
            const long double bny = by * inv_b;
            const long double bnz = bz * inv_b;
            const long double cx = any * bnz - anz * bny;
            const long double cy = anz * bnx - anx * bnz;
            const long double cz = anx * bny - any * bnx;
            max_cross = std::max(max_cross, std::hypot(cx, cy, cz));
        }

        constexpr long double kMinSineAngle = 1.0e-6L;
        return max_cross > kMinSineAngle;
    }

    struct Correspondence
    {
        int source_index = -1;
        int target_index = -1;
        double distance = 0.0;
    };

    void collectCorrespondences(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& source_points,
                                const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& target_points,
                                const search::internal::DeviceKdTree<Scalar, Dev>& tree,
                                const search::internal::DeviceKdTree<Scalar, Dev>* reciprocal_tree,
                                std::vector<int>& corr,
                                std::vector<int>& active_indices) const
    {
        const int n = static_cast<int>(source_points.rows());
        plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> queries(n, 3);
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c)
                queries(i, c) = source_points(i, c);

        auto all_nn = tree.batchNearestKSearch(queries, 1);
        std::vector<Correspondence> candidates;
        candidates.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
        {
            if (all_nn[static_cast<std::size_t>(i)].empty())
            {
                continue;
            }

            const int j = all_nn[static_cast<std::size_t>(i)][0];
            if (j < 0 || j >= target_points.rows())
            {
                continue;
            }
            const double dx = static_cast<double>(source_points(i, 0)) - static_cast<double>(target_points(j, 0));
            const double dy = static_cast<double>(source_points(i, 1)) - static_cast<double>(target_points(j, 1));
            const double dz = static_cast<double>(source_points(i, 2)) - static_cast<double>(target_points(j, 2));
            if (withinMaxCorrespondenceDistance(dx, dy, dz))
            {
                if (reciprocal_tree && !isReciprocalCorrespondence(source_points, target_points, *reciprocal_tree, i, j))
                {
                    continue;
                }
                candidates.push_back({i, j, std::hypot(dx, std::hypot(dy, dz))});
            }
        }

        if (_use_one_to_one_correspondences)
        {
            applyOneToOneCorrespondenceRejection(candidates);
        }
        if (_trimmed_overlap_ratio < Scalar(1))
        {
            applyTrimmedOverlapRejection(candidates, n);
        }

        std::sort(candidates.begin(), candidates.end(), [](const Correspondence& a, const Correspondence& b) {
            return a.source_index < b.source_index;
        });
        for (const auto& candidate : candidates)
        {
            corr[static_cast<std::size_t>(candidate.source_index)] = candidate.target_index;
            active_indices.push_back(candidate.source_index);
        }
    }

    void
    prepareReciprocalSearchTree(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& source_points,
                                std::shared_ptr<PointCloudType>& source_cloud,
                                std::shared_ptr<search::internal::DeviceKdTree<Scalar, Dev>>& source_tree) const
    {
        if (!_use_reciprocal_correspondences)
        {
            return;
        }

        auto source_points_copy = copyCpuMatrix(source_points);
        if constexpr (Dev == plamatrix::backend::v1::Device::CPU)
        {
            source_cloud = std::make_shared<PointCloudType>(std::move(source_points_copy));
        }
        else
        {
            source_cloud = std::make_shared<PointCloudType>(
                plamatrix::backend::v1::ResidentMatrix<Scalar>::copyFrom(source_points_copy, _source->executionContext()),
                _source->executionContext());
        }
        source_tree = std::make_shared<search::internal::DeviceKdTree<Scalar, Dev>>();
        source_tree->setInputCloud(source_cloud);
        source_tree->build();
    }

    bool
    isReciprocalCorrespondence(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& source_points,
                               const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& target_points,
                               const search::internal::DeviceKdTree<Scalar, Dev>& reciprocal_tree,
                               int source_index,
                               int target_index) const
    {
        (void)source_points;
        plamatrix::Matrix<Scalar, 3, 1> target_query{
            target_points(target_index, 0),
            target_points(target_index, 1),
            target_points(target_index, 2)
        };
        const auto nearest_source = reciprocal_tree.nearestKSearch(target_query, 1);
        return !nearest_source.empty() && nearest_source.front() == source_index;
    }

    void applyOneToOneCorrespondenceRejection(std::vector<Correspondence>& candidates) const
    {
        std::sort(candidates.begin(), candidates.end(), [](const Correspondence& a, const Correspondence& b) {
            if (a.target_index != b.target_index) return a.target_index < b.target_index;
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.source_index < b.source_index;
        });

        std::vector<Correspondence> filtered;
        filtered.reserve(candidates.size());
        int last_target = -1;
        for (const auto& candidate : candidates)
        {
            if (candidate.target_index == last_target)
            {
                continue;
            }
            filtered.push_back(candidate);
            last_target = candidate.target_index;
        }
        candidates.swap(filtered);
    }

    void applyTrimmedOverlapRejection(std::vector<Correspondence>& candidates, int source_count) const
    {
        const double desired_product =
            static_cast<double>(source_count) * static_cast<double>(_trimmed_overlap_ratio);
        const double desired = std::ceil(desired_product - 1.0e-6);
        const std::size_t keep_count = static_cast<std::size_t>(
            std::max(3.0, std::min(desired, static_cast<double>(candidates.size()))));
        if (candidates.size() <= keep_count)
        {
            return;
        }

        std::sort(candidates.begin(), candidates.end(), [](const Correspondence& a, const Correspondence& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.source_index < b.source_index;
        });
        candidates.resize(keep_count);
    }

    void updateResidualMetrics(const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& source_points,
                               const plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic>& target_points,
                               const std::vector<int>& corr,
                               const std::vector<int>& active_indices,
                               int source_count)
    {
        double scale = 0.0;
        double scaled_sq_sum = 0.0;
        for (int i : active_indices)
        {
            const int j = corr[static_cast<std::size_t>(i)];
            const double dx = static_cast<double>(source_points(i, 0)) - static_cast<double>(target_points(j, 0));
            const double dy = static_cast<double>(source_points(i, 1)) - static_cast<double>(target_points(j, 1));
            const double dz = static_cast<double>(source_points(i, 2)) - static_cast<double>(target_points(j, 2));
            const double dist = std::hypot(dx, dy, dz);
            if (!std::isfinite(dist))
            {
                throw std::runtime_error("ICP: residual distance is not finite");
            }
            if (dist == 0.0)
            {
                continue;
            }
            if (dist > scale)
            {
                const double ratio = scale / dist;
                scaled_sq_sum = scaled_sq_sum * ratio * ratio + 1.0;
                scale = dist;
            }
            else
            {
                const double ratio = dist / scale;
                scaled_sq_sum += ratio * ratio;
            }
        }
        const double rmse = (scale == 0.0)
            ? 0.0
            : scale * std::sqrt(scaled_sq_sum / static_cast<double>(active_indices.size()));
        _fitness_score = static_cast<Scalar>(active_indices.size()) / static_cast<Scalar>(source_count);
        _final_rmse = metricScalarFromDouble(rmse);
    }

    bool withinMaxCorrespondenceDistance(double dx, double dy, double dz) const
    {
        const double dist = std::hypot(dx, dy, dz);
        if (!std::isfinite(dist))
        {
            return false;
        }
        if (!std::isfinite(_max_corr_dist))
        {
            return true;
        }
        return dist <= static_cast<double>(_max_corr_dist);
    }

    static int checkedInt(std::size_t value, const char* message)
    {
        if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::overflow_error(message);
        }
        return static_cast<int>(value);
    }

    static Scalar finiteScalarFromDouble(double value, const char* message)
    {
        if (!std::isfinite(value) ||
            std::abs(value) > static_cast<double>(std::numeric_limits<Scalar>::max()))
        {
            throw std::runtime_error(message);
        }
        return static_cast<Scalar>(value);
    }

    static Scalar metricScalarFromDouble(double value)
    {
        const Scalar max_value = std::numeric_limits<Scalar>::max();
        if (!std::isfinite(value) || value >= static_cast<double>(max_value))
        {
            return max_value;
        }
        return static_cast<Scalar>(value);
    }

    std::shared_ptr<const PointCloudType> _source;
    std::shared_ptr<const PointCloudType> _target;
    int _max_iter = 50;
    Scalar _eps = Scalar(1e-6);
    Scalar _rotation_eps = Scalar(0);
    Scalar _euclidean_fitness_eps = Scalar(0);
    bool _squared_convergence = false;
    Scalar _max_corr_dist = std::numeric_limits<Scalar>::infinity();
    Scalar _min_fitness_score = Scalar(0);
    bool _use_reciprocal_correspondences = false;
    bool _use_one_to_one_correspondences = false;
    Scalar _trimmed_overlap_ratio = Scalar(1);
    bool _compute_final_metrics = true;
    Scalar _fitness_score = Scalar(0);
    Scalar _final_rmse = std::numeric_limits<Scalar>::infinity();
    mutable plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> _final_T;
    mutable bool _final_T_cpu_valid = false;
#ifdef PLAPOINT_WITH_CUDA
    gpu::IcpCorrespondenceStatsWorkspace _gpu_stats_workspace;
    gpu::IcpCorrespondenceStatsWorkspace _gpu_terminal_stats_workspace;
    gpu::IcpCorrespondenceStatsWorkspace _gpu_final_stats_workspace;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _gpu_T_acc;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _gpu_next_T_acc;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _gpu_T_step;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _gpu_points_a;
    std::unique_ptr<plamatrix::backend::v1::ResidentMatrix<Scalar>> _gpu_points_b;
    int _gpu_points_a_point_capacity = 0;
    int _gpu_points_b_point_capacity = 0;
    int _gpu_alignment_step_workspace_source_capacity = 0;
    const void* _gpu_target_cache_points = nullptr;
    std::uint64_t _gpu_target_cache_points_version = 0;
    const PointCloudType* _gpu_identity_output_cache_output = nullptr;
    const Scalar* _gpu_identity_output_cache_output_points = nullptr;
    std::uint64_t _gpu_identity_output_cache_output_points_version = 0;
    const Scalar* _gpu_identity_output_cache_source_points = nullptr;
    std::uint64_t _gpu_identity_output_cache_source_points_version = 0;
    int _gpu_identity_output_cache_point_count = 0;
    const PointCloudType* _gpu_same_buffer_identity_result_cache_cloud = nullptr;
    const Scalar* _gpu_same_buffer_identity_result_cache_points = nullptr;
    std::uint64_t _gpu_same_buffer_identity_result_cache_points_version = 0;
    int _gpu_same_buffer_identity_result_cache_point_count = 0;
    const PointCloudType* _gpu_exact_identity_result_cache_source = nullptr;
    const PointCloudType* _gpu_exact_identity_result_cache_target = nullptr;
    const Scalar* _gpu_exact_identity_result_cache_source_points = nullptr;
    const Scalar* _gpu_exact_identity_result_cache_target_points = nullptr;
    std::uint64_t _gpu_exact_identity_result_cache_source_points_version = 0;
    std::uint64_t _gpu_exact_identity_result_cache_target_points_version = 0;
    int _gpu_exact_identity_result_cache_source_count = 0;
    int _gpu_exact_identity_result_cache_target_count = 0;
    const PointCloudType* _gpu_full_coverage_transform_result_cache_source = nullptr;
    const PointCloudType* _gpu_full_coverage_transform_result_cache_target = nullptr;
    const Scalar* _gpu_full_coverage_transform_result_cache_source_points = nullptr;
    const Scalar* _gpu_full_coverage_transform_result_cache_target_points = nullptr;
    std::uint64_t _gpu_full_coverage_transform_result_cache_source_points_version = 0;
    std::uint64_t _gpu_full_coverage_transform_result_cache_target_points_version = 0;
    int _gpu_full_coverage_transform_result_cache_source_count = 0;
    int _gpu_full_coverage_transform_result_cache_target_count = 0;
    Scalar _gpu_full_coverage_transform_result_cache_max_corr_dist = Scalar(0);
    int _gpu_full_coverage_transform_result_cache_max_iter = 0;
    Scalar _gpu_full_coverage_transform_result_cache_eps = Scalar(0);
    Scalar _gpu_full_coverage_transform_result_cache_min_fitness_score = Scalar(0);
    bool _gpu_full_coverage_transform_result_cache_assume_ordered = false;
    bool _gpu_full_coverage_transform_result_cache_assume_ordered_after_same_index_step = false;
    bool _gpu_full_coverage_transform_result_cache_probe_exact = false;
    bool _gpu_full_coverage_transform_result_cache_probe_transformed_exact = false;
    bool _gpu_full_coverage_transform_result_cache_compute_final_metrics = false;
    bool _gpu_full_coverage_transform_result_cache_cache_residual_results = false;
    bool _gpu_full_coverage_transform_result_cache_converged = false;
    Scalar _gpu_full_coverage_transform_result_cache_fitness_score = Scalar(0);
    Scalar _gpu_full_coverage_transform_result_cache_final_rmse = std::numeric_limits<Scalar>::infinity();
    const PointCloudType* _gpu_full_coverage_transform_output_cache_output = nullptr;
    const Scalar* _gpu_full_coverage_transform_output_cache_output_points = nullptr;
    std::uint64_t _gpu_full_coverage_transform_output_cache_output_points_version = 0;
    const PointCloudType* _gpu_full_coverage_transform_output_cache_source = nullptr;
    const PointCloudType* _gpu_full_coverage_transform_output_cache_target = nullptr;
    const Scalar* _gpu_full_coverage_transform_output_cache_source_points = nullptr;
    const Scalar* _gpu_full_coverage_transform_output_cache_target_points = nullptr;
    std::uint64_t _gpu_full_coverage_transform_output_cache_source_points_version = 0;
    std::uint64_t _gpu_full_coverage_transform_output_cache_target_points_version = 0;
    int _gpu_full_coverage_transform_output_cache_point_count = 0;
    bool _final_T_gpu_valid = false;
    bool _gpu_assume_ordered_correspondences = false;
    bool _gpu_assume_ordered_correspondences_after_same_index_step = false;
    bool _gpu_probe_exact_pointwise_on_finite_radius = false;
    bool _gpu_probe_transformed_exact_pointwise_on_cache_hit = false;
    bool _gpu_cache_full_coverage_residual_results = false;
#ifdef PLAPOINT_ENABLE_TESTING
    int _gpu_step_transform_reserve_check_count = 0;
    int _gpu_accumulated_transform_reserve_check_count = 0;
    int _gpu_next_transform_reserve_check_count = 0;
    int _gpu_point_scratch_reserve_check_count = 0;
    int _gpu_metric_update_count = 0;
    int _gpu_output_device_to_device_copy_sync_count = 0;
    int _gpu_output_device_to_device_copy_async_count = 0;
#endif
#endif
    bool _converged = false;
};

} // namespace plapoint

#include <plapoint/registration/point_cloud_icp.h>
