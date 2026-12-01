#include <gtest/gtest.h>
#include <plapoint/core/point_cloud.h>
#include <plamatrix/plamatrix.h>
#include <plamatrix/backend/v1/device.h>

#ifdef PLAPOINT_WITH_CUDA
#include <plapoint/gpu/cuda_check.h>
#endif

static bool hasCudaDevice()
{
#ifdef PLAPOINT_WITH_CUDA
    return plapoint::gpu::hasUsableCudaDevice();
#else
    return false;
#endif
}

TEST(PointCloudTest, OptionalNormals)
{
    using Scalar = float;
    plapoint::internal::DeviceCloud<Scalar, plamatrix::backend::v1::Device::CPU> cloud(10);
    EXPECT_FALSE(cloud.hasNormals());

    plamatrix::Matrix<Scalar, plamatrix::Dynamic, plamatrix::Dynamic> n(10, 3);
    n.setConstant(1.0f);
    cloud.setNormals(std::move(n));
    EXPECT_TRUE(cloud.hasNormals());
    EXPECT_EQ(cloud.normals()->rows(), 10);
    EXPECT_FLOAT_EQ(cloud.normals()->operator()(0, 0), 1.0f);
}

TEST(PointCloudTest, NormalsWrongSize)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(5);
    plamatrix::MatrixXf bad(3, 3);
    bad.setConstant(0);
    EXPECT_THROW(cloud.setNormals(bad), std::runtime_error);
}

TEST(PointCloudTest, NormalsWrongColumnCount)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(5);
    plamatrix::MatrixXf bad(5, 2);
    bad.setConstant(0);

    EXPECT_THROW(cloud.setNormals(bad), std::runtime_error);
}
