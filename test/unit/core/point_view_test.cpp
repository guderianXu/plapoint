#include <gtest/gtest.h>
#include <plapoint/core/point_cloud.h>
#include <plamatrix/plamatrix.h>
#include <plamatrix/backend/v1/device.h>

TEST(PointViewTest, AccessXYZ)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);
    cloud.points().operator()(0, 0) = 1.0f;
    cloud.points().operator()(0, 1) = 2.0f;
    cloud.points().operator()(0, 2) = 3.0f;

    auto pt = cloud[0];
    EXPECT_FLOAT_EQ(pt.x(), 1.0f);
    EXPECT_FLOAT_EQ(pt.y(), 2.0f);
    EXPECT_FLOAT_EQ(pt.z(), 3.0f);
}

TEST(PointViewTest, AccessColors)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);
    plamatrix::Matrix<uint8_t, plamatrix::Dynamic, plamatrix::Dynamic> colors(3, 3);
    colors.operator()(0, 0) = 10;
    colors.operator()(0, 1) = 20;
    colors.operator()(0, 2) = 30;
    cloud.setColors(std::move(colors));

    auto pt = cloud[0];
    EXPECT_EQ(pt.r(), 10);
    EXPECT_EQ(pt.g(), 20);
    EXPECT_EQ(pt.b(), 30);
}

TEST(PointViewTest, AccessIntensity)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);
    plamatrix::Matrix<std::uint16_t, plamatrix::Dynamic, plamatrix::Dynamic> intensities(3, 1);
    intensities.operator()(0, 0) = 42;
    cloud.setIntensities(std::move(intensities));

    auto pt = cloud[0];
    EXPECT_EQ(pt.intensity(), 42);
}

TEST(PointViewTest, AccessNormals)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);
    plamatrix::MatrixXf normals(3, 3);
    normals.operator()(0, 0) = 0.0f;
    normals.operator()(0, 1) = 0.0f;
    normals.operator()(0, 2) = 1.0f;
    cloud.setNormals(std::move(normals));

    auto pt = cloud[0];
    EXPECT_FLOAT_EQ(pt.nx(), 0.0f);
    EXPECT_FLOAT_EQ(pt.ny(), 0.0f);
    EXPECT_FLOAT_EQ(pt.nz(), 1.0f);
}

TEST(PointViewTest, AccessTextureCoords)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);
    plamatrix::MatrixXf tex(3, 2);
    tex.operator()(0, 0) = 0.25f;
    tex.operator()(0, 1) = 0.75f;
    cloud.setTextureCoords(std::move(tex));

    auto pt = cloud[0];
    EXPECT_FLOAT_EQ(pt.u(), 0.25f);
    EXPECT_FLOAT_EQ(pt.v(), 0.75f);
}

TEST(PointViewTest, AccessNamedScalarFields)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(2);
    plamatrix::MatrixXf fields(2, 1);
    fields.operator()(0, 0) = 0.25f;
    fields.operator()(1, 0) = 0.75f;
    cloud.setScalarFields({"error"}, std::move(fields));

    EXPECT_FLOAT_EQ(cloud[1].scalar("error"), 0.75f);
    EXPECT_THROW((void)cloud[0].scalar("missing"), std::runtime_error);
}

TEST(PointViewTest, RejectsFaceIndexedTextureCoords)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);

    plamatrix::MatrixXf tex(4, 2);
    tex.operator()(0, 0) = 0.0f;
    tex.operator()(0, 1) = 0.0f;
    tex.operator()(1, 0) = 1.0f;
    tex.operator()(1, 1) = 0.0f;
    tex.operator()(2, 0) = 0.0f;
    tex.operator()(2, 1) = 1.0f;
    tex.operator()(3, 0) = 1.0f;
    tex.operator()(3, 1) = 1.0f;
    cloud.setTextureCoords(std::move(tex));

    plamatrix::Matrix<int, plamatrix::Dynamic, plamatrix::Dynamic> faces(1, 3);
    faces.operator()(0, 0) = 0;
    faces.operator()(0, 1) = 1;
    faces.operator()(0, 2) = 2;
    cloud.setFaces(std::move(faces));

    plamatrix::Matrix<int, plamatrix::Dynamic, plamatrix::Dynamic> face_texture_indices(1, 3);
    face_texture_indices.operator()(0, 0) = 0;
    face_texture_indices.operator()(0, 1) = 1;
    face_texture_indices.operator()(0, 2) = 3;
    cloud.setFaceTextureIndices(std::move(face_texture_indices));

    auto pt = cloud[2];
    EXPECT_THROW((void)pt.u(), std::runtime_error);
    EXPECT_THROW((void)pt.v(), std::runtime_error);
}

TEST(PointViewTest, AccessPointTextureCoordsWhenFaceTextureIndicesAreIdentity)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(3);

    plamatrix::MatrixXf tex(3, 2);
    tex.operator()(0, 0) = 0.0f;
    tex.operator()(0, 1) = 0.0f;
    tex.operator()(1, 0) = 0.25f;
    tex.operator()(1, 1) = 0.75f;
    tex.operator()(2, 0) = 1.0f;
    tex.operator()(2, 1) = 1.0f;
    cloud.setTextureCoords(std::move(tex));

    plamatrix::Matrix<int, plamatrix::Dynamic, plamatrix::Dynamic> faces(1, 3);
    faces.operator()(0, 0) = 0;
    faces.operator()(0, 1) = 1;
    faces.operator()(0, 2) = 2;
    cloud.setFaces(std::move(faces));

    plamatrix::Matrix<int, plamatrix::Dynamic, plamatrix::Dynamic> face_texture_indices(1, 3);
    face_texture_indices.operator()(0, 0) = 0;
    face_texture_indices.operator()(0, 1) = 1;
    face_texture_indices.operator()(0, 2) = 2;
    cloud.setFaceTextureIndices(std::move(face_texture_indices));

    auto pt = cloud[1];
    EXPECT_FLOAT_EQ(pt.u(), 0.25f);
    EXPECT_FLOAT_EQ(pt.v(), 0.75f);
}

TEST(PointViewTest, RejectsOutOfRangeIndex)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(1);
    EXPECT_THROW((void)cloud[1], std::out_of_range);
}

TEST(PointViewTest, RejectsMissingOptionalAttributes)
{
    plapoint::internal::DeviceCloud<float, plamatrix::backend::v1::Device::CPU> cloud(1);
    auto pt = cloud[0];

    EXPECT_THROW((void)pt.r(), std::runtime_error);
    EXPECT_THROW((void)pt.intensity(), std::runtime_error);
    EXPECT_THROW((void)pt.nx(), std::runtime_error);
    EXPECT_THROW((void)pt.u(), std::runtime_error);
    EXPECT_THROW((void)pt.scalar("error"), std::runtime_error);
}
