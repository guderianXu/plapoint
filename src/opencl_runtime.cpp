#include <plapoint/opencl/opencl_runtime.h>

#include <plamatrix/backend/v1/opencl_runtime.h>

namespace plapoint
{
namespace opencl
{

std::vector<OpenClDeviceInfo> enumerateOpenClGpuDevices()
{
    std::vector<OpenClDeviceInfo> result;
    for (const auto& device : plamatrix::backend::v1::opencl::enumerateOpenClGpuDevices())
    {
        result.push_back({
            device.index,
            device.name,
            device.vendor,
            device.version,
            device.computeUnits,
            device.unifiedMemory,
            device.available,
            device.compilerAvailable});
    }
    return result;
}

bool hasUsableOpenClDevice() noexcept
{
    return plamatrix::backend::v1::opencl::hasUsableOpenClDevice();
}

void requireUsableOpenClDevice()
{
    plamatrix::backend::v1::opencl::requireUsableOpenClDevice();
}

std::string selectedOpenClDeviceName()
{
    return plamatrix::backend::v1::opencl::selectedOpenClDeviceName();
}

int selectedOpenClDeviceIndex() noexcept
{
    return plamatrix::backend::v1::opencl::selectedOpenClDeviceIndex();
}

} // namespace opencl
} // namespace plapoint
