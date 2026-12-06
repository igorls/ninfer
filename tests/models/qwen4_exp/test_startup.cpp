#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "models/qwen4_exp/startup.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4_exp;
using test::artifact_fixture::rejects;
using test::artifact_fixture::require;

EngineOptions lookup_options(PlePlacement ple_placement, std::uint32_t lookup_min_match) {
    EngineOptions o;
    o.max_context                  = 128;
    o.prefill_chunk                = 128;
    o.max_concurrency              = 1;
    o.use_cuda_graph               = true;
    o.ple_placement                = ple_placement;
    o.speculative.backend          = SpeculativeBackend::None;
    o.speculative.draft_tokens     = 0;
    o.speculative.lookup_min_match = lookup_min_match;
    return o;
}

void verify_device_ple_artifact(const std::filesystem::path& path) {
    artifact::Reader reader(path);

    // 1. Auto + lookup_min_match != 0: Device PLE is mandatory; Disk-PLE placements are omitted.
    {
        const auto options = lookup_options(PlePlacement::Auto, 4);
        q4::Startup startup(reader, reader, options, Device::cuda(0));
        const auto placements = startup.placements();
        require(placements.size() == 1 &&
                    placements.front().placement == models::WeightPlacement::ResidentDevicePle,
                "lookup_min_match != 0 must offer only ResidentDevicePle");
        require(startup.profile && startup.profile->ple_placement == q4::ple::Placement::Device,
                "lookup_min_match != 0 must select the device PLE profile");

        // Startup::plan must return std::nullopt (not throw) for Disk-PLE placements when
        // lookup_min_match != 0 so transient VRAM pressure reports the real budget error.
        DeviceContext* unused_device = nullptr;
        for (const auto disk_placement :
             {models::WeightPlacement::Resident, models::WeightPlacement::HostExperts}) {
            const auto planned =
                startup.plan(*unused_device, options, disk_placement, 1ULL << 30, 0);
            require(!planned.has_value(),
                    "Startup::plan must return empty for Disk-PLE placement under lookup");
        }
    }

    // 2. Explicit PlePlacement::Disk + lookup_min_match != 0 must fail fast with a Device-PLE message.
    {
        const auto options = lookup_options(PlePlacement::Disk, 4);
        bool caught        = false;
        try {
            (void)q4::Startup(reader, reader, options, Device::cuda(0));
        } catch (const std::invalid_argument& e) {
            caught = true;
            const std::string_view msg(e.what());
            require(msg.find("Resident Device PLE") != std::string_view::npos &&
                        msg.find("[1,16]") == std::string_view::npos,
                    "Disk PLE lookup error must explain Resident Device PLE requirement");
        }
        require(caught, "PlePlacement::Disk with lookup_min_match != 0 must fail fast");
    }

    // 3. Auto + lookup_min_match == 0 still offers ResidentDevicePle (and Disk-PLE if supported).
    {
        const auto options = lookup_options(PlePlacement::Auto, 0);
        q4::Startup startup(reader, reader, options, Device::cuda(0));
        const auto placements = startup.placements();
        require(!placements.empty() &&
                    placements.front().placement == models::WeightPlacement::ResidentDevicePle,
                "Auto without lookup must still prefer ResidentDevicePle");
    }
}

void verify_non_device_ple_artifact(const std::filesystem::path& path) {
    artifact::Reader reader(path);
    const auto options = lookup_options(PlePlacement::Auto, 4);
    bool caught        = false;
    try {
        (void)q4::Startup(reader, reader, options, Device::cuda(0));
    } catch (const std::invalid_argument& e) {
        caught = true;
        const std::string_view msg(e.what());
        require(msg.find("Resident Device PLE") != std::string_view::npos &&
                    msg.find("[1,16]") == std::string_view::npos,
                "non-device-PLE lookup error must explain Resident Device PLE requirement");
    }
    require(caught, "lookup_min_match != 0 must fail fast when artifact lacks device PLE support");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: ninfer_qwen4_exp_startup_test <device_ple.ninfer> "
                         "<disk_only_ple.ninfer>\n";
            return 2;
        }
        verify_device_ple_artifact(argv[1]);
        verify_non_device_ple_artifact(argv[2]);
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen4_exp startup test failed: " << error.what() << '\n';
        return 1;
    }
}
