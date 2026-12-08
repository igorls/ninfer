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

        // Startup::plan must return std::nullopt (not throw) for Disk/Host-PLE placements when
        // lookup_min_match != 0 so transient VRAM pressure reports the real budget error.
        DeviceContext* unused_device = nullptr;
        for (const auto non_device_placement :
             {models::WeightPlacement::Resident, models::WeightPlacement::ResidentHostPle,
              models::WeightPlacement::HostExperts, models::WeightPlacement::HostExpertsHostPle}) {
            const auto planned =
                startup.plan(*unused_device, options, non_device_placement, 1ULL << 30, 0);
            require(!planned.has_value(),
                    "Startup::plan must return empty for Disk/Host-PLE placement under lookup");
        }
    }

    // 2. Explicit PlePlacement::Disk or PlePlacement::Host + lookup_min_match != 0 must fail fast
    // with a Device-PLE message.
    for (const auto rejected_mode : {PlePlacement::Disk, PlePlacement::Host}) {
        const auto options = lookup_options(rejected_mode, 4);
        bool caught        = false;
        try {
            (void)q4::Startup(reader, reader, options, Device::cuda(0));
        } catch (const std::invalid_argument& e) {
            caught = true;
            const std::string_view msg(e.what());
            require(msg.find("Resident Device PLE") != std::string_view::npos &&
                        msg.find("[1,16]") == std::string_view::npos,
                    "Disk/Host PLE lookup error must explain Resident Device PLE requirement");
        }
        require(caught, "PlePlacement::Disk/Host with lookup_min_match != 0 must fail fast");
    }

    // 3. Auto + lookup_min_match == 0 offers ResidentDevicePle -> ResidentHostPle -> Resident.
    {
        const auto options = lookup_options(PlePlacement::Auto, 0);
        q4::Startup startup(reader, reader, options, Device::cuda(0));
        const auto placements = startup.placements();
        require(placements.size() >= 2 &&
                    placements[0].placement == models::WeightPlacement::ResidentDevicePle &&
                    placements[1].placement == models::WeightPlacement::ResidentHostPle,
                "Auto without lookup must prefer ResidentDevicePle then ResidentHostPle");
        require(placements[1].host_bytes > placements[0].host_bytes,
                "ResidentHostPle candidate must charge Host PLE table bytes");
    }

    // 4. Explicit PlePlacement::Host offers only Host-PLE placement(s) and enforces 8 GiB reserve.
    {
        const auto options = lookup_options(PlePlacement::Host, 0);
        q4::Startup startup(reader, reader, options, Device::cuda(0));
        const auto placements = startup.placements();
        require(!placements.empty() &&
                    placements.front().placement == models::WeightPlacement::ResidentHostPle,
                "PlePlacement::Host must offer ResidentHostPle first");
        for (const auto& candidate : placements)
            require(candidate.placement == models::WeightPlacement::ResidentHostPle ||
                        candidate.placement == models::WeightPlacement::HostExpertsHostPle,
                    "PlePlacement::Host must not offer Device or Disk PLE candidates");
        require(startup.profile && startup.profile->ple_placement == q4::ple::Placement::Host,
                "PlePlacement::Host must select the Host PLE profile");
        DeviceContext* unused_device = nullptr;
        const auto starved = startup.plan(*unused_device, options,
                                          models::WeightPlacement::ResidentHostPle, 1ULL << 30,
                                          q4::ple::host::kHostReserveBytes - 1);
        require(!starved.has_value(),
                "ResidentHostPle must refuse planning when Host RAM is below the 8 GiB reserve");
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
