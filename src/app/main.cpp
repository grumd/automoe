// automoe: thin composition root — startup sequence, hardware report, and shutdown on SIGINT/SIGTERM.
#include "app/cli.h"
#include "app/registry.h"
#include "base/cpu.h"
#include "base/log.h"
#include "base/time.h"
#include "engine/engine.h"
#include "gguf/gguf.h"
#include "gpu/device.h"
#include "server/api.h"
#include "server/server.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string link(const am::gpu::PcieLink& l) {
    return l.gen > 0 ? std::format("PCIe {}.0 x{}", l.gen, l.width) : std::string("PCIe link unknown");
}

std::string source(bool from_flag) {
    return from_flag ? "from the flag" : "the default";
}

std::string format_vram_mib(const std::vector<uint64_t>& mibs) {
    std::string out;
    for (size_t i = 0; i < mibs.size(); ++i) {
        if (i > 0)
            out += ',';
        out += std::to_string(mibs[i]);
    }
    out += " MiB";
    return out;
}

int run(int argc, char** argv) {
    // Every thread started from here on inherits the mask; a dedicated thread takes the signals with sigwait.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    am::Result<am::AppConfig> parsed = am::parse_cli(argc, argv);
    if (!parsed) {
        am::log_error("{}", parsed.error().message);
        return 2;
    }
    const am::AppConfig& cfg = parsed.value();
    if (cfg.help) {
        std::fputs(am::cli_usage(), stdout);
        return 0;
    }
    const am::Stopwatch startup;

    am::log_info("automoe {}", AUTOMOE_VERSION);
    const am::CpuInfo cpu = am::detect_cpu();
    am::log_info("cpu: {}, {}, {} cpus, {} cores, L3 {} MiB", cpu.name, am::cpu_isa_name(cpu.isa), cpu.logical_cpus,
                 cpu.physical_core_cpus.size(), cpu.l3_bytes >> 20);
    am::Result<std::vector<am::gpu::DeviceInfo>> devices = am::gpu::list_devices();
    if (!devices) {
        am::log_error("{}", devices.error().message);
        return 1;
    }
    for (int g : cfg.gpus) {
        if (g >= int(devices.value().size())) {
            am::log_error("--gpus {}: there is no such CUDA device ({} visible)", g, devices.value().size());
            return 1;
        }
        const am::gpu::DeviceInfo& d = devices.value()[size_t(g)];
        am::log_info("gpu {}: {}, SM {}.{}, {} SMs, {:.1f} GiB VRAM, {} (max {}), {}", g, d.name, d.cc_major,
                     d.cc_minor, d.sm_count, double(d.vram_total) / double(1ll << 30),
                     link(am::gpu::read_link_now(d.pci_bus_id)), link(d.link_max), d.pci_bus_id);
    }
    am::log_info("budgets: --keep-free-vram-mib {} ({}), --keep-free-ram-mib {} MiB ({})",
                 format_vram_mib(cfg.keep_free_vram.mib), source(cfg.keep_free_vram.from_flag), cfg.keep_free_ram.mib,
                 source(cfg.keep_free_ram.from_flag));

    // Separate any standalone draft GGUF (e.g. an external drafter architecture) from the target model's --model paths;
    // split shards, engram PLE, mmproj, and .nextn. MTP packs all merge inside GgufModel::open.
    std::vector<std::string> main_paths;
    std::vector<std::string> draft_paths;
    std::string draft_arch;
    for (const std::string& path : cfg.models) {
        am::Result<std::string> arch = am::GgufModel::peek_arch(path);
        if (!arch) {
            am::log_error("{}", arch.error().message);
            return 1;
        }
        if (am::is_draft_arch(arch.value())) {
            draft_arch = arch.value();
            draft_paths.push_back(path);
        } else {
            main_paths.push_back(path);
        }
    }
    if (draft_paths.size() > 1) {
        am::log_error("more than one standalone draft GGUF passed via --model: {} and {}", draft_paths[0],
                      draft_paths[1]);
        return 1;
    }
    if (main_paths.empty()) {
        am::log_error("{}: a standalone draft GGUF cannot be loaded on its own; pass the target model with --model",
                      draft_paths.front());
        return 1;
    }

    am::Result<am::GgufModel> model = am::GgufModel::open(main_paths);
    if (!model) {
        am::log_error("{}", model.error().message);
        return 1;
    }
    am::Result<am::Tokenizer> tokenizer = am::Tokenizer::from_gguf(model.value());
    if (!tokenizer) {
        am::log_error("{}", tokenizer.error().message);
        return 1;
    }
    am::Result<am::ChatTemplate> chat_template = am::ChatTemplate::from_gguf(model.value(), tokenizer.value());
    if (!chat_template) {
        am::log_error("{}", chat_template.error().message);
        return 1;
    }
    // A standalone draft GGUF is opened beside the target when its matching --spec kind is enabled.
    std::optional<am::GgufModel> draft_model;
    am::EngineOptions engine_options = cfg.engine;
    if (!draft_paths.empty()) {
        am::DraftConfig* draft_cfg = nullptr;
        for (am::DraftConfig& d : engine_options.drafts)
            if (d.kind == draft_arch)
                draft_cfg = &d;
        if (draft_cfg != nullptr) {
            am::Result<am::GgufModel> draft = am::GgufModel::open(draft_paths);
            if (!draft) {
                am::log_error("{}", draft.error().message);
                return 1;
            }
            draft_model.emplace(std::move(draft).value());
            draft_cfg->model = &*draft_model;
        } else {
            am::log_info("draft: {} ignored (--spec {} is not set)", draft_paths.front(), draft_arch);
        }
    }

    am::Result<const am::ModelLoader*> loader = am::find_model_loader(model.value());
    if (!loader) {
        am::log_error("{}", loader.error().message);
        return 1;
    }
    am::Result<am::Engine> engine = am::Engine::create(model.value(), *loader.value(), engine_options);
    if (!engine) {
        am::log_error("{}", engine.error().message);
        return 1;
    }
    am::ServeOptions options{.host = cfg.host,
                             .port = cfg.port,
                             .model_id = std::filesystem::path(main_paths.front()).filename().string(),
                             .sampling = am::sampling_defaults(engine.value().sampling_defaults())};
    const am::kernels::SamplingParams& s = options.sampling;
    am::log_info("sampling defaults: temperature {}, top_k {}, top_p {}, min_p {}", s.temperature, s.top_k, s.top_p,
                 s.min_p);
    am::Result<std::unique_ptr<am::Server>> server =
        am::Server::bind(engine.value(), tokenizer.value(), chat_template.value(), std::move(options));
    if (!server) {
        am::log_error("{}", server.error().message);
        return 1;
    }
    am::log_info("startup: {:.0f} ms", startup.elapsed_ms());
    am::log_info("listening on http://{}:{}", cfg.host, server.value()->port());

    am::Server& srv = *server.value();
    std::thread waiter([&] {
        int sig = 0;
        sigwait(&signals, &sig);
        am::log_info("{}: shutting down", sig == SIGINT ? "SIGINT" : "SIGTERM");
        srv.stop();
    });
    srv.run();
    // run() returns only after stop(), or when listening failed; then wake the waiter.
    pthread_kill(waiter.native_handle(), SIGTERM);
    waiter.join();
    am::log_info("stopped");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    return run(argc, argv);
}
