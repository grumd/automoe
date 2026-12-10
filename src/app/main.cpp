// automoe: the CLI, the startup sequence and its report, and shutdown on SIGINT/SIGTERM.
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

#include <charconv>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <pthread.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr const char* kUsage = R"(usage: automoe --model PATH [--model PATH ...] [options]

  --model PATH               the GGUF model; more paths are its split parts or companion files (the engram PLE table)
  --host HOST                address to listen on (default 127.0.0.1)
  --port N                   port to listen on (default 8080)
  --gpus LIST                CUDA device ordinals, comma separated (default 0; supports 1 or 2 GPUs)
  --keep-free-vram-mib N     VRAM to leave free on each GPU (default 0)
  --keep-free-ram-mib N      RAM to leave free (default 2048)
  --max-context N|auto       maximum context length in tokens (default auto: largest that fits VRAM)
  --kv-ram-offload MODE      QSA K/V RAM tier: auto, on, or off (default auto)
  --spec LIST                speculative decoding: off, mtp, ngram, mtp,ngram, or dflash (default off)
  --spec-mtp-n-max N         MTP drafts per round (default 2; verify width is N + 1)
  --spec-ngram-n-max N       n-gram drafts per round (default 8; verify width is N + 1)
  --spec-mtp-p-min P         drop an MTP draft whose proposal probability is below P (default 0.5, 0 = off)
  --draft-model PATH         DFlash2 draft GGUF; required with --spec dflash and rejected otherwise
  --spec-dflash-n-max N      DFlash2 proposals per round (default 7; range 1..7; verify width is N + 1)
  --spec-dflash-p-min P      drop a DFlash2 proposal whose probability is below P (default 0 = off, as llama.cpp)
  --help                     this text
)";

// MiB counts are shifted to bytes; 16 TiB is more memory than any host or GPU has, and far from wrapping.
constexpr uint64_t kMaxMib = uint64_t(1) << 24;

struct Reserve {
    uint64_t mib = 0;
    bool from_flag = false;
};

struct Cli {
    std::vector<std::string> models;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::vector<int> gpus = {0};
    Reserve keep_free_vram{.mib = 0, .from_flag = false};
    Reserve keep_free_ram{.mib = 2048, .from_flag = false};
    int max_context = 0; // 0 = auto
    am::KvRamOffload kv_ram_offload = am::KvRamOffload::Auto;
    uint64_t debug_cache_mib = 0;
    std::string debug_dump;
    bool debug_graphs = true;
    bool debug_pipeline = true;
    std::string debug_logit_dump;
    bool debug_autotune = true;
    std::optional<float> debug_decode_share; // nullopt = auto; < 0 = plain GPU-only arm
    std::optional<float> debug_routed_share; // nullopt = auto; < 0 = GPU-only routed prefill
    std::optional<int> debug_stream_cutoff;  // nullopt = auto
    int debug_cpu_threads = 0;               // 0 = auto
    bool debug_prefix_cache = true;
    bool spec_mtp = false;
    bool spec_ngram = false;
    bool spec_dflash = false;
    int spec_mtp_n_max = 2;
    int spec_ngram_n_max = 8;
    int spec_dflash_n_max = 7;
    float spec_mtp_p_min = 0.5f;
    float spec_dflash_p_min = 0.0f;
    std::string draft_model;
    bool help = false;
};

template <class T>
std::optional<T> to_number(std::string_view s) {
    T v{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size())
        return std::nullopt;
    return v;
}

// --debug key=value,...: the one place for debug switches. Unknown keys fail.
am::Status parse_debug(std::string_view list, Cli& cli) {
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string_view item = list.substr(0, comma);
        list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
        const size_t eq = item.find('=');
        const std::string_view key = item.substr(0, eq);
        const std::string_view value = eq == std::string_view::npos ? std::string_view() : item.substr(eq + 1);
        if (key == "cache-mib") {
            const std::optional<uint64_t> mib = to_number<uint64_t>(value);
            // The same bound as the reserves, so the byte count can't wrap.
            if (!mib || *mib == 0 || *mib > kMaxMib)
                return am::make_error("--debug cache-mib={}: expected a positive number of MiB", value);
            cli.debug_cache_mib = *mib;
        } else if (key == "dump") {
            if (value.empty())
                return am::make_error("--debug dump=DIR: the directory is missing");
            cli.debug_dump = value;
        } else if (key == "graphs") {
            if (value != "on" && value != "off")
                return am::make_error("--debug graphs={}: expected on or off", value);
            cli.debug_graphs = value == "on";
        } else if (key == "logit-dump") {
            if (value.empty())
                return am::make_error("--debug logit-dump=FILE: the file is missing");
            cli.debug_logit_dump = value;
        } else if (key == "pipeline") {
            if (value != "on" && value != "off")
                return am::make_error("--debug pipeline={}: expected on or off", value);
            cli.debug_pipeline = value == "on";
        } else if (key == "autotune") {
            if (value != "on" && value != "off")
                return am::make_error("--debug autotune={}: expected on or off", value);
            cli.debug_autotune = value == "on";
        } else if (key == "decode-share") {
            if (value == "plain") {
                cli.debug_decode_share = -1.0f;
            } else {
                const std::optional<float> share = to_number<float>(value);
                if (!share || *share < 0.0f || *share > 1.0f)
                    return am::make_error("--debug decode-share={}: expected plain or a float in [0, 1]", value);
                cli.debug_decode_share = *share;
            }
        } else if (key == "routed-share") {
            if (value == "gpu") {
                cli.debug_routed_share = -1.0f;
            } else {
                const std::optional<float> share = to_number<float>(value);
                if (!share || *share < 0.0f || *share > 1.0f)
                    return am::make_error("--debug routed-share={}: expected gpu or a float in [0, 1]", value);
                cli.debug_routed_share = *share;
            }
        } else if (key == "stream-cutoff") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 65536)
                return am::make_error("--debug stream-cutoff={}: expected an integer in [1, 65536]", value);
            cli.debug_stream_cutoff = *n;
        } else if (key == "prefix-cache") {
            if (value != "on" && value != "off")
                return am::make_error("--debug prefix-cache={}: expected on or off", value);
            cli.debug_prefix_cache = value == "on";
        } else if (key == "cpu-threads") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 1024)
                return am::make_error("--debug cpu-threads={}: expected a positive integer", value);
            cli.debug_cpu_threads = *n;
        } else {
            return am::make_error(
                "--debug: unknown key '{}' (known: cache-mib=N, dump=DIR, graphs=on|off, pipeline=on|off, "
                "logit-dump=FILE, autotune=on|off, decode-share=plain|F, routed-share=gpu|F, stream-cutoff=N, "
                "cpu-threads=N, prefix-cache=on|off)",
                key);
        }
    }
    return {};
}

am::Result<Cli> parse_cli(int argc, char** argv) {
    Cli cli;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cli.help = true;
            continue;
        }
        std::string_view value;
        if (const size_t eq = arg.find('='); arg.starts_with("--") && eq != std::string_view::npos) {
            value = arg.substr(eq + 1);
            arg = arg.substr(0, eq);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            return am::make_error("{} needs a value (see --help)", arg);
        }
        const auto mib = [&](Reserve& r) -> am::Status {
            const std::optional<uint64_t> v = to_number<uint64_t>(value);
            if (!v || *v > kMaxMib)
                return am::make_error("{} {}: expected a number of MiB", arg, value);
            r = {.mib = *v, .from_flag = true};
            return {};
        };
        if (arg == "--model") {
            cli.models.emplace_back(value);
        } else if (arg == "--host") {
            cli.host = value;
        } else if (arg == "--port") {
            const std::optional<int> port = to_number<int>(value);
            if (!port || *port < 1 || *port > 65535)
                return am::make_error("--port {}: expected a port from 1 to 65535", value);
            cli.port = *port;
        } else if (arg == "--gpus") {
            cli.gpus.clear();
            for (std::string_view list = value; !list.empty();) {
                const size_t comma = list.find(',');
                const std::optional<int> ordinal = to_number<int>(list.substr(0, comma));
                if (!ordinal || *ordinal < 0)
                    return am::make_error("--gpus {}: expected device ordinals such as 0 or 0,1", value);
                cli.gpus.push_back(*ordinal);
                list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
            }
            if (cli.gpus.empty())
                return am::make_error("--gpus: the list is empty");
        } else if (arg == "--keep-free-vram-mib") {
            AM_CHECK(mib(cli.keep_free_vram));
        } else if (arg == "--keep-free-ram-mib") {
            AM_CHECK(mib(cli.keep_free_ram));
        } else if (arg == "--max-context") {
            if (value == "auto") {
                cli.max_context = 0;
            } else {
                const std::optional<int> ctx = to_number<int>(value);
                if (!ctx || *ctx <= 0)
                    return am::make_error("--max-context {}: expected 'auto' or a positive token count", value);
                cli.max_context = *ctx;
            }
        } else if (arg == "--kv-ram-offload") {
            if (value == "auto")
                cli.kv_ram_offload = am::KvRamOffload::Auto;
            else if (value == "on")
                cli.kv_ram_offload = am::KvRamOffload::On;
            else if (value == "off")
                cli.kv_ram_offload = am::KvRamOffload::Off;
            else
                return am::make_error("--kv-ram-offload {}: expected auto, on or off", value);
        } else if (arg == "--spec") {
            cli.spec_mtp = false;
            cli.spec_ngram = false;
            cli.spec_dflash = false;
            if (value == "off")
                continue;
            for (size_t pos = 0; pos < value.size();) {
                const size_t comma = value.find(',', pos);
                const std::string_view item = value.substr(pos, comma == std::string_view::npos ? comma : comma - pos);
                if (item == "mtp")
                    cli.spec_mtp = true;
                else if (item == "ngram")
                    cli.spec_ngram = true;
                else if (item == "dflash")
                    cli.spec_dflash = true;
                else
                    return am::make_error("--spec {}: expected off, mtp, ngram, mtp,ngram, or dflash", value);
                if (comma == std::string_view::npos)
                    break;
                pos = comma + 1;
            }
            if (cli.spec_dflash && (cli.spec_mtp || cli.spec_ngram))
                return am::make_error("--spec {}: dflash cannot be combined with mtp or ngram", value);
        } else if (arg == "--draft-model") {
            cli.draft_model = value;
        } else if (arg == "--spec-dflash-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 7)
                return am::make_error("--spec-dflash-n-max {}: expected an integer in [1, 7]", value);
            cli.spec_dflash_n_max = *n;
        } else if (arg == "--spec-dflash-p-min") {
            const std::optional<float> p = to_number<float>(value);
            if (!p || *p < 0.0f || *p > 1.0f)
                return am::make_error("--spec-dflash-p-min {}: expected a float in [0, 1]", value);
            cli.spec_dflash_p_min = *p;
        } else if (arg == "--spec-mtp-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 8)
                return am::make_error("--spec-mtp-n-max {}: expected an integer in [1, 8]", value);
            cli.spec_mtp_n_max = *n;
        } else if (arg == "--spec-ngram-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 16)
                return am::make_error("--spec-ngram-n-max {}: expected an integer in [1, 16]", value);
            cli.spec_ngram_n_max = *n;
        } else if (arg == "--spec-mtp-p-min") {
            const std::optional<float> p = to_number<float>(value);
            if (!p || *p < 0.0f || *p > 1.0f)
                return am::make_error("--spec-mtp-p-min {}: expected a float in [0, 1]", value);
            cli.spec_mtp_p_min = *p;
        } else if (arg == "--debug") {
            AM_CHECK(parse_debug(value, cli));
        } else {
            return am::make_error("unknown option {} (see --help)", arg);
        }
    }
    if (!cli.help && cli.models.empty())
        return am::make_error("--model is required (see --help)");
    if (cli.gpus.size() > 2)
        return am::make_error("--gpus: got {} GPUs; at most 2 GPUs are supported", cli.gpus.size());
    if (cli.gpus.size() == 2 && cli.gpus[0] == cli.gpus[1])
        return am::make_error("--gpus: duplicate device ordinal {}", cli.gpus[0]);
    if (cli.spec_dflash && cli.draft_model.empty())
        return am::make_error("--spec dflash needs --draft-model PATH (see --help)");
    if (!cli.spec_dflash && !cli.draft_model.empty())
        return am::make_error("--draft-model is only valid with --spec dflash (see --help)");
    return cli;
}

std::string link(const am::gpu::PcieLink& l) {
    return l.gen > 0 ? std::format("PCIe {}.0 x{}", l.gen, l.width) : std::string("PCIe link unknown");
}

std::string source(const Reserve& r) {
    return r.from_flag ? "from the flag" : "the default";
}

int run(int argc, char** argv) {
    // Every thread started from here on inherits the mask; a dedicated thread takes the signals with sigwait.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    am::Result<Cli> parsed = parse_cli(argc, argv);
    if (!parsed) {
        am::log_error("{}", parsed.error().message);
        return 2;
    }
    const Cli& cli = parsed.value();
    if (cli.help) {
        std::fputs(kUsage, stdout);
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
    for (int g : cli.gpus) {
        if (g >= int(devices.value().size())) {
            am::log_error("--gpus {}: there is no such CUDA device ({} visible)", g, devices.value().size());
            return 1;
        }
        const am::gpu::DeviceInfo& d = devices.value()[size_t(g)];
        am::log_info("gpu {}: {}, SM {}.{}, {} SMs, {:.1f} GiB VRAM, {} (max {}), {}", g, d.name, d.cc_major,
                     d.cc_minor, d.sm_count, double(d.vram_total) / double(1ll << 30),
                     link(am::gpu::read_link_now(d.pci_bus_id)), link(d.link_max), d.pci_bus_id);
    }
    am::log_info("budgets: --keep-free-vram-mib {} ({}), --keep-free-ram-mib {} ({})", cli.keep_free_vram.mib,
                 source(cli.keep_free_vram), cli.keep_free_ram.mib, source(cli.keep_free_ram));

    am::Result<am::GgufModel> model = am::GgufModel::open(cli.models);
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
    // The draft is its own GGUF, opened beside the target and kept alive for the engine's lifetime.
    std::optional<am::GgufModel> draft_model;
    if (!cli.draft_model.empty()) {
        const std::vector<std::string> draft_paths{cli.draft_model};
        am::Result<am::GgufModel> draft = am::GgufModel::open(draft_paths);
        if (!draft) {
            am::log_error("{}", draft.error().message);
            return 1;
        }
        draft_model.emplace(std::move(draft).value());
    }

    am::Result<am::Engine> engine =
        am::Engine::create(model.value(), {.device = cli.gpus.front(),
                                           .devices = cli.gpus,
                                           .keep_free_vram_bytes = cli.keep_free_vram.mib << 20,
                                           .keep_free_ram_bytes = cli.keep_free_ram.mib << 20,
                                           .max_context = cli.max_context,
                                           .cache_bytes = cli.debug_cache_mib << 20,
                                           .dump_dir = cli.debug_dump,
                                           .decode_graphs = cli.debug_graphs,
                                           .prefill_pipeline = cli.debug_pipeline,
                                           .logit_dump = cli.debug_logit_dump,
                                           .autotune = cli.debug_autotune,
                                           .decode_fetch_share = cli.debug_decode_share,
                                           .routed_fetch_share = cli.debug_routed_share,
                                           .stream_cutoff = cli.debug_stream_cutoff,
                                           .cpu_threads = cli.debug_cpu_threads,
                                           .prefix_cache = cli.debug_prefix_cache,
                                           .spec_mtp = cli.spec_mtp,
                                           .spec_ngram = cli.spec_ngram,
                                           .spec_mtp_n_max = cli.spec_mtp_n_max,
                                           .spec_ngram_n_max = cli.spec_ngram_n_max,
                                           .spec_mtp_p_min = cli.spec_mtp_p_min,
                                           .spec_dflash = cli.spec_dflash,
                                           .spec_dflash_n_max = cli.spec_dflash_n_max,
                                           .spec_dflash_p_min = cli.spec_dflash_p_min,
                                           .kv_ram_offload = cli.kv_ram_offload},
                              draft_model ? &*draft_model : nullptr);
    if (!engine) {
        am::log_error("{}", engine.error().message);
        return 1;
    }
    am::ServeOptions options{.host = cli.host,
                             .port = cli.port,
                             .model_id = std::filesystem::path(cli.models.front()).filename().string(),
                             .sampling = am::sampling_defaults(model.value())};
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
    am::log_info("listening on http://{}:{}", cli.host, server.value()->port());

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
