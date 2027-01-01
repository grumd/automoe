#include "app/cli.h"

#include <algorithm>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace am {

namespace {

constexpr const char* kUsage = R"(usage: automoe --model PATH [--model PATH ...] [options]

  --model PATH               the GGUF model; repeat for splits or companions (engram, MTP, DFlash2, DFly, mmproj)
  --host HOST                address to listen on (default 127.0.0.1)
  --port N                   port to listen on (default 8080)
  --gpus LIST                CUDA device ordinals, comma separated (default 0; supports 1 or 2 GPUs)
  --keep-free-vram-mib N[,N] VRAM headroom to leave free in MiB: one value for all GPUs, or one per GPU in --gpus (default 512)
  --keep-free-ram-mib N      RAM to leave free (default 4096)
  --prefix-cache-ram-mib N|auto  RAM cap for cached session history in MiB (default 8192; 0 = VRAM-only; auto = remaining)
  --max-seqs N               maximum parallel sequences (default 4)
  --max-context N|auto       maximum context length in tokens (default auto: largest that fits VRAM)
  --kv-cache-type TYPE       KV cache storage type: f16 or q8_0 (default f16)
  --kv-ram-offload MODE      sparse-attention K/V RAM tier: auto, on, or off (default auto)
  --spec LIST                speculative decoding: off, mtp, ngram, mtp,ngram, dflash, dfly, or dfly,ngram (default off)
  --spec-mtp-n-max N         MTP drafts per round (default 2; verify width is N + 1)
  --spec-ngram-n-max N       n-gram drafts per round (default 8; verify width is N + 1)
  --spec-mtp-p-min P         drop an MTP draft whose proposal probability is below P (default 0.5, 0 = off)
  --spec-dflash-n-max N      DFlash2 proposals per round (default 7; range 1..7; verify width is N + 1)
  --spec-dflash-p-min P      drop a DFlash2 proposal whose probability is below P (default 0 = off, as llama.cpp)
  --spec-dfly-n-max N        DFly2.1 drafts per round (default 7; range 1..7; verify width is N + 1)
  --spec-dfly-p-min P        drop a DFly2.1 draft whose confidence is below P (default 0 = off)
  --help                     this text
)";

// MiB counts are shifted to bytes; 16 TiB is more memory than any host or GPU has, and far from wrapping.
constexpr uint64_t kMaxMib = uint64_t(1) << 24;

template <class T>
std::optional<T> to_number(std::string_view s) {
    T v{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size())
        return std::nullopt;
    return v;
}

Result<std::vector<uint64_t>> parse_vram_reserves(std::string_view value) {
    if (value.empty())
        return make_error("--keep-free-vram-mib: expected 1 or 2 MiB values");
    std::vector<uint64_t> out;
    for (size_t pos = 0;;) {
        const size_t comma = value.find(',', pos);
        const std::string_view item =
            comma == std::string_view::npos ? value.substr(pos) : value.substr(pos, comma - pos);
        const std::optional<uint64_t> v = to_number<uint64_t>(item);
        if (!v || *v > kMaxMib)
            return make_error("--keep-free-vram-mib {}: expected non-negative MiB value(s) in [0, {}]", value, kMaxMib);
        out.push_back(*v);
        if (out.size() > 2)
            return make_error("--keep-free-vram-mib {}: expected at most 2 values", value);
        if (comma == std::string_view::npos)
            break;
        pos = comma + 1;
    }
    return out;
}

// --debug key=value,...: the one place for debug switches. Unknown keys fail.
Status parse_debug(std::string_view list, EngineOptions& eng) {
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
                return make_error("--debug cache-mib={}: expected a positive number of MiB", value);
            eng.cache_bytes = *mib << 20;
        } else if (key == "dump") {
            if (value.empty())
                return make_error("--debug dump=DIR: the directory is missing");
            eng.dump_dir = value;
        } else if (key == "graphs") {
            if (value != "on" && value != "off")
                return make_error("--debug graphs={}: expected on or off", value);
            eng.decode_graphs = value == "on";
        } else if (key == "logit-dump") {
            if (value.empty())
                return make_error("--debug logit-dump=FILE: the file is missing");
            eng.logit_dump = value;
        } else if (key == "pipeline") {
            if (value != "on" && value != "off")
                return make_error("--debug pipeline={}: expected on or off", value);
            eng.prefill_pipeline = value == "on";
        } else if (key == "autotune") {
            if (value != "on" && value != "off")
                return make_error("--debug autotune={}: expected on or off", value);
            eng.autotune = value == "on";
        } else if (key == "decode-share") {
            if (value == "plain") {
                eng.decode_fetch_share = -1.0f;
            } else {
                const std::optional<float> share = to_number<float>(value);
                if (!share || *share < 0.0f || *share > 1.0f)
                    return make_error("--debug decode-share={}: expected plain or a float in [0, 1]", value);
                eng.decode_fetch_share = *share;
            }
        } else if (key == "routed-share") {
            if (value == "gpu") {
                eng.routed_fetch_share = -1.0f;
            } else {
                const std::optional<float> share = to_number<float>(value);
                if (!share || *share < 0.0f || *share > 1.0f)
                    return make_error("--debug routed-share={}: expected gpu or a float in [0, 1]", value);
                eng.routed_fetch_share = *share;
            }
        } else if (key == "stream-cutoff") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 65536)
                return make_error("--debug stream-cutoff={}: expected an integer in [1, 65536]", value);
            eng.stream_cutoff = *n;
        } else if (key == "prefix-cache") {
            if (value != "on" && value != "off")
                return make_error("--debug prefix-cache={}: expected on or off", value);
            eng.prefix_cache = value == "on";
        } else if (key == "window-free") {
            if (value != "on" && value != "off")
                return make_error("--debug window-free={}: expected on or off", value);
            eng.window_free = value == "on";
        } else if (key == "cpu-threads") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 1024)
                return make_error("--debug cpu-threads={}: expected a positive integer", value);
            eng.cpu_threads = *n;
        } else if (key == "tp-comm") {
            if (value == "auto")
                eng.tp_comm_mode = CommMode::Auto;
            else if (value == "p2p")
                eng.tp_comm_mode = CommMode::P2p;
            else if (value == "host")
                eng.tp_comm_mode = CommMode::Host;
            else
                return make_error("--debug tp-comm={}: expected auto, p2p or host", value);
        } else {
            return make_error(
                "--debug: unknown key '{}' (known: cache-mib=N, dump=DIR, graphs=on|off, pipeline=on|off, "
                "logit-dump=FILE, autotune=on|off, decode-share=plain|F, routed-share=gpu|F, stream-cutoff=N, "
                "cpu-threads=N, prefix-cache=on|off, window-free=on|off, tp-comm=auto|p2p|host)",
                key);
        }
    }
    return {};
}

} // namespace

const char* cli_usage() {
    return kUsage;
}

Result<AppConfig> parse_cli(int argc, char** argv) {
    AppConfig cfg;
    // --spec kinds in order; the per-kind flags may come before or after --spec.
    std::vector<std::string> spec_kinds;
    DraftConfig spec_mtp{.kind = "mtp", .n_max = 2, .p_min = 0.5f};
    DraftConfig spec_ngram{.kind = "ngram", .n_max = 8, .p_min = 0.0f};
    DraftConfig spec_dflash{.kind = "dflash", .n_max = 7, .p_min = 0.0f};
    DraftConfig spec_dfly{.kind = "dfly", .n_max = 7, .p_min = 0.0f};
    const auto has_kind = [&](std::string_view k) { return std::ranges::find(spec_kinds, k) != spec_kinds.end(); };
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cfg.help = true;
            continue;
        }
        std::string_view value;
        if (const size_t eq = arg.find('='); arg.starts_with("--") && eq != std::string_view::npos) {
            value = arg.substr(eq + 1);
            arg = arg.substr(0, eq);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            return make_error("{} needs a value (see --help)", arg);
        }
        const auto mib = [&](Reserve& r) -> Status {
            const std::optional<uint64_t> v = to_number<uint64_t>(value);
            if (!v || *v > kMaxMib)
                return make_error("{} {}: expected a number of MiB", arg, value);
            r = {.mib = *v, .from_flag = true};
            return {};
        };
        if (arg == "--model") {
            cfg.models.emplace_back(value);
        } else if (arg == "--host") {
            cfg.host = value;
        } else if (arg == "--port") {
            const std::optional<int> port = to_number<int>(value);
            if (!port || *port < 1 || *port > 65535)
                return make_error("--port {}: expected a port from 1 to 65535", value);
            cfg.port = *port;
        } else if (arg == "--gpus") {
            cfg.gpus.clear();
            for (std::string_view list = value; !list.empty();) {
                const size_t comma = list.find(',');
                const std::optional<int> ordinal = to_number<int>(list.substr(0, comma));
                if (!ordinal || *ordinal < 0)
                    return make_error("--gpus {}: expected device ordinals such as 0 or 0,1", value);
                cfg.gpus.push_back(*ordinal);
                list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 1);
            }
            if (cfg.gpus.empty())
                return make_error("--gpus: the list is empty");
        } else if (arg == "--keep-free-vram-mib") {
            AM_TRY(std::vector<uint64_t> mibs, parse_vram_reserves(value));
            cfg.keep_free_vram = {.mib = std::move(mibs), .from_flag = true};
        } else if (arg == "--keep-free-ram-mib") {
            AM_CHECK(mib(cfg.keep_free_ram));
        } else if (arg == "--prefix-cache-ram-mib") {
            if (value == "auto") {
                cfg.engine.prefix_cache_ram_bytes = std::nullopt;
            } else {
                const std::optional<uint64_t> n = to_number<uint64_t>(value);
                if (!n || *n > kMaxMib)
                    return make_error("--prefix-cache-ram-mib {}: expected 'auto' or MiB in [0, {}]", value, kMaxMib);
                cfg.engine.prefix_cache_ram_bytes = *n << 20;
            }
        } else if (arg == "--max-context") {
            if (value == "auto") {
                cfg.engine.max_context = 0;
            } else {
                const std::optional<int> ctx = to_number<int>(value);
                if (!ctx || *ctx <= 0)
                    return make_error("--max-context {}: expected 'auto' or a positive token count", value);
                cfg.engine.max_context = *ctx;
            }
        } else if (arg == "--kv-cache-type") {
            if (value == "f16")
                cfg.engine.kv_type = KvType::F16;
            else if (value == "q8_0")
                cfg.engine.kv_type = KvType::Q8_0;
            else
                return make_error("--kv-cache-type {}: expected f16 or q8_0", value);
        } else if (arg == "--kv-ram-offload") {
            if (value == "auto")
                cfg.engine.kv_ram_offload = KvRamOffload::Auto;
            else if (value == "on")
                cfg.engine.kv_ram_offload = KvRamOffload::On;
            else if (value == "off")
                cfg.engine.kv_ram_offload = KvRamOffload::Off;
            else
                return make_error("--kv-ram-offload {}: expected auto, on or off", value);
        } else if (arg == "--spec") {
            spec_kinds.clear();
            if (value == "off")
                continue;
            for (size_t pos = 0; pos < value.size();) {
                const size_t comma = value.find(',', pos);
                const std::string_view item = value.substr(pos, comma == std::string_view::npos ? comma : comma - pos);
                if (item != "mtp" && item != "ngram" && item != "dflash" && item != "dfly")
                    return make_error("--spec {}: expected off, mtp, ngram, mtp,ngram, dflash, dfly, or dfly,ngram",
                                      value);
                if (!has_kind(item))
                    spec_kinds.emplace_back(item);
                if (comma == std::string_view::npos)
                    break;
                pos = comma + 1;
            }
            if (has_kind("dflash") && spec_kinds.size() > 1)
                return make_error("--spec {}: dflash cannot be combined with mtp, ngram, or dfly", value);
            if (has_kind("dfly") && has_kind("mtp"))
                return make_error("--spec {}: dfly cannot be combined with mtp", value);
        } else if (arg == "--spec-dflash-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 7)
                return make_error("--spec-dflash-n-max {}: expected an integer in [1, 7]", value);
            spec_dflash.n_max = *n;
        } else if (arg == "--spec-dflash-p-min") {
            const std::optional<float> p = to_number<float>(value);
            if (!p || *p < 0.0f || *p > 1.0f)
                return make_error("--spec-dflash-p-min {}: expected a float in [0, 1]", value);
            spec_dflash.p_min = *p;
        } else if (arg == "--spec-dfly-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 7)
                return make_error("--spec-dfly-n-max {}: expected an integer in [1, 7]", value);
            spec_dfly.n_max = *n;
        } else if (arg == "--spec-dfly-p-min") {
            const std::optional<float> p = to_number<float>(value);
            if (!p || *p < 0.0f || *p > 1.0f)
                return make_error("--spec-dfly-p-min {}: expected a float in [0, 1]", value);
            spec_dfly.p_min = *p;
        } else if (arg == "--spec-mtp-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 8)
                return make_error("--spec-mtp-n-max {}: expected an integer in [1, 8]", value);
            spec_mtp.n_max = *n;
        } else if (arg == "--spec-ngram-n-max") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 16)
                return make_error("--spec-ngram-n-max {}: expected an integer in [1, 16]", value);
            spec_ngram.n_max = *n;
        } else if (arg == "--spec-mtp-p-min") {
            const std::optional<float> p = to_number<float>(value);
            if (!p || *p < 0.0f || *p > 1.0f)
                return make_error("--spec-mtp-p-min {}: expected a float in [0, 1]", value);
            spec_mtp.p_min = *p;
        } else if (arg == "--max-seqs") {
            const std::optional<int> n = to_number<int>(value);
            if (!n || *n < 1 || *n > 64)
                return make_error("--max-seqs {}: expected an integer in [1, 64]", value);
            cfg.engine.max_seqs = *n;
        } else if (arg == "--debug") {
            AM_CHECK(parse_debug(value, cfg.engine));
        } else {
            return make_error("unknown option {} (see --help)", arg);
        }
    }
    if (!cfg.help && cfg.models.empty())
        return make_error("--model is required (see --help)");
    if (cfg.gpus.size() > 2)
        return make_error("--gpus: got {} GPUs; at most 2 GPUs are supported", cfg.gpus.size());
    if (cfg.gpus.size() == 2 && cfg.gpus[0] == cfg.gpus[1])
        return make_error("--gpus: duplicate device ordinal {}", cfg.gpus[0]);
    if (cfg.keep_free_vram.mib.size() > 1 && cfg.keep_free_vram.mib.size() != cfg.gpus.size())
        return make_error("--keep-free-vram-mib: got {} values for {} GPU(s) in --gpus", cfg.keep_free_vram.mib.size(),
                          cfg.gpus.size());
    for (const std::string& k : spec_kinds)
        cfg.engine.drafts.push_back(k == "mtp" ? spec_mtp : k == "ngram" ? spec_ngram : k == "dfly" ? spec_dfly : spec_dflash);

    cfg.engine.device = cfg.gpus.front();
    cfg.engine.devices = cfg.gpus;
    cfg.engine.keep_free_vram_bytes = cfg.keep_free_vram.mib.front() << 20;
    cfg.engine.keep_free_vram_bytes_per_gpu.clear();
    cfg.engine.keep_free_vram_bytes_per_gpu.reserve(cfg.keep_free_vram.mib.size());
    for (uint64_t m : cfg.keep_free_vram.mib)
        cfg.engine.keep_free_vram_bytes_per_gpu.push_back(m << 20);
    cfg.engine.keep_free_ram_bytes = cfg.keep_free_ram.mib << 20;
    return cfg;
}

} // namespace am
