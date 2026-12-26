#include "application/source_options.hpp"
#include "application/source_exchange.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/semantics/placement.hpp"
#include "proofline/transformation/deployment_format.hpp"

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace proofline::bindings::source {
namespace fs = std::filesystem;

namespace {

template <class T>
T
option(const py::dict& args, const char* key, T fallback = {}) {
    if (!args.contains(key) || args[key].is_none())
        return fallback;
    try {
        return args[key].cast<T>();
    } catch (const py::cast_error&) {
        throw std::invalid_argument(std::string("Invalid value for ") + key);
    }
}

std::string
trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == text.npos)
        return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t") + 1 - first));
}

std::string
take(std::string_view& text, char delimiter) {
    const auto end = text.find(delimiter);
    auto result = trim(text.substr(0, end));
    text.remove_prefix(end == text.npos ? text.size() : end + 1);
    return result;
}

semantics::InputTypes
input_types(py::handle value, bool members) {
    semantics::InputTypes inputs;
    if (PyDict_Check(value.ptr())) {
        for (auto [key, spec] : py::reinterpret_borrow<py::dict>(value))
            inputs.emplace(key.cast<std::string>(), read_type(spec));
        return inputs;
    }
    std::size_t slot = 0;
    for (const auto& text : value.cast<std::vector<std::string>>()) {
        std::string_view items(text);
        while (!items.empty()) {
            const auto arg = take(items, ';');
            std::string_view spec(arg);
            if (members && (!spec.contains('=') || spec.starts_with('=')))
                throw std::invalid_argument("Expected NAME=SHAPE for --member: " + arg);
            const auto name = spec.contains('=') ? take(spec, '=') : std::to_string(slot++);
            // Split placement before dtype: the device ordinal has its own colon.
            semantics::ValueType type;
            if (const auto at = spec.rfind('@'); at != spec.npos) {
                type.device = type_label(spec.substr(at + 1));
                spec = spec.substr(0, at);
            }
            const auto shape = take(spec, ':');
            std::string_view dims(shape);
            if (dims.starts_with('[') && dims.ends_with(']'))
                dims = dims.substr(1, dims.size() - 2);
            type.dtype = type_label(spec);
            if (!shape.empty() || (type.dtype.empty() && type.device.empty())) {
                semantics::Shape& extents = type.shape.emplace();
                if (dims != "()")
                    while (!dims.empty())
                        extents.push_back(take(dims, ','));
            }
            if (!inputs.emplace(name, std::move(type)).second)
                throw std::invalid_argument(
                    std::string(members ? "Duplicate member " : "Duplicate input ") + name
                );
        }
    }
    return inputs;
}

std::string
dimension(std::string value) {
    // Both the CLI and the Python API can receive JSON-derived dimensions
    // such as "256.0". The symbolic shape language uses integer literals.
    const auto point = value.find('.');
    if (point != value.npos
        && point > 0
        && value.find_first_not_of("0123456789") == point
        && value.find_first_not_of('0', point + 1) == value.npos)
        value.resize(point);
    return value;
}

void
bind_dimensions(app::Request& request, py::handle values) {
    // Analysis evaluates the symbolic equations without specializing the
    // linked shapes. Link and optimize instead substitute the dimensions.
    const bool specialize = request.view == app::View::Link || request.view == app::View::Optimize;
    if (PyDict_Check(values.ptr())) {
        if (!specialize) {
            request.dimensions = values.cast<performance::Dimensions>();
            return;
        }
        for (auto [key, value] : py::reinterpret_borrow<py::dict>(values))
            request.link.bindings[key.cast<std::string>()] = dimension(py::str(value));
        return;
    }
    for (const auto& binding : values.cast<std::vector<std::string>>()) {
        std::string_view item(binding);
        const auto key = take(item, '=');
        const std::string value = trim(item);
        if (key.empty() || value.empty())
            throw std::invalid_argument("Expected NAME=VALUE for --bind: " + binding);
        if (specialize) {
            request.link.bindings[key] = dimension(value);
            continue;
        }
        const auto number = decimal::parse(value);
        if (!number)
            throw std::invalid_argument("Expected NAME=NUMBER for --bind: " + binding);
        request.dimensions[key] = *number;
    }
}

transformation::deploy::Backend
backend(std::string_view name) {
    using transformation::deploy::Backend;
    for (Backend value :
         {Backend::Auto, Backend::Torch, Backend::Inductor, Backend::Triton, Backend::Cuda})
        if (transformation::deploy::name(value) == name)
            return value;
    throw std::invalid_argument("Unknown deployment backend: " + std::string(name));
}

transformation::deploy::Dispatch
dispatch(std::string_view name) {
    using transformation::deploy::Dispatch;
    for (const Dispatch value : {Dispatch::Static, Dispatch::Multiversion, Dispatch::Adaptive})
        if (transformation::deploy::name(value) == name)
            return value;
    throw std::invalid_argument("Unknown deployment dispatch mode: " + std::string(name));
}

std::optional<double>
memory_budget(const py::dict& args, const py::dict& profile) {
    constexpr auto key = "memory_budget";
    const auto& source = args.contains(key) && !args[key].is_none() ? args : profile;
    if (!source.contains(key) || source[key].is_none())
        return {};
    const auto invalid = [] {
        return std::invalid_argument(
            "Expected a nonnegative --memory-budget in bytes, e.g. 64KiB or 1.5GB"
        );
    };
    double bytes{};
    if (py::isinstance<py::str>(source[key])) {
        const auto text = trim(source[key].cast<std::string>());
        std::string_view remaining(text);
        const auto amount = decimal::consume(remaining);
        if (!amount)
            throw invalid();
        bytes = *amount;
        auto suffix = type_label(remaining);
        if (suffix.ends_with('b'))
            suffix.pop_back();
        if (!suffix.empty()) {
            constexpr std::string_view scales = "kmgtpe";
            const auto power = scales.find(suffix.front());
            if (power == scales.npos || (suffix.size() > 1 && suffix.substr(1) != "i"))
                throw invalid();
            bytes *= std::pow(suffix.size() > 1 ? 1024. : 1000., power + 1);
        }
    } else {
        bytes = option<double>(source, key);
    }
    if (!std::isfinite(bytes) || bytes < 0)
        throw invalid();
    return bytes;
}

transformation::machine::Objective
objective_of(const std::string& value) {
    using transformation::machine::Objective;
    if (value == "latency")
        return Objective::Latency;
    if (value == "memory")
        return Objective::Memory;
    throw std::invalid_argument("Unknown optimization objective: " + value);
}

void
read_programs(app::Request& request, const py::dict& programs) {
    for (const auto& [key, observation] : programs) {
        const auto name = key.cast<std::string>();
        if (!py::isinstance<py::dict>(observation))
            throw std::invalid_argument(
                "Expected profile.programs." + name + " to be a measurement"
            );
        const auto row = py::reinterpret_borrow<py::dict>(observation);
        auto& program = request.programs[name];
        program.us = option<std::optional<double>>(row, "us");
        program.peak_bytes = option<std::optional<double>>(row, "peak_bytes");
        const auto recipe = option<py::dict>(row, "recipe");
        program.objective = objective_of(option<std::string>(recipe, "objective", "latency"));
        program.memory_budget = memory_budget(recipe, {});
        program.choices = option<decltype(program.choices)>(recipe, "choices");
    }
}

resources::TierClass
parse_tier_class(const std::string& name) {
    using resources::TierClass;
    if (name == "on_chip_local")
        return TierClass::OnChipLocal;
    if (name == "shared_cache")
        return TierClass::SharedCache;
    if (name == "main_memory")
        return TierClass::MainMemory;
    if (name == "host_interconnect")
        return TierClass::HostInterconnect;
    throw std::invalid_argument("Unknown memory_tiers tier_class: " + name);
}

resources::MemoryHierarchy
parse_memory_tiers(py::handle raw) {
    if (!py::isinstance<py::sequence>(raw) || py::isinstance<py::str>(raw))
        throw std::invalid_argument("Expected --profile memory_tiers to be a list of objects");
    resources::MemoryHierarchy hierarchy;
    for (const py::handle item : py::reinterpret_borrow<py::sequence>(raw)) {
        if (!py::isinstance<py::dict>(item))
            throw std::invalid_argument(
                "Expected each --profile memory_tiers entry to be an object"
            );
        const auto row = py::reinterpret_borrow<py::dict>(item);
        resources::MemoryTier tier;
        tier.level_name = option<std::string>(row, "level_name");
        if (tier.level_name.empty())
            throw std::invalid_argument("Expected nonempty level_name in --profile memory_tiers");
        tier.tier_class = parse_tier_class(option<std::string>(row, "tier_class", "main_memory"));
        if (!row.contains("capacity_per_domain_bytes")
            || row["capacity_per_domain_bytes"].is_none()) {
            tier.capacity_per_domain_bytes = std::numeric_limits<double>::infinity();
        } else if (py::isinstance<py::str>(row["capacity_per_domain_bytes"])) {
            const auto text = trim(row["capacity_per_domain_bytes"].cast<std::string>());
            if (text == "inf" || text == "Inf" || text == "infinity" || text == "Infinity")
                tier.capacity_per_domain_bytes = std::numeric_limits<double>::infinity();
            else
                throw std::invalid_argument("Invalid capacity_per_domain_bytes in memory_tiers");
        } else {
            const double cap = option<double>(row, "capacity_per_domain_bytes");
            if (cap < 0. || std::isnan(cap))
                throw std::invalid_argument("Expected nonnegative capacity_per_domain_bytes");
            tier.capacity_per_domain_bytes = cap;
        }
        tier.bandwidth_bps = option<double>(row, "bandwidth_bps", 0.);
        if (tier.bandwidth_bps < 0. || !std::isfinite(tier.bandwidth_bps))
            throw std::invalid_argument(
                "Expected finite nonnegative bandwidth_bps in memory_tiers"
            );
        const double domains = option<double>(row, "num_domains", 1.);
        if (domains < 1. || !std::isfinite(domains) || domains != std::floor(domains))
            throw std::invalid_argument("Expected positive integer num_domains in memory_tiers");
        tier.num_domains = static_cast<std::size_t>(domains);
        tier.inclusive_with_inner = option<bool>(row, "inclusive_with_inner", false);
        tier.peer_group_size = option<double>(row, "peer_group_size", 1.);
        if (!(tier.peer_group_size > 0. && std::isfinite(tier.peer_group_size)))
            throw std::invalid_argument("Expected positive peer_group_size in memory_tiers");
        tier.persists_across_launches = option<bool>(row, "persists_across_launches", true);
        tier.non_inclusive_storage = option<bool>(row, "non_inclusive_storage", false);
        tier.latency_s = option<double>(row, "latency_s", 0.);
        if (tier.latency_s < 0. || !std::isfinite(tier.latency_s))
            throw std::invalid_argument("Expected finite nonnegative latency_s in memory_tiers");
        tier.q_half_bytes = option<double>(row, "q_half_bytes", 0.);
        if (tier.q_half_bytes < 0. || !std::isfinite(tier.q_half_bytes))
            throw std::invalid_argument("Expected finite nonnegative q_half_bytes in memory_tiers");
        const double ports = option<double>(row, "sub_ports_per_domain", 1.);
        if (ports < 1. || !std::isfinite(ports) || ports != std::floor(ports))
            throw std::invalid_argument(
                "Expected positive integer sub_ports_per_domain in memory_tiers"
            );
        tier.sub_ports_per_domain = static_cast<std::size_t>(ports);
        hierarchy.tiers.push_back(std::move(tier));
    }
    return hierarchy;
}

calibration::CalibratedProfile
parse_calibration(py::handle raw) {
    if (!py::isinstance<py::dict>(raw))
        throw std::invalid_argument("Expected --profile l2_calibration to be an object");
    const auto row = py::reinterpret_borrow<py::dict>(raw);
    calibration::CalibratedProfile cal;
    if (row.contains("theta") && !row["theta"].is_none()) {
        const auto vec = row["theta"].cast<std::vector<double>>();
        if (vec.size() != 5)
            throw std::invalid_argument("Expected 5 elements in l2_calibration.theta");
        for (std::size_t i = 0; i < 5; ++i) {
            if (!std::isfinite(vec[i]))
                throw std::invalid_argument("Expected finite numbers in l2_calibration.theta");
            cal.theta[i] = vec[i];
        }
    }
    if (row.contains("cov") && !row["cov"].is_none()) {
        const auto vec = row["cov"].cast<std::vector<double>>();
        if (vec.size() != 25)
            throw std::invalid_argument("Expected 25 elements in l2_calibration.cov");
        for (std::size_t i = 0; i < 25; ++i) {
            if (!std::isfinite(vec[i]))
                throw std::invalid_argument("Expected finite numbers in l2_calibration.cov");
            cal.cov[i] = vec[i];
        }
    }
    cal.p_cm = option<double>(row, "p_cm", cal.p_cm);
    cal.p_mem = option<double>(row, "p_mem", cal.p_mem);
    cal.sigma_res = option<double>(row, "sigma_res", cal.sigma_res);
    cal.paired_corr_scale = option<double>(row, "paired_corr_scale", cal.paired_corr_scale);
    cal.reg_lambda = option<double>(row, "reg_lambda", cal.reg_lambda);
    cal.n_samples = option<std::size_t>(row, "n_samples", cal.n_samples);
    cal.n_groups = option<std::size_t>(row, "n_groups", cal.n_groups);
    cal.train_mape_pct = option<double>(row, "train_mape_pct", cal.train_mape_pct);
    cal.group_loo_mape_pct = option<double>(row, "group_loo_mape_pct", cal.group_loo_mape_pct);
    cal.converged = option<bool>(row, "converged", cal.converged);
    cal.iterations = option<int>(row, "iterations", cal.iterations);
    if (!(cal.p_cm >= 1. && std::isfinite(cal.p_cm))
        || !(cal.p_mem >= 1. && std::isfinite(cal.p_mem))
        || !(cal.sigma_res >= 0. && std::isfinite(cal.sigma_res))
        || !(cal.paired_corr_scale > 0. && std::isfinite(cal.paired_corr_scale))
        || !(cal.reg_lambda >= 0. && std::isfinite(cal.reg_lambda)))
        throw std::invalid_argument("Invalid numeric parameter in --profile l2_calibration");
    return cal;
}

// A calibrated device record and a deployment query describe the same
// quantities in different units. Explicit deployment fields take precedence.
struct Channel {
    const char* key;
    double scale{1.};
};

double
measurement(py::handle value, std::string_view key) {
    const double result = py::float_(py::reinterpret_borrow<py::object>(value));
    if (result < 0. || !std::isfinite(result))
        throw std::invalid_argument("Expected a nonnegative --profile " + std::string(key));
    return result;
}

void
configure_target(
    app::Request& request,
    const py::dict& args,
    const py::dict& profile,
    const app::Image* image
) {
    namespace machine = transformation::machine;
    request.settings.checkpoint_early_stop = option<bool>(
        profile,
        "checkpoint_early_stop",
        request.settings.backend != transformation::deploy::Backend::Inductor
    );
    request.gpu = option<std::string>(args, "gpu");
    if (request.gpu.empty())
        request.gpu = option<std::string>(profile, "gpu");
    const auto cost_model =
        option<std::string>(args, "cost_model", option<std::string>(profile, "cost_model", "auto"));
    if (cost_model != "auto" && cost_model != "legacy" && cost_model != "ktier")
        throw std::invalid_argument(
            "Unknown cost_model '" + cost_model + "'; expected auto, legacy or ktier"
        );
    const auto objective = option<std::string>(
        args,
        "objective",
        option<std::string>(profile, "objective", "latency")
    );
    const auto criterion = objective_of(objective);
    const auto budget = memory_budget(args, profile);
    if (request.gpu.empty()
        && profile.empty()
        && objective == "latency"
        && !budget
        && cost_model == "auto")
        return;
    // Only a rate lookup needs a concrete format before linkage. Portable
    // queries infer it directly from the resolved arguments, including on
    // a session reprice that reuses the linked image.
    std::string dtype = request.settings.dtype;
    if (dtype.empty()) {
        if (image && image->program)
            dtype = transformation::deploy::target_dtype(
                semantics::entry_signature(*image->program, request.link),
                {},
                request.link.members
            );
        else
            dtype =
                transformation::deploy::target_dtype({}, request.link.inputs, request.link.members);
    }
    machine::Target& target = request.target.emplace();
    if (!request.gpu.empty()) {
        const auto& preset = resources::builtin_target(request.gpu);
        request.settings.vendor = preset.device().vendor;
        target = machine::from_profile(preset, dtype, option<bool>(profile, "eager"));
    } else {
        target = machine::nominal(dtype);
        target.eager = option<bool>(profile, "eager");
    }

    const auto supplied = [&](const char* key) {
        return profile.contains(key) && !profile[key].is_none();
    };
    const auto number =
        [&](const char* key, double fallback, std::initializer_list<Channel> aliases = {}) {
            if (supplied(key))
                return measurement(profile[key], key);
            for (const Channel& alias : aliases)
                if (supplied(alias.key))
                    return measurement(profile[alias.key], alias.key) * alias.scale;
            return fallback;
        };
    // Machine records can serialize counts as JSON 48 or 48.0.
    const auto count =
        [&](const char* key, std::size_t fallback, std::initializer_list<Channel> aliases = {}) {
            const double value = number(key, static_cast<double>(fallback), aliases);
            if (value != std::floor(value)
                || value >= std::ldexp(1., std::numeric_limits<std::size_t>::digits))
                throw std::invalid_argument(std::string("Expected a whole --profile ") + key);
            return static_cast<std::size_t>(value);
        };
    request.settings.vendor = type_label(option(profile, "vendor", request.settings.vendor));
    // A profile may use "device" as a display label. Only a concrete
    // execution placement belongs here, independently of the chip vendor.
    for (const char* key : {"device_type", "backend", "device"}) {
        if (!supplied(key) || !py::isinstance<py::str>(profile[key]))
            continue;
        const auto place = semantics::device_hint(type_label(profile[key]));
        if (place != semantics::Placement::Unspecified) {
            request.settings.placement = place;
            break;
        }
    }

    // Keep quotes for the entire execution, not just its input format:
    // a cast in the program can introduce a different kernel arithmetic.
    // Pricing a new format changes neither the machine nor its calibration.
    const auto quote = [&](const std::string& format) -> machine::Rate& {
        auto [it, created] = target.formats.try_emplace(format);
        if (created)
            it->second.element_bytes = machine::nominal(format).element_bytes;
        return it->second;
    };
    const auto positive_rate = [&](double fallback, std::initializer_list<const char*> keys) {
        for (const char* key : keys) {
            if (!supplied(key))
                continue;
            const double value = measurement(profile[key], key);
            if (value > 0.)
                return value;
        }
        return fallback;
    };
    machine::Rate& primary = quote(dtype);
    const auto overlay = [&](const std::string& format) {
        const std::string key = "F_" + format;
        if (supplied(key.c_str()) || supplied("F") || (format == "bf16" && supplied("F_fp16"))) {
            machine::Rate& record = quote(format);
            record.peak_flops =
                format == "bf16"
                    ? positive_rate(record.peak_flops, {key.c_str(), "F_fp16", "F"})
                    : positive_rate(record.peak_flops, {key.c_str(), "F"});
        }
    };
    overlay(dtype);
    for (const std::string_view format : machine::accelerator_formats)
        if (format != dtype)
            overlay(std::string(format));
    target.scalar_flops =
        supplied("scalar_flops")
            ? measurement(profile["scalar_flops"], "scalar_flops")
            : positive_rate(target.scalar_flops, {"F_fp32", "F"});
    target.sfu_flops =
        supplied("sfu_flops")
            ? measurement(profile["sfu_flops"], "sfu_flops")
            : positive_rate(target.sfu_flops, {"F_sfu"});
    if (supplied("format_rates")) {
        // Both the editable mapping and serialized [format, rate] pairs
        // carry the same override table.
        const py::dict rates(profile["format_rates"]);
        for (const auto& [key, value] : rates) {
            if (value.is_none())
                continue;
            const std::string format(semantics::element_name(type_label(key)));
            const double rate = measurement(value, "format_rates." + format);
            if (rate > 0.) {
                quote(format).peak_flops = rate;
                if (format == "fp32" && !supplied("scalar_flops") && !supplied("F_fp32"))
                    target.scalar_flops = rate;
            }
        }
    }
    // Top-level query overrides are specific to the requested or inferred
    // entry format. They cannot price a different format after a cast.
    primary.peak_flops = number("peak_flops", primary.peak_flops);
    primary.element_bytes = count("element_bytes", primary.element_bytes);
    target.peak_flops = primary.peak_flops;
    target.element_bytes = primary.element_bytes;
    request.settings.checkpoint_us = number("checkpoint_us", 0.);
    target.bandwidth = number("bandwidth", target.bandwidth, {{"BW"}});
    target.launch_us =
        target.eager ? number("launch_us", target.launch_us, {{"tau_eager", 1e6}})
                     : number("launch_us", target.launch_us, {{"tau_graph", 1e6}, {"t", 1e6}});
    target.host_launch_us = number("host_launch_us", target.host_launch_us, {{"tau_eager", 1e6}});
    if (supplied("graph_capture_us"))
        target.graph_capture_us = number("graph_capture_us", 0.);
    target.cache_bytes = number("cache_bytes", target.cache_bytes, {{"sram_bytes"}});
    target.cache_bandwidth =
        number("cache_bandwidth", target.cache_bandwidth, {{"l2_bw_gbs", 1e9}});
    target.shared_bytes =
        number("shared_bytes", target.shared_bytes, {{"sm_sram_bytes"}, {"smem_per_sm_kb", 1024.}});
    target.sms = count("sms", target.sms, {{"sm_count"}});
    target.reuse = count("reuse", request.settings.frozen ? 1024 : 1);
    target.dispatch_us = number("dispatch_us", target.dispatch_us);
    target.dram_seconds = number("dram_seconds", target.dram_seconds);
    target.minimum_gain = number("minimum_gain", target.minimum_gain);
    if (target.minimum_gain > 1)
        throw std::invalid_argument("Expected --profile minimum_gain in [0,1]");
    target.measurements = option<decltype(target.measurements)>(profile, "measurements");
    target.choices = option<decltype(target.choices)>(profile, "choices");
    target.objective = criterion;
    target.memory_budget = budget;
    target.peak_measurements =
        option<decltype(target.peak_measurements)>(profile, "peak_measurements");
    read_programs(request, option<py::dict>(profile, "programs"));

    const auto regime_name = option<std::string>(profile, "cache_regime", "warm");
    if (regime_name == "warm")
        target.cache_regime = resources::CacheRegime::Warm;
    else if (regime_name == "cold")
        target.cache_regime = resources::CacheRegime::Cold;
    else
        throw std::invalid_argument(
            "Unknown --profile cache_regime '" + regime_name + "'; expected warm or cold"
        );
    target.q_half_bytes = number("q_half_bytes", target.q_half_bytes);
    target.triton_wrapper_us =
        number("triton_wrapper_us", target.triton_wrapper_us, {{"tau_triton_py", 1e6}});
    if (supplied("memory_tiers")) {
        target.memory_hierarchy = parse_memory_tiers(profile["memory_tiers"]);
        target.explicit_hierarchy = !target.memory_hierarchy.empty();
        // Hydrate scalar target fields when a custom K-tier hierarchy (e.g. CPU 3-level cache)
        // is supplied without duplicating legacy GPU fields.
        for (const auto& tier : target.memory_hierarchy.tiers) {
            if (tier.tier_class == resources::TierClass::MainMemory) {
                if (target.bandwidth <= 0. && tier.bandwidth_bps > 0.)
                    target.bandwidth = tier.bandwidth_bps;
                if (target.dram_seconds <= 0. && tier.latency_s > 0.)
                    target.dram_seconds = tier.latency_s;
                if (target.q_half_bytes <= 0. && tier.q_half_bytes > 0.)
                    target.q_half_bytes = tier.q_half_bytes;
            } else if (tier.tier_class == resources::TierClass::SharedCache) {
                if (target.cache_bytes <= 0.
                    && std::isfinite(tier.capacity_per_domain_bytes)
                    && tier.capacity_per_domain_bytes > 0.)
                    target.cache_bytes =
                        tier.capacity_per_domain_bytes * static_cast<double>(tier.num_domains);
                if (target.cache_bandwidth <= 0. && tier.bandwidth_bps > 0.)
                    target.cache_bandwidth = tier.bandwidth_bps;
            } else if (tier.tier_class == resources::TierClass::OnChipLocal) {
                if (target.sms == 0 && tier.num_domains > 0)
                    target.sms = tier.num_domains;
            }
        }
    }
    const char* cal_key = nullptr;
    if (supplied("l2_calibration"))
        cal_key = "l2_calibration";
    else if (supplied("calibration"))
        cal_key = "calibration";
    if (cal_key != nullptr)
        target.calibration = parse_calibration(profile[cal_key]);

    const bool has_explicit_z = supplied("uncertainty_z");
    const double default_z = target.calibration.has_value() ? 1.0 : 0.0;
    target.uncertainty_z = number("uncertainty_z", default_z);
    if (cost_model == "legacy") {
        target.ktier_model = false;
        target.explicit_hierarchy = false;
        target.calibration.reset();
        if (!has_explicit_z)
            target.uncertainty_z = 0.;
    } else if (cost_model == "ktier") {
        target.ktier_model = true;
    } else if (
        target.calibration.has_value()
        || target.explicit_hierarchy
        || (profile.contains("q_half_bytes") && target.q_half_bytes > 0.)
        || (has_explicit_z && target.uncertainty_z > 0.)
    ) {
        target.ktier_model = true;
    }

    // A lower shared-memory carveout also bounds one block's allocation.
    auto& limits = target.limits;
    if (limits.supported
        && (supplied("shared_bytes") || supplied("sm_sram_bytes") || supplied("smem_per_sm_kb"))
        && target.shared_bytes > 0) {
        target.shared_bytes = std::min(target.shared_bytes, limits.smem_per_sm);
        limits.smem_per_sm = target.shared_bytes;
        limits.smem_per_cta = std::min(limits.smem_per_cta, limits.smem_per_sm);
    }
}

} // namespace

Options::Options(const py::dict& args, const app::Image* image)
    : stage(args["stage"].cast<std::string>()),
      text(option<bool>(args, "text")),
      diagnostics(option<bool>(args, "diagnostics")),
      library(option<bool>(args, "library")),
      emit_source(option<fs::path>(args, "emit_source")),
      emit_patch(option<fs::path>(args, "emit_patch")),
      project_root(option<fs::path>(args, "project_root")),
      root(option<fs::path>(args, "root")),
      output(option<fs::path>(args, "output")) {
    using app::View;
    using transformation::rewrites::Numerics;
    static const std::map<std::string, View> views{
        {"index", View::Index},
        {"extract", View::Extract},
        {"compile", View::Compile},
        {"link", View::Link},
        {"analyze", View::Analyze},
        {"optimize", View::Optimize}
    };
    const auto view = views.find(stage);
    if (view == views.end())
        throw std::invalid_argument("Unknown source command: " + stage);
    request.view = view->second;
    request.link.entry = option<std::string>(args, "entry");
    if (args.contains("inputs"))
        request.link.inputs = input_types(args["inputs"], false);
    if (args.contains("members"))
        request.link.members = input_types(args["members"], true);
    if (args.contains("bindings"))
        bind_dimensions(request, args["bindings"]);
    const std::string numerics = option<std::string>(args, "semantics", "exact");
    if (numerics == "algebraic")
        request.policy.numerics = Numerics::Algebraic;
    else if (numerics == "numerical")
        request.policy.numerics = Numerics::Numerical;
    else if (numerics != "exact")
        throw std::invalid_argument("Unknown numeric semantics: " + numerics);

    if (request.view != View::Optimize) {
        if (!emit_source.empty() || !emit_patch.empty())
            throw std::invalid_argument("Source export requires stage='optimize'");
        return;
    }
    auto& settings = request.settings;
    settings.backend = backend(option<std::string>(args, "backend", "auto"));
    settings.dispatch = dispatch(option<std::string>(args, "dispatch", "multiversion"));
    settings.instrument_dispatch = option<bool>(args, "instrument_dispatch");
    settings.cuda_graphs = option<bool>(args, "cuda_graphs", settings.cuda_graphs);
    settings.dtype =
        args.contains("dtype") ? semantics::element_name(type_label(args["dtype"])) : "";
    settings.explicit_dtype = !settings.dtype.empty();
    settings.frozen = option<bool>(args, "frozen");
    const auto profile = option<py::dict>(args, "profile");
    settings.decode_steps = option<std::optional<std::size_t>>(args, "decode_steps");
    if (!settings.decode_steps)
        settings.decode_steps = option<std::optional<std::size_t>>(profile, "decode_steps");
    if (settings.decode_steps == 0)
        throw std::invalid_argument("Expected a positive integer for decode_steps");
    settings.inference =
        settings.frozen || option<bool>(args, "inference") || settings.decode_steps.has_value();
    settings.training = option<bool>(args, "training");
    if (settings.training && settings.inference)
        throw std::invalid_argument(
            "Choose --training or --inference/--frozen/--decode-steps for this deployment"
        );
    configure_target(request, args, profile, image);
}

} // namespace proofline::bindings::source
