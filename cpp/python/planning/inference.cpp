#include "proofline/inference.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;
using namespace proofline::inference;

void
bind_inference(py::module_& m) {
    py::enum_<Routing>(m, "Routing")
        .value("BALANCED", Routing::Balanced)
        .value("COLLAPSED", Routing::Collapsed)
        .value("INDEPENDENT", Routing::Independent);
    py::enum_<Limiter>(m, "Limiter")
        .value("COMPUTE", Limiter::Compute)
        .value("MEMORY", Limiter::Memory)
        .value("SERIAL", Limiter::Serial)
        .value("NONE", Limiter::None);
    py::class_<Mixer>(m, "Mixer")
        .def(
            py::init<
                Count,
                Count,
                Count,
                Count,
                Count,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double,
                double
            >(),
            py::arg("layers"),
            py::arg("global_layers"),
            py::arg("sliding_layers"),
            py::arg("window"),
            py::arg("sparse_budget"),
            py::arg("width"),
            py::arg("query_heads"),
            py::arg("kv_heads"),
            py::arg("key_width"),
            py::arg("value_width"),
            py::arg("decode_width"),
            py::arg("kv_elements"),
            py::arg("attention_params"),
            py::arg("attention_period"),
            py::arg("state_width"),
            py::arg("state_elements")
        )
        .def_readonly("layers", &Mixer::layers)
        .def_readonly("global_layers", &Mixer::global_layers)
        .def_readonly("sliding_layers", &Mixer::sliding_layers)
        .def_readonly("window", &Mixer::window)
        .def_readonly("sparse_budget", &Mixer::sparse_budget)
        .def_readonly("width", &Mixer::width)
        .def_readonly("query_heads", &Mixer::query_heads)
        .def_readonly("kv_heads", &Mixer::kv_heads)
        .def_readonly("key_width", &Mixer::key_width)
        .def_readonly("value_width", &Mixer::value_width)
        .def_readonly("decode_width", &Mixer::decode_width)
        .def_readonly("kv_elements", &Mixer::kv_elements)
        .def_readonly("attention_params", &Mixer::attention_params)
        .def_readonly("attention_period", &Mixer::attention_period)
        .def_readonly("state_width", &Mixer::state_width)
        .def_readonly("state_elements", &Mixer::state_elements);
    py::class_<FeedForward>(m, "FeedForward")
        .def(
            py::init<double, double, double, double, Count, Count, Count, Count>(),
            py::arg("matrices"),
            py::arg("dense_width"),
            py::arg("expert_width"),
            py::arg("shared_width"),
            py::arg("moe_layers"),
            py::arg("experts"),
            py::arg("selected"),
            py::arg("shared")
        )
        .def_readonly("matrices", &FeedForward::matrices)
        .def_readonly("dense_width", &FeedForward::dense_width)
        .def_readonly("expert_width", &FeedForward::expert_width)
        .def_readonly("shared_width", &FeedForward::shared_width)
        .def_readonly("moe_layers", &FeedForward::moe_layers)
        .def_readonly("experts", &FeedForward::experts)
        .def_readonly("selected", &FeedForward::selected)
        .def_readonly("shared", &FeedForward::shared);
    py::class_<Embedding>(m, "Embedding")
        .def(
            py::init<double, double, double, double, bool, bool>(),
            py::arg("vocabulary"),
            py::arg("vision_params"),
            py::arg("vision_work"),
            py::arg("lookup_rows"),
            py::arg("tied"),
            py::arg("full_logits")
        );
    py::class_<Architecture>(m, "Architecture")
        .def(
            py::init<Mixer, FeedForward, Embedding>(),
            py::arg("mixer"),
            py::arg("ff"),
            py::arg("embedding")
        )
        .def_readonly("mixer", &Architecture::mixer)
        .def_readonly("ff", &Architecture::ff)
        .def_readonly("embedding", &Architecture::embedding)
        .def_readonly("mixer_params", &Architecture::mixer_params)
        .def_readonly("dense_mlp_params", &Architecture::dense_mlp_params)
        .def_readonly("shared_moe_params", &Architecture::shared_moe_params)
        .def_readonly("routed_moe_params", &Architecture::routed_moe_params)
        .def_property_readonly(
            "moe_layers",
            [](const Architecture& model) { return model.ff.moe_layers; }
        )
        .def_property_readonly(
            "global_layers",
            [](const Architecture& model) { return model.mixer.global_layers; }
        )
        .def_property_readonly("sliding_layers", [](const Architecture& model) {
            return model.mixer.sliding_layers;
        });
    py::class_<Machine>(m, "Machine")
        .def(
            py::init<double, double, double, double>(),
            py::arg("tensor_rate"),
            py::arg("scalar_rate"),
            py::arg("bandwidth"),
            py::arg("launch_seconds")
        )
        .def_readonly("tensor_rate", &Machine::tensor_rate)
        .def_readonly("scalar_rate", &Machine::scalar_rate)
        .def_readonly("bandwidth", &Machine::bandwidth)
        .def_readonly("launch_seconds", &Machine::launch_seconds);
    py::class_<Precision>(m, "Precision")
        .def(
            py::init<double, double, double, double, double, bool, double>(),
            py::arg("weight_bytes"),
            py::arg("activation_bytes"),
            py::arg("kv_bytes"),
            py::arg("head_bytes"),
            py::arg("unpack_cost"),
            py::arg("unpack_head"),
            py::arg("embed_bytes") = 0.0
        )
        .def_readonly("weight_bytes", &Precision::weight_bytes)
        .def_readonly("activation_bytes", &Precision::activation_bytes)
        .def_readonly("kv_bytes", &Precision::kv_bytes)
        .def_readonly("head_bytes", &Precision::head_bytes)
        .def_readonly("embed_bytes", &Precision::embed_bytes);
    py::class_<Coefficients>(m, "Coefficients")
        .def(
            py::init<double, double, double, double, double, double, Count, Count>(),
            py::arg("activation_flops"),
            py::arg("norm_flops"),
            py::arg("rotary_flops"),
            py::arg("softmax_flops"),
            py::arg("scan_flops"),
            py::arg("state_bytes"),
            py::arg("compressed_stride"),
            py::arg("unpack_rows")
        );
    py::class_<Request>(m, "Request")
        .def(
            py::init<Count, Count, Count, Count, Routing>(),
            py::arg("prompt"),
            py::arg("generated"),
            py::arg("cached"),
            py::arg("images"),
            py::arg("routing")
        );
    py::class_<Layer>(m, "Layer")
        .def_readonly("compute_params", &Layer::compute_params)
        .def_readonly("read_params", &Layer::read_params)
        .def_readonly("stored_params", &Layer::stored_params)
        .def_readonly("active_width", &Layer::active_width);
    py::class_<Demand>(m, "Demand")
        .def_readonly("tensor_flops", &Demand::tensor_flops)
        .def_readonly("scalar_flops", &Demand::scalar_flops)
        .def_readonly("traffic_bytes", &Demand::traffic_bytes)
        .def_readonly("stages", &Demand::stages);
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("prefill_floor", &Estimate::prefill_floor)
        .def_readonly("prefill_time", &Estimate::prefill_time)
        .def_readonly("prefill_flops", &Estimate::prefill_flops)
        .def_readonly("prefill_bytes", &Estimate::prefill_bytes)
        .def_readonly("decode_time", &Estimate::decode_time)
        .def_readonly("first_time", &Estimate::first_time)
        .def_readonly("last_time", &Estimate::last_time)
        .def_readonly("decode_flops", &Estimate::decode_flops)
        .def_readonly("decode_bytes", &Estimate::decode_bytes)
        .def_readonly("kv_read", &Estimate::kv_read)
        .def_readonly("kv_write", &Estimate::kv_write)
        .def_readonly("kv_retained", &Estimate::kv_retained)
        .def_readonly("state_bytes", &Estimate::state_bytes)
        .def_readonly("active_params", &Estimate::active_params)
        .def_readonly("stored_params", &Estimate::stored_params)
        .def_readonly("weights_bytes", &Estimate::weights_bytes)
        .def_readonly("step_weights_bytes", &Estimate::step_weights_bytes)
        .def_readonly("kv_equals_weights", &Estimate::kv_equals_weights)
        .def_readonly("prefill_limiter", &Estimate::prefill_limiter)
        .def_readonly("decode_limiter", &Estimate::decode_limiter);
    py::class_<Replica>(m, "Replica")
        .def(
            py::init<double, double, double, Count, Count>(),
            py::arg("latency_seconds"),
            py::arg("seconds_per_token"),
            py::arg("prefill_fraction"),
            py::arg("replicas"),
            py::arg("prefill_tokens")
        );
    py::class_<BatchPoint>(m, "BatchPoint")
        .def_readonly("batch", &BatchPoint::batch)
        .def_readonly("ttft_ms", &BatchPoint::ttft_ms)
        .def_readonly("pure_tpot_ms", &BatchPoint::pure_tpot_ms)
        .def_readonly("tpot_ms", &BatchPoint::tpot_ms)
        .def_readonly("throughput", &BatchPoint::throughput);
    py::class_<Plan>(m, "Plan")
        .def(
            py::init<Architecture, Machine, Precision, Coefficients, Request>(),
            py::arg("architecture"),
            py::arg("device"),
            py::arg("precision"),
            py::arg("costs"),
            py::arg("request")
        )
        .def_readonly("architecture", &Plan::architecture)
        .def_readonly("device", &Plan::device)
        .def_readonly("precision", &Plan::precision)
        .def_readonly("costs", &Plan::costs)
        .def_readonly("request", &Plan::request)
        .def("evaluate", &Plan::evaluate, py::call_guard<py::gil_scoped_release>())
        .def("decode_steps", &Plan::decode_steps, py::call_guard<py::gil_scoped_release>())
        .def("sweep", [](const Plan& plan, Replica replica, const std::vector<Count>& batches) {
            py::gil_scoped_release release;
            return plan.sweep(replica, batches);
        });
    py::class_<PackedModel>(m, "PackedModel")
        .def(
            py::init<double, double, double, double, double, double, double, double, Count>(),
            py::arg("always_bytes"),
            py::arg("expert_bytes"),
            py::arg("selected_fraction"),
            py::arg("active_params"),
            py::arg("attention_elements"),
            py::arg("state_elements"),
            py::arg("kv_bytes"),
            py::arg("stages"),
            py::arg("sparse_budget")
        );
    py::class_<PackedResult>(m, "PackedResult")
        .def_readonly("prefill_flops", &PackedResult::prefill_flops)
        .def_readonly("prefill_seconds", &PackedResult::prefill_seconds)
        .def_readonly("decode_seconds", &PackedResult::decode_seconds)
        .def_readonly("verify_seconds", &PackedResult::verify_seconds);

    m.def("layer", &layer);
    m.def("evaluate_packed", &evaluate_packed, py::call_guard<py::gil_scoped_release>());
}
} // namespace proofline::bindings
