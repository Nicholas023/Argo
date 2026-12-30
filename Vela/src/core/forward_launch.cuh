#pragma once

#include <vela/attention.hpp>

namespace vela {
void launch_forward_baseline(const AttentionConfig& config, const ForwardArgs& args);
void launch_forward(const AttentionConfig&, const ForwardArgs&);
void launch_backward(const AttentionConfig&, const BackwardArgs&);
} // namespace vela
