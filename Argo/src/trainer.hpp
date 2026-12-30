#pragma once
#include <string>
#include <vector>

namespace wish {
// UTF-8 arguments without the executable name. Throws on invalid input or CUDA failure.
void run(const std::vector<std::string>& args);
}
