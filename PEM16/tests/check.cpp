#include "optim.cuh"

#include <exception>
#include <iostream>
#include <stdexcept>

int main() {
    try {
        wish::test_optim();
        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        std::cout << "[OK] PEM-16 & AdamW\n";
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
    return 0;
}
