#include "trainer.hpp"
#include <iostream>
#include <filesystem>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
#else
int main(int argc, char** argv) {
#endif
    try {
        std::vector<std::string> args;
        for(int i=1;i<argc;i++) args.push_back(std::filesystem::path(argv[i]).u8string());
        wish::run(args);
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
