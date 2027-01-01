#pragma once
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

// Filesystem APIs consume UTF-8. On Windows main(char**) first loses data
// in the process ANSI code page, even when the compiler uses /utf-8.
static int run_utf8(int argc, char** argv);
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    try {
        std::vector<std::string> text;
        std::vector<char*> args;
        text.reserve(argc);
        for (int i=0;i<argc;++i) text.push_back(std::filesystem::path(argv[i]).u8string());
        for (auto& s:text) args.push_back(s.data());
        args.push_back(nullptr);
        return run_utf8(argc,args.data());
    } catch (const std::exception& e) {
        std::cerr << "argument conversion: " << e.what() << '\n';
        return 1;
    }
}
#else
int main(int argc,char** argv) { return run_utf8(argc,argv); }
#endif
