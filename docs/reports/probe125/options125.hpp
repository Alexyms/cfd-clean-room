// The programs' command line ("--name value" pairs after the mode) and their
// records, one JSON object a line.

#pragma once

#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>

namespace probe {

struct options {
    std::string mode;
    std::map<std::string, std::string> values;

    options(int argc, char** argv) {
        if (argc > 1) mode = argv[1];
        for (int a = 2; a + 1 < argc; a += 2) values[std::string(argv[a]).substr(2)] = argv[a + 1];
    }
    std::string text(const std::string& name, const std::string& otherwise) const {
        const auto found = values.find(name);
        return found == values.end() ? otherwise : found->second;
    }
    double number(const std::string& name, double otherwise) const {
        const auto found = values.find(name);
        return found == values.end() ? otherwise : std::atof(found->second.c_str());
    }
    int integer(const std::string& name, int otherwise) const {
        return int(number(name, otherwise));
    }
};

class record {
public:
    record(const options& o, const std::string& program) {
        add("program", program);
        add("mode", o.mode);
        const char* commit = std::getenv("PROBE125_COMMIT");
        add("commit", std::string(commit == nullptr ? "" : commit));
        for (const auto& [name, value] : o.values) {
            if (name != "out") add("option_" + name, value);
        }
    }
    void add(const std::string& name, const std::string& value) {
        key(name) << '"' << value << '"';
    }
    void add(const std::string& name, const char* value) { add(name, std::string(value)); }
    void add(const std::string& name, double value) {
        char text[40];
        // JSON has no NaN and no infinity.
        std::snprintf(text, sizeof text, value - value == 0.0 ? "%.12g" : "null", value);
        key(name) << text;
    }
    template <class List>
    void add_list(const std::string& name, const List& list) {
        key(name) << '[';
        const char* comma = "";
        for (const double value : list) {
            char text[40];
            std::snprintf(text, sizeof text, value - value == 0.0 ? "%.12g" : "null", value);
            body_ << comma << text;
            comma = ", ";
        }
        body_ << ']';
    }
    // Appends the line to the file of --out, and prints it.
    void write(const options& o) const {
        const std::string line = "{" + body_.str() + "}\n";
        std::fputs(line.c_str(), stdout);
        std::fflush(stdout);
        const std::string path = o.text("out", "");
        if (path.empty()) return;
        std::FILE* file = std::fopen(path.c_str(), "a");
        if (file == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            std::exit(2);
        }
        std::fputs(line.c_str(), file);
        std::fclose(file);
    }

private:
    std::ostringstream& key(const std::string& name) {
        if (!body_.str().empty()) body_ << ", ";
        body_ << '"' << name << "\": ";
        return body_;
    }
    std::ostringstream body_;
};

}  // namespace probe
