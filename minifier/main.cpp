#include "mini.h"
#include "eval.h"

int main(int argc, char *argv[])
{
    // Replace eval.cpp data
    if (argc > 1 && std::string(argv[1]) == "eval") {
        std::ifstream in("src/eval.cpp");

        std::string line;
        std::string str;

        while (std::getline(in, line)) {
            if (line.find("#define DATA_STR") != std::string::npos) {
                break;
            }

            str += line + "\n";
        }

        in.close();

        std::ofstream out("src/eval.cpp");

        out << str + get_eval_str();

        out.close();

        return 0;
    }

    std::string_view target = argc > 1 ? argv[1] : "native";
    bool is_bench = target == "bench" || target == "nnue-bench";
    bool is_tcec = target == "tcec";
    bool is_nnue = target == "nnue" || target == "nnue-bench";
    std::string_view mode = (is_bench || is_nnue) ? (argc > 2 ? argv[2] : "native") : target;
    if (!is_tcec && mode != "native" && mode != "portable") {
        std::cerr << "Expected native or portable mode\n";
        return 1;
    }

    // Create output file
    std::string output;

    output += "#include<bits/stdc++.h>\n";

    // Unify all source code files
    bool nano = !is_nnue && !is_tcec;
    // The launcher compiles with -march=native. Use the portable attack
    // generator on other CPUs or when packaging for a different host.
    bool pext = false;
#ifdef __x86_64__
    pext = !is_tcec && mode != "portable" && __builtin_cpu_supports("bmi2");
#endif
    bool threats = is_nnue && argc > 3 && std::string_view(argv[3]) == "threats";
    std::string_view search = threats && argc > 4 ? argv[4] : "";
    bool t48 = threats && argc > 5 && std::string_view(argv[5]) == "t48";
    if (!search.empty() && search != "teacher" && search != "effort" && search != "lmr" &&
        search != "checks" && search != "prune" && search != "reduced" && search != "adaptive") {
        std::cerr << "Unknown Mini search variant\n";
        return 1;
    }
    auto str = get_unified(is_nnue, nano, pext, is_bench, threats, search, t48);

    // Replace scores
    str = get_replaced_scores(str);

    // Find all the constants
    // The TCEC smoke test uses the ordinary 8 MiB table instead of 256 GiB.
    bool small_hash = is_tcec && argc > 2 && std::string_view(argv[2]) == "small";
    auto constants = get_constants(str, is_tcec && !small_hash);

    // Remove define
    str = get_removed_define(str);

    // Remove comments
    str = get_removed_comments(str);

    // Get the tokens
    auto tokens = get_tokens(str);

    // Replace constants
    tokens = get_replaced_constants(tokens, constants);

    // Remove white space
    tokens = get_removed_spaces(tokens);

    // Get scopes stats
    std::vector<Scope> dummy;
    auto global_scope = get_scope(ScopeType::GLOBAL, "global", {}, dummy, 0, tokens).first;
    
    // For debuging purpose
    // auto stat_str = print_scope(global_scope, 0);
    // auto file_stat = std::ofstream("stat.txt", std::ios::out);
    // file_stat << stat_str;
    // file_stat.close();

    // Transform from stats to names' ids
    auto scope_id = get_scope_id(global_scope, {});
    
    // For debuging purpose
    // auto id_str = print_scope_id(scope_id, 0);
    // auto file_id = std::ofstream("id.txt", std::ios::out);
    // file_id << id_str;
    // file_id.close();

    // Replace with ir names
    auto end = get_replace_ir(scope_id, {}, scope_id.children, tokens, 0);

    // Rename
    tokens = get_renamed(tokens, nano);

    tokens = get_removed_redundant_math(tokens);
    // On LP64 both suffixes give 64-bit shifts. Never rewrite string data.
    if (nano && sizeof(unsigned long) == 8) {
        bool quoted = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto& token = tokens[i];
            if (is_in_string(tokens, i)) quoted = !quoted;
            if (!quoted && token.ends_with("ull") && std::isdigit(static_cast<unsigned char>(token.front())))
                token.pop_back();
        }
    }

    // Add to output
    for (auto& token : tokens) {
        output.append(token);
    }

    // Print to stdout
    if (!is_bench || is_nnue) {
        std::cout << output;
    }

    if (is_nnue) return 0;

    auto file = std::ofstream("mini.cpp", std::ios::out);

    file << output;
    file.close();

    return 0;
};