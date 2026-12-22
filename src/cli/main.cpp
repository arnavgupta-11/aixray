// aixray command-line interface.
//
// Exit codes:
//   0  success
//   1  the command found a problem: invalid workload, failed run or
//      comparison, fuzzing failures, a performance regression (or, with
//      --strict, any warning)
//   2  command-line usage error, or an output file could not be written

#include <iostream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "cli.hpp"

#ifndef AIXRAY_VERSION
#define AIXRAY_VERSION "unknown"
#endif

namespace {

void print_usage(std::ostream& out) {
  out << "aixray " AIXRAY_VERSION
         " - portable AI workload validation, differential testing, fuzzing and\n"
         "performance regression diagnosis\n"
         "\n"
         "usage: aixray <command> [options]\n"
         "\n"
         "commands:\n"
         "  validate <manifest>    Check schema, graph and operation contracts (--backend: also capabilities).\n"
         "  run <manifest>         Execute on one backend and summarize every tensor.\n"
         "  compare <manifest>     Run a reference and a candidate backend and compare them tensor by tensor,\n"
         "                         or compare two saved runs (--reference-run, --candidate-run).\n"
         "  fuzz <manifest>        Generate variants (shapes, values), compare each, minimize the first failure.\n"
         "  benchmark <manifest>   Measure cold start, execution and end-to-end time with warm-up and repeats.\n"
         "  regression             Compare two benchmark files (--baseline, --current).\n"
         "  report <result.json>   Render any AIXRay result file as a Markdown report.\n"
         "  backends               List backends and their capabilities.\n"
         "  version | help\n"
         "\n"
         "common options:\n"
         "  --format=text|json     Output format (default text).\n"
         "  --output=FILE          Write the full JSON result (report: the Markdown) to FILE.\n"
         "  --strict               Treat warnings as failures.\n"
         "  --plugin=LIB.so        Load a backend plugin (repeatable). Plugins run with full privileges.\n"
         "\n"
         "backend selection:\n"
         "  --backend=NAME         validate, run, benchmark (default cpu).\n"
         "  --reference=NAME       compare, fuzz (default cpu).\n"
         "  --candidate=NAME       compare, fuzz (default cpu-fast).\n"
         "  --inject=FAULT         Mock backend fault: none, perturb, nan, remainder-bug, fail, delay,\n"
         "                         nondeterministic. Implies the mock backend when no backend is named.\n"
         "  --target=OP            Operation the fault applies to (default: the first one).\n"
         "  --magnitude=X          Relative error for perturb/nondeterministic (default 1e-3).\n"
         "  --delay-us=N           Microseconds per targeted operation for delay (default 1000).\n"
         "\n"
         "compare:   --atol=X --rtol=X (override the manifest)  --repeat=N (detect nondeterminism)\n"
         "           --reference-run=FILE --candidate-run=FILE  --save-failure=DIR\n"
         "fuzz:      --cases=N (100) --seed=N (0) --max-dim=N (32) --no-shapes --no-values --no-minimize\n"
         "           --atol=X --rtol=X  --save-dir=DIR\n"
         "benchmark: --warmup=N (10) --iterations=N (100)\n"
         "regression: --baseline=FILE --current=FILE (each repeatable; 3+ runs per side for a definitive verdict)\n"
         "           --threshold=PERCENT (5) --noise-factor=K (3)\n"
         "run:       --values (include tensor values in --format=json output)\n"
         "\n"
         "exit codes: 0 ok, 1 problem found, 2 usage error.  Docs: docs/ in the repository.\n";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace aixray::cli;
  std::vector<std::string_view> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  if (args.empty()) {
    print_usage(std::cerr);
    return kExitUsage;
  }
  const std::string_view command = args.front();
  const std::vector<std::string_view> rest(args.begin() + 1, args.end());

  if (command == "help" || command == "--help" || command == "-h") {
    print_usage(std::cout);
    return kExitOk;
  }
  if (command == "version" || command == "--version") {
    std::cout << "aixray " << AIXRAY_VERSION << "\n";
    return kExitOk;
  }
  if (command == "validate") return cmd_validate(rest);
  if (command == "run") return cmd_run(rest);
  if (command == "compare") return cmd_compare(rest);
  if (command == "fuzz") return cmd_fuzz(rest);
  if (command == "benchmark") return cmd_benchmark(rest);
  if (command == "regression") return cmd_regression(rest);
  if (command == "report") return cmd_report(rest);
  if (command == "backends") return cmd_backends(rest);
  return usage_error("unknown command '" + std::string(command) + "'");
}
