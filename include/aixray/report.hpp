// Markdown rendering of AIXRay result documents.
//
// Accepts any document AIXRay writes ("aixray.run.v1", "aixray.compare.v1",
// "aixray.fuzz.v1", "aixray.benchmark.v1", "aixray.regression.v1") and
// produces a report with the same structure for each: summary, workload,
// environment, results, detected anomalies, evidence, possible causes and
// reproduction. Facts (measured or compared values) and hypotheses (possible
// causes) are kept in separate sections; when the evidence supports no
// specific cause, the report says the cause is unknown.
#pragma once

#include <optional>
#include <string>

#include "aixray/json.hpp"

namespace aixray {

// nullopt + `error` when the document is not a recognized AIXRay result.
std::optional<std::string> markdown_report(const json::Value& document, std::string& error);

}  // namespace aixray
