# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability
reporting (Security → Report a vulnerability) on this repository. Include the
AIXRay version, the command, and a manifest or input that reproduces the
problem. You can expect an acknowledgement within a week.

## Scope and design

- **Manifests and result files** are untrusted input. The JSON reader limits
  nesting depth and file size (64 MiB), checks integer and size overflow, and
  is fuzzed under AddressSanitizer and UndefinedBehaviorSanitizer.
- **Plugins** (`--plugin`) are native code that runs with AIXRay's
  privileges. They are loaded only when named explicitly and never from the web
  app. Treat a plugin like any executable you run.
- **The web app** listens on 127.0.0.1 only, requires a per-session token and
  a localhost Host header, runs only the `aixray` binary without a shell, and
  serves a strict Content-Security-Policy. Do not expose it on a network
  interface.
