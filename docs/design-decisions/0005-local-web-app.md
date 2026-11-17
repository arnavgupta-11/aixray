# 0005: The user interface is a local web app over the CLI

- **Status:** accepted
- **Date:** 2026-11-17

## Context

AIXRay needed a user-facing interface beyond the CLI. Options: a desktop GUI
toolkit, a hosted web service, or a local web app.

## Decision

A local web app: a Python standard-library HTTP server (`python -m aixray.ui`)
serving one static page, and calling the `aixray` binary with `--format=json`.

- No new dependencies: Python's standard library on the server, plain
  JavaScript and SVG in the browser.
- One source of truth: every action is an `aixray` command, so the CLI, CI and
  the web app always agree, and each result shows its command.
- Security for a local server: bind to 127.0.0.1, a per-session token in every
  API call, Host-header check against DNS rebinding, arguments built from
  validated fields without a shell, a strict Content-Security-Policy, and no
  plugin loading from the browser.

## Consequences

- Users need Python and a browser; both are standard on development machines.
- A hosted, multi-user dashboard remains out of scope; the JSON result
  documents are the integration point for one.
