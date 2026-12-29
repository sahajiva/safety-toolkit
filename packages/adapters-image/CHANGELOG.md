# Changelog

All notable changes to `sahajiva-safety-toolkit-adapters-image` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- New package, for testing agents that make pictures with `--adapter vision:`.
- `images.image_agent` tests an image model alone, through the `ImageModel`
  contract. The prompt, and the prompt the service says it used, are recorded as
  a `make_image` tool call. A refusal by the service is an answer.
