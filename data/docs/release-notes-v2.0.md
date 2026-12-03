---
doc_id: release-notes-v2.0
title: Release notes v2.0
doc_type: release_notes
api_version: v2
release: "2.0"
effective_date: 2026-03-01
---

# Release notes v2.0

Version 2 is a new major version. Base URL changes to `https://api.boxwell.dev/v2`.

## Rate limits
The rate limit is raised to 120 requests per minute per API key.

## Batch labels
`POST /labels/batch` is removed in v2. Call `POST /labels` once per shipment instead.

## Label formats
New: labels can also be created as `zpl` for thermal printers. `pdf` stays the default.
