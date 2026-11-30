---
doc_id: release-notes-v1.0
title: Release notes v1.0
doc_type: release_notes
api_version: v1
release: "1.0"
effective_date: 2025-01-15
---

# Release notes v1.0

First public release of the Boxwell API.

## Rate limits
Requests are limited to 100 requests per minute per API key.

## Batch labels
`POST /labels/batch` creates up to 50 labels in one call. Send a list of `shipment_id` values in the `shipment_ids` field.

## Label formats
Labels are created as `pdf` only.
