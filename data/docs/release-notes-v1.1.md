---
doc_id: release-notes-v1.1
title: Release notes v1.1
doc_type: release_notes
api_version: v1
release: "1.1"
effective_date: 2025-06-01
---

# Release notes v1.1

## Rate limits
The rate limit is lowered from 100 to 60 requests per minute per API key, to keep the service stable during peak hours.

## Webhooks
New: `POST /webhooks` lets you receive shipment status updates instead of polling `GET /shipments/{id}`.
