---
doc_id: api-reference
title: Boxwell API reference
doc_type: api_reference
api_version: v2
effective_date: 2026-03-01
---

# Boxwell API reference

Boxwell is an API for creating shipments and printing shipping labels. All endpoints live under `https://api.boxwell.dev/v2`.

## Authentication
Send your API key in the `Authorization: Bearer <key>` header on every request. Requests without a valid key return `BXW-401`.

## Rate limits
Requests are limited to 120 requests per minute per API key. Going over the limit returns `BXW-429`. The `Retry-After` header says how many seconds to wait.

## Create a shipment
`POST /shipments` creates a shipment. Required fields: `from_address`, `to_address` and `weight_grams`. The response contains the shipment `id`.

## Get a shipment
`GET /shipments/{id}` returns a shipment and its status: `created`, `in_transit` or `delivered`. An unknown `id` returns `BXW-404`.

## Create a label
`POST /labels` creates one shipping label for an existing shipment. Required field: `shipment_id`. Optional field: `format` (see Label formats). A shipment can have only one label; a second call returns `BXW-409`.

## Get a label
`GET /labels/{id}` returns the label and a `download_url` that stays valid for 24 hours.

## Label formats
Labels can be created as `pdf` (the default) or `zpl` for thermal printers.

## Get rates
`GET /rates` returns shipping prices for a route. Query parameters: `from_zip`, `to_zip` and `weight_grams`. Boxwell ships within the United States and Canada only.

## Webhooks
`POST /webhooks` registers a URL. Boxwell sends a `POST` to that URL when a shipment status changes. Failed deliveries are retried 3 times.
