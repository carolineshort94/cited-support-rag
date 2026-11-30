---
doc_id: troubleshooting
title: Troubleshooting runbook
doc_type: troubleshooting
api_version: all
effective_date: 2026-03-01
---

# Troubleshooting runbook

Every Boxwell error response has a `code` field. Find the code below.

## BXW-401 Unauthorized
Cause: the API key is missing, wrong or revoked.
Fix: send the key as `Authorization: Bearer <key>`. Check the key in your dashboard and create a new one if it was revoked.

## BXW-404 Not Found
Cause: the shipment or label `id` does not exist, or it belongs to another account.
Fix: check the `id` from the create response. IDs are case sensitive.

## BXW-409 Conflict
Cause: the shipment already has a label.
Fix: fetch the existing label with `GET /labels/{id}` instead of creating a new one.

## BXW-422 Unprocessable Entity
Cause: a required field is missing or invalid, for example a negative `weight_grams`.
Fix: read the `errors` list in the response. It names each invalid field.

## BXW-429 Too Many Requests
Cause: you went over the rate limit for your API version.
Fix: wait the number of seconds in the `Retry-After` header, then retry. Spread requests out or add backoff.
