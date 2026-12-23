# Northstar Cloud Platform Overview

Northstar Cloud is a multi-region application platform designed for high-availability APIs, background job queues, and distributed telemetry pipelines.

## Core Architecture

- **Edge API Gateway**: Terminates TLS 1.3 traffic, validates bearer tokens, and enforces per-tenant rate limits (`1,200 requests/minute` standard tier, `10,000 requests/minute` enterprise tier).
- **Regional Compute Clusters**: Stateless worker pools deployed across three availability zones (`us-east`, `eu-central`, `ap-south`) with automatic health-based failover.
- **Event Bus**: Partitioned pub/sub messaging backbone retaining events for 7 days by default (30 days on enterprise plans).

## Service Level Agreement (SLA)

The Enterprise SLA guarantees **99.95% monthly uptime** across all production gateway endpoints. Planned maintenance windows are announced at least 72 hours in advance and execute with rolling zero-downtime drains.

## Authentication & Token Rotation

Clients authenticate using short-lived OAuth 2.0 access tokens (TTL: 3600 seconds) paired with rotating refresh tokens. Revoked tokens propagate across all edge nodes within 15 seconds.
