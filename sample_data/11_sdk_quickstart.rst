Event Bus SDK Quickstart
======================

Overview
--------

The Event Bus SDK provides an asynchronous client for publishing domain events and consuming partitioned streams with at-least-once delivery guarantees.

Installation
------------

Install the core package with Python 3.9 or newer::

    pip install event-bus-sdk

Basic Usage
-----------

Publish a JSON payload to a topic and commit consumer offsets automatically:

- Configure ``RETRY_MAX_ATTEMPTS=5`` with exponential backoff starting at 500ms.
- Route messages that exceed max delivery attempts to ``<topic>.dlq`` (Dead-Letter Queue).
- Always close the producer client on shutdown to flush buffered batches.
