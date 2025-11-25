# WizCommerce Integration System - Overview

## Introduction

WizCommerce's integration system connects your business with various ERP, accounting, inventory management, and e-commerce platforms. This document provides a high-level overview of how integrations work within the WizCommerce ecosystem.

## How Integrations Work

### Core Concepts

1. **Pull Operations**: Importing data from external systems into WizCommerce
2. **Push Operations**: Exporting data from WizCommerce to external systems
3. **Sync Types**:
   - **Automated Sync**: Scheduled synchronization that runs automatically
   - **Manual Sync**: User-initiated synchronization
   - **Incremental Sync**: Only syncs data modified since the last sync
   - **Full Sync**: Syncs all data regardless of modification date

### Integration Architecture

Each integration follows a consistent architecture with four main components:

1. **API Client**: Handles authentication and communication with the external system
2. **Controller**: Fetches data from the external system's API
3. **Transformer**: Converts external system data format to WizCommerce format
4. **Exporter**: (For Push operations) Converts WizCommerce data to external system format

### Data Flow

#### Pull Flow (Import)
```
External System → API Client → Controller → Integration Database → Transformer → WizCommerce Database
```

1. **Fetch**: Controller uses API Client to fetch data from external system
2. **Store**: Raw data is stored in integration-specific database tables
3. **Transform**: Transformer processes raw data into WizCommerce format
4. **Sync**: Transformed data is synced to main WizCommerce entities (Buyers, Products, Orders, etc.)

#### Push Flow (Export)
```
WizCommerce Database → Exporter → API Client → External System
```

1. **Prepare**: Exporter fetches data from WizCommerce database
2. **Transform**: Data is converted to external system's format
3. **Send**: API Client sends data to external system
4. **Verify**: Response is logged and verified

### Supported Entities

Different integrations support different entities. Common entities include:

- **Buyer/Customer**: Company information, contacts, addresses
- **Product**: Product catalog, variants, categories
- **Inventory**: Stock levels, warehouse information
- **Order**: Sales orders, purchase orders
- **Invoice**: Invoice documents and line items
- **Shipment**: Shipping information and tracking
- **Payment**: Payment records and transactions
- **Category**: Product categorization
- **Collection**: Product groupings/collections

### Sync Tracking

The system tracks synchronization through:

- **Sync History**: Records of all sync operations with status, timestamps, and metadata
- **Last Sync Date**: Stores the last successful sync time for incremental syncing
- **Sync Status**: IN_PROGRESS, COMPLETED, FAILED, SKIPPED
- **Error Logging**: Detailed error logs for troubleshooting failed syncs

### Configuration

Each integration requires configuration settings including:

- **Authentication Credentials**: API keys, tokens, OAuth credentials
- **Entity Mapping**: Field mappings between external system and WizCommerce
- **Sync Settings**: Sync frequency, batch sizes, filters
- **Workflows**: Custom business logic for data transformation

## Integration Types

### 1. API-Based Integrations
Direct API connections with real-time or scheduled sync:
- QuickBooks Online
- NetSuite
- Shopify
- SOS Inventory
- Fishbowl
- Sage Brook
- Business Central
- SAP
- XORO
- Order Desk
- BigCommerce

### 2. File-Based Integrations
CSV/Excel file imports via FTP/S3:
- S3/FTP Integration
- Alliance
- Tremont
- JLN Public

### 3. Hybrid Integrations
Combination of API and file-based:
- Art Studios
- Sage 100

## Workflow System

The integration workflow system allows customizing data transformation:

- **Pre-Processing**: Modify data before transformation
- **Custom Mapping**: Define custom field mappings using configuration
- **Post-Processing**: Apply business rules after transformation
- **Validation**: Validate data before syncing to WizCommerce

## Error Handling

The system includes comprehensive error handling:

- **Retry Logic**: Automatic retries for temporary failures
- **Error Logging**: Detailed logs stored in database
- **Notifications**: Email notifications for sync failures
- **Partial Success**: Continues processing even if some records fail

## Best Practices

1. **Incremental Sync**: Use incremental sync for large datasets
2. **Batch Processing**: Large datasets are processed in batches
3. **Monitoring**: Regularly check sync history for failures
4. **Testing**: Test mappings with small datasets first
5. **Backup**: Keep backups before full syncs

## Limitations

Common limitations across integrations:

- **Rate Limits**: External APIs may have rate limiting
- **Data Volume**: Large datasets may take time to sync
- **Field Mapping**: Not all fields may map between systems
- **Real-time**: Most integrations are near real-time, not instant
- **Bi-directional**: Some integrations are unidirectional (pull or push only)

## Getting Help

For integration-specific questions:
1. Refer to individual integration documentation
2. Check sync history for error messages
3. Review field mappings in integration settings
4. Contact WizCommerce support with sync IDs for troubleshooting
