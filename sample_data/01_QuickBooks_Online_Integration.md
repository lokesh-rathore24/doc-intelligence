# QuickBooks Online Integration

## Overview

The QuickBooks Online (QBO) integration connects WizCommerce with Intuit's QuickBooks Online accounting platform. This integration enables seamless synchronization of customers, orders (invoices), inventory, and payments between both systems.

## How It Works

### Authentication
- **OAuth 2.0**: Uses OAuth 2.0 authorization flow
- **Refresh Tokens**: Automatically refreshes access tokens when expired
- **Realm ID**: Requires QuickBooks company ID (realm_id) for API calls
- **Token Management**: Stores and automatically updates refresh tokens

### Connection Setup
1. Admin provides QuickBooks Client ID and Client Secret
2. User authorizes WizCommerce access to their QuickBooks company
3. System receives authorization code and exchanges it for access/refresh tokens
4. Integration stores tokens securely for automatic syncing

### Data Sync Flow

#### Pull Operations (Import from QuickBooks to WizCommerce)
1. **Fetch Data**: System queries QuickBooks API with last sync date
2. **Store Raw Data**: Stores QuickBooks data in integration tables
3. **Transform**: Converts QuickBooks format to WizCommerce format
4. **Import**: Creates or updates records in WizCommerce

#### Push Operations (Export from WizCommerce to QuickBooks)
1. **Prepare Data**: Fetches WizCommerce orders/payments
2. **Transform**: Converts to QuickBooks format
3. **Validate**: Ensures all required QuickBooks fields are present
4. **Send**: Posts data to QuickBooks API
5. **Track**: Records QuickBooks reference ID for future updates

## Supported Entities

### 1. Customers (Buyers)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Customer basic information (company name, display name)
- Contact details (email, phone)
- Billing and shipping addresses
- Payment terms and methods
- Tax settings
- Active status

#### What We Export
- New customers created in WizCommerce
- Customer updates when information changes

#### Limitations
- Only syncs "Active" customers from QuickBooks
- Addresses are limited to QuickBooks' address structure
- Some custom fields may not map directly

### 2. Orders (Invoices)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Invoice header (number, date, due date, status)
- Line items (products, quantities, rates)
- Customer reference
- Tax information
- Shipping charges
- Discounts and adjustments
- Payment status

#### What We Export
- WizCommerce orders as QuickBooks invoices
- Invoice line items with products
- Tax calculations
- Shipping and discount details

#### Limitations
- Maps WizCommerce orders to QuickBooks invoices
- Payment terms must match QuickBooks payment term list
- Line item count may be limited by QuickBooks

### 3. Inventory (Items)
**Pull: Yes** | **Push: No**

#### What We Import
- Item details (SKU, name, description)
- Item type (Inventory, Non-Inventory, Service)
- Unit price
- Active status
- Item metadata

#### What We Export
- Currently not supported (read-only from QuickBooks)

#### Limitations
- Only pulls inventory items, not stock quantities
- QuickBooks tracks inventory differently than WizCommerce
- Item types may need manual mapping

### 4. Payments
**Pull: No** | **Push: Yes**

#### What We Import
- Currently not supported

#### What We Export
- Payment records from WizCommerce to QuickBooks
- Links payments to invoices
- Payment method and amount
- Payment date

#### Limitations
- Requires invoice to exist in QuickBooks first
- Payment methods must match QuickBooks payment types
- Cannot update payments once created (creates new records)

## Sync Configuration

### Sync Types
1. **Incremental Sync**: Syncs only records modified since last sync
2. **Full Sync**: Syncs all records (use for initial setup)
3. **By ID Sync**: Syncs specific records by their ID

### Sync Scheduling
- Automated syncs can run on schedule (hourly, daily)
- Manual sync triggered by users
- Real-time push when orders/payments are created

### Batch Processing
- Customers: Processed in batches of 200
- Orders: Processed in batches of 200
- Inventory: Processed in batches of 200
- Prevents API rate limits and timeouts

## Field Mapping

### Customer Mapping
| QuickBooks Field | WizCommerce Field | Notes |
|-----------------|-------------------|-------|
| DisplayName | Company Name | Primary identifier |
| PrimaryEmailAddr | Email | First contact email |
| PrimaryPhone | Phone | First contact phone |
| BillAddr | Billing Address | Full address object |
| ShipAddr | Shipping Address | Full address object |
| Active | Status | Only Active customers synced |
| PaymentTermsRef | Payment Terms | Must match WizCommerce terms |

### Invoice Mapping
| QuickBooks Field | WizCommerce Field | Notes |
|-----------------|-------------------|-------|
| DocNumber | Order Number | Unique identifier |
| CustomerRef | Buyer Reference | Links to customer |
| Line | Order Line Items | Product details |
| TxnDate | Order Date | Transaction date |
| DueDate | Due Date | Payment due date |
| TotalAmt | Total Amount | Calculated total |
| Balance | Balance Due | Outstanding amount |

### Item Mapping
| QuickBooks Field | WizCommerce Field | Notes |
|-----------------|-------------------|-------|
| Name | Product Name | Display name |
| Sku | SKU | Product identifier |
| Type | Product Type | Inventory/Service/Non-Inventory |
| UnitPrice | Unit Price | Base price |
| Active | Status | Only Active items synced |

## Integration Workflows

### Custom Field Mapping
- Configure custom field mappings in workflow settings
- Pre-processing: Modify data before transformation
- Post-processing: Apply business rules after transformation
- Conditional logic: Map fields based on conditions

### Data Validation
- Validates required QuickBooks fields before push
- Checks for duplicate records
- Ensures customer exists before creating invoice
- Validates payment terms and tax codes

## Error Handling

### Common Errors

1. **Token Expired**
   - **Cause**: Refresh token expired (typically after 100 days)
   - **Resolution**: User needs to re-authorize connection
   - **System Behavior**: Sets "is_refresh_token_expired" flag

2. **Invalid Customer Reference**
   - **Cause**: Customer doesn't exist in QuickBooks
   - **Resolution**: Sync customers first, or create customer in QB
   - **System Behavior**: Logs error, skips order

3. **Duplicate Document Number**
   - **Cause**: Invoice number already exists in QuickBooks
   - **Resolution**: Use different order number or update existing
   - **System Behavior**: Returns error from QuickBooks

4. **Rate Limit Exceeded**
   - **Cause**: Too many API calls in short time
   - **Resolution**: System automatically retries with backoff
   - **System Behavior**: Pauses and retries after delay

### Error Logs
- All API errors logged to integration error table
- Includes request parameters, response, and timestamp
- Accessible through sync history interface
- Email notifications for critical failures

## Best Practices

### Initial Setup
1. **Test Connection**: Verify OAuth connection works
2. **Sync Customers First**: Import customers before orders
3. **Small Test**: Run sync with 1-2 records first
4. **Verify Mappings**: Check field mappings in WizCommerce
5. **Full Sync**: Run full sync after verification

### Ongoing Operations
1. **Regular Incremental Syncs**: Schedule hourly or daily
2. **Monitor Sync History**: Check for failures regularly
3. **Token Refresh**: Re-authorize before token expiry
4. **Reconciliation**: Periodically verify data matches
5. **Cleanup**: Archive old sync logs

### Performance Tips
1. Use incremental sync for regular operations
2. Schedule full syncs during off-peak hours
3. Batch size of 200 works well for most scenarios
4. Monitor QuickBooks API usage limits

## Limitations and Constraints

### QuickBooks API Limits
- **Rate Limits**: 500 requests per minute per company
- **Query Limits**: Maximum 1000 records per query
- **Timeout**: Long-running operations may timeout
- **Minor Version**: Uses API minor version 73

### Data Constraints
- **Active Records Only**: Only syncs active customers/items
- **Invoice Creation**: Requires customer to exist first
- **Payment Terms**: Must exist in QuickBooks
- **Tax Codes**: Must be pre-configured in QuickBooks
- **Line Items**: Limited to QuickBooks line item structure

### Synchronization Limitations
- **One-Way Inventory**: Inventory only pulled, not pushed
- **No Credit Memos**: Credit memos not currently supported
- **No Shipments**: Shipment tracking not synced
- **Payment Updates**: Cannot update existing payments
- **Delete Operations**: Deletes not synced (only status updates)

### Business Logic Constraints
- **Currency**: Must match QuickBooks company currency
- **Date Format**: Must follow QuickBooks date format
- **Decimal Places**: Limited by QuickBooks precision
- **String Length**: Field length limits apply

## Troubleshooting Guide

### Connection Issues
**Problem**: "Refresh token expired" error
- **Solution**: Go to integration settings and re-authorize QuickBooks connection

**Problem**: "Realm ID not found"
- **Solution**: Verify QuickBooks company ID in integration settings

### Sync Issues
**Problem**: Customers not syncing
- **Check**: Are customers marked "Active" in QuickBooks?
- **Check**: Is last sync date too far in past?
- **Solution**: Try full sync or sync specific customers by ID

**Problem**: Orders failing to push
- **Check**: Does customer exist in QuickBooks?
- **Check**: Are all required fields populated?
- **Solution**: Sync customer first, verify field mappings

### Data Issues
**Problem**: Incorrect customer mapping
- **Check**: Verify customer email or display name matches
- **Solution**: Update customer mapping configuration

**Problem**: Missing line items
- **Check**: Do products exist in QuickBooks?
- **Solution**: Create items in QuickBooks first

## Technical Details

### API Version
- Base URL: `https://quickbooks.api.intuit.com/`
- API Version: v3
- Minor Version: 73 (configurable)

### Query Language
Uses SQL-like query syntax:
```
SELECT * FROM Customer WHERE Active = True
AND Metadata.LastUpdatedTime > '2024-01-01T00:00:00Z'
ORDER BY Metadata.LastUpdatedTime
STARTPOSITION 1 MAXRESULTS 200
```

### Incremental Sync
- Tracks last sync time per entity
- Uses `Metadata.LastUpdatedTime` field
- Automatically resumes from last position

### Batch Processing
- Processes 200 records at a time
- Uses STARTPOSITION for pagination
- Continues until no more records returned

## Frequently Asked Questions

**Q: How often should I sync?**
A: For active businesses, hourly incremental sync is recommended. Less active businesses can sync daily.

**Q: Can I sync multiple QuickBooks companies?**
A: No, each WizCommerce tenant connects to one QuickBooks company. Use different tenants for multiple companies.

**Q: What happens if sync fails midway?**
A: The system tracks progress. Next sync continues from last successful point. Failed records are logged.

**Q: Can I sync historical data?**
A: Yes, use full sync without date filter to import all historical active records.

**Q: How do I handle duplicate customers?**
A: System matches by QuickBooks ID. If creating new customer, ensure no duplicate in QuickBooks first.

**Q: What if my QuickBooks subscription expires?**
A: Sync will fail with authentication error. Renew QuickBooks subscription to restore sync.

**Q: Can I customize which fields sync?**
A: Yes, use workflow configuration to customize field mappings and add custom transformations.

**Q: Are attachments synced?**
A: No, document attachments are not currently synchronized.
