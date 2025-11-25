# NetSuite Integration

## Overview

The NetSuite integration connects WizCommerce with Oracle NetSuite ERP system. This comprehensive integration supports synchronization of customers, products, inventory, orders, invoices, shipments, and credit memos between both platforms.

## How It Works

### Authentication
- **Token-Based Auth (TBA)**: Uses NetSuite's Token-Based Authentication
- **OAuth 1.0**: Requires Consumer Key, Consumer Secret, Token ID, and Token Secret
- **Account ID**: NetSuite account ID required for API access
- **RESTlet Support**: Can use custom RESTlets for specific data needs
- **SuiteScript Integration**: Supports both standard REST API and SuiteScript endpoints

### Connection Setup
1. Admin creates integration record in NetSuite
2. Generate Token ID and Token Secret in NetSuite
3. Configure WizCommerce with account credentials
4. Test connection with sample data fetch
5. Configure entity-specific settings

### Data Sync Flow

#### Pull Operations (Import from NetSuite to WizCommerce)
1. **Query NetSuite**: Sends query to REST API or SuiteScript endpoint
2. **Fetch Records**: Retrieves records modified since last sync
3. **Store Raw Data**: Saves NetSuite data in integration tables
4. **Transform**: Converts NetSuite format to WizCommerce format
5. **Import**: Creates or updates WizCommerce records

#### Push Operations (Export from WizCommerce to NetSuite)
1. **Prepare Data**: Fetches WizCommerce orders/invoices
2. **Transform**: Converts to NetSuite format
3. **Validate**: Ensures all required NetSuite fields present
4. **Send**: Posts to NetSuite REST API
5. **Track**: Stores NetSuite internal ID for updates

## Supported Entities

### 1. Customers (Buyers)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Customer basic information (company name, entity ID)
- Contact details (email, phone)
- Multiple addresses (billing, shipping, other)
- Payment terms and credit limit
- Tax registration numbers
- Customer type and category
- Sales representative assignment
- Parent/subsidiary relationships
- Custom fields

#### What We Export
- New customers from WizCommerce
- Customer updates and address changes
- Contact information updates

#### Supported via SuiteScript (SS)
- Advanced customer queries
- Custom field mapping
- Complex hierarchies

#### Limitations
- Address count may be limited by NetSuite license
- Subsidiary access depends on OneWorld configuration
- Custom segments require specific mapping

### 2. Products/Items
**Pull: Yes** | **Push: Limited**

#### What We Import
- **Inventory Items**: Stock products
- **Assembly Items**: Built/manufactured items
- **Kit Items**: Product bundles
- Item names, descriptions, SKUs
- Pricing information
- Item types and classifications
- Matrix items (variants)
- Custom item fields
- Item availability by location

#### Product Types Supported
1. Inventory Items (regular products)
2. Assembly Items (manufactured goods)
3. Kit Items (bundled products)
4. Multi-variant items (matrix items)

#### What We Export
- Limited push capabilities
- Status updates only
- Inventory adjustments through separate process

#### Limitations
- Matrix items require special handling
- Some custom item types not supported
- Price levels may need manual mapping
- Location-specific data needs configuration

### 3. Orders (Sales Orders)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Order header (order number, date, status)
- Customer reference
- Line items with products and quantities
- Pricing and discounts
- Tax details
- Shipping information
- Custom order fields
- Multi-location orders

#### What We Export
- WizCommerce orders to NetSuite Sales Orders
- Order line items
- Customer PO numbers
- Shipping addresses
- Tax calculations
- Special instructions

#### Limitations
- Cannot modify locked orders in NetSuite
- Some order types require additional setup
- Drop ship orders need special configuration
- Intercompany orders have specific requirements

### 4. Invoices
**Pull: Yes** | **Push: Yes**

#### What We Import
- Invoice header information
- Line item details
- Payment status
- Due dates
- Tax calculations
- Applied payments

#### What We Export
- WizCommerce invoices to NetSuite
- Invoice line items
- Payment terms
- Tax details

#### Limitations
- Must link to existing sales order or customer
- Cannot modify posted invoices
- Tax codes must exist in NetSuite

### 5. Inventory
**Pull: Yes** | **Push: No**

#### What We Import
- On-hand quantities
- Available quantities
- Location-specific inventory
- Bin/lot information (if enabled)
- Inventory status
- Reorder points

#### What We Export
- Not directly supported
- Use inventory adjustments through separate process

#### Limitations
- Real-time inventory sync depends on NetSuite load
- Multi-location inventory requires proper setup
- Bin/lot tracking needs specific configuration
- Some inventory types read-only

### 6. Shipments (Item Fulfillments)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Fulfillment number and date
- Shipped items and quantities
- Tracking numbers
- Carrier information
- Shipment status

#### What We Export
- WizCommerce shipments to NetSuite
- Tracking information
- Ship dates
- Carrier details

#### Limitations
- Must link to existing sales order
- Cannot fulfill more than ordered quantity
- Partially shipped orders need careful handling

### 7. Credit Memos
**Pull: Yes** | **Push: Limited**

#### What We Import
- Credit memo header
- Line items being credited
- Refund amounts
- Application to invoices
- Reason codes

#### What We Export
- Limited support
- Simple credit memos only

#### Limitations
- Complex refund scenarios may need manual handling
- Multi-currency requires specific setup
- Applied credits have dependencies

## Sync Configuration

### Sync Types
1. **Standard REST API**: Direct NetSuite REST API calls
2. **SuiteScript (SS)**: Custom SuiteScript endpoints for complex queries
3. **Incremental Sync**: Only modified records
4. **Full Sync**: All records (use carefully)

### SuiteScript vs REST API

#### When to Use REST API
- Simple data retrieval
- Standard NetSuite records
- Better performance for large datasets

#### When to Use SuiteScript
- Complex custom fields
- Advanced filtering logic
- Custom calculations
- Multi-record operations

### Batch Processing
- Large datasets processed in batches of 1000
- Pagination support for REST API
- Page-based fetching for SuiteScript
- Automatic retry on timeout

### Timezone Handling
- Converts NetSuite dates to tenant timezone
- Handles daylight saving transitions
- Configurable timezone per tenant

## Field Mapping

### Customer Mapping
| NetSuite Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| companyName | Company Name | Primary identifier |
| entityId | Display Name | Unique customer ID |
| email | Email | Primary email |
| phone | Phone | Primary phone |
| defaultAddress | Default Address | Main address |
| subsidiary | Subsidiary | For OneWorld accounts |
| salesRep | Sales Representative | Internal ID reference |
| terms | Payment Terms | Payment terms reference |

### Product Mapping
| NetSuite Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| itemId | SKU | Unique identifier |
| displayName | Product Name | Display name |
| description | Description | Product description |
| itemType | Product Type | Inventory/Assembly/Kit |
| basePrice | Base Price | Default selling price |
| quantityAvailable | Available Quantity | Stock level |
| location | Location | Warehouse/location |

### Order Mapping
| NetSuite Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| tranId | Order Number | Transaction ID |
| entity | Customer | Customer reference |
| tranDate | Order Date | Transaction date |
| status | Order Status | Pending/Fulfilled/etc. |
| total | Total Amount | Order total |
| item | Line Items | Order products |

## Integration Workflows

### Multi-Variant Products
- Supports NetSuite matrix items
- Maps parent-child relationships
- Syncs variant attributes
- Handles variant pricing

### Multi-Location Inventory
- Syncs inventory by location
- Maps NetSuite locations to WizCommerce warehouses
- Supports location-specific availability

### Custom Fields
- Configurable custom field mapping
- Supports all NetSuite custom field types
- Pre and post-processing available

### Data Transformation
- Pre-processing: Clean data before import
- Transformation: Apply business rules
- Post-processing: Final adjustments
- Validation: Ensure data integrity

## Error Handling

### Common Errors

1. **Authentication Failed**
   - **Cause**: Invalid tokens or account ID
   - **Resolution**: Regenerate tokens in NetSuite
   - **System Behavior**: Logs error, stops sync

2. **Record Locked**
   - **Cause**: Record being edited in NetSuite
   - **Resolution**: Retry after some time
   - **System Behavior**: Skips record, retries next sync

3. **Invalid Reference**
   - **Cause**: Referenced record doesn't exist
   - **Resolution**: Ensure dependencies synced first
   - **System Behavior**: Logs error, continues with other records

4. **Insufficient Permissions**
   - **Cause**: Token role lacks required permissions
   - **Resolution**: Update role in NetSuite
   - **System Behavior**: Logs error, notifies admin

5. **Concurrency Limit Exceeded**
   - **Cause**: Too many concurrent API calls
   - **Resolution**: System automatically throttles requests
   - **System Behavior**: Waits and retries

6. **Timeout**
   - **Cause**: Large dataset or slow NetSuite response
   - **Resolution**: Use smaller batch sizes
   - **System Behavior**: Retries with smaller batch

### Error Logs
- Comprehensive logging of all API calls
- Request and response details captured
- Error notifications for critical failures
- Sync history with error counts

## Best Practices

### Initial Setup
1. **Test Credentials**: Verify token authentication works
2. **Sync Customers First**: Import customers before orders
3. **Start Small**: Test with 10-20 records first
4. **Verify Mappings**: Check all field mappings
5. **Configure Locations**: Set up location mappings if multi-location
6. **Full Sync**: Run complete sync after verification

### Ongoing Operations
1. **Incremental Sync**: Use for regular operations
2. **Schedule Wisely**: Avoid NetSuite peak hours
3. **Monitor Performance**: Track sync duration
4. **Check Errors**: Review failed records daily
5. **Token Renewal**: Monitor token expiration

### Performance Optimization
1. **Batch Size**: Use 1000 for best performance
2. **SuiteScript for Complex Data**: Use SS for heavy queries
3. **Off-Peak Syncing**: Schedule during low usage
4. **Selective Sync**: Only sync needed entities
5. **Field Reduction**: Fetch only required fields

## Limitations and Constraints

### NetSuite API Limits
- **Concurrent Requests**: Limited by NetSuite account tier
- **API Governance**: Usage points tracked and limited
- **Request Size**: Large payloads may be rejected
- **Timeout**: 60-second timeout for API calls
- **Rate Limiting**: Varies by NetSuite license

### Data Constraints
- **Record Count**: Large record sets need pagination
- **Custom Fields**: Limited to NetSuite custom field types
- **Subsidiaries**: OneWorld configuration affects access
- **Permissions**: Role-based access controls apply
- **Record Types**: Some record types not accessible via API

### Synchronization Limitations
- **Real-Time**: Not truly real-time, near real-time at best
- **Locked Records**: Cannot update locked NetSuite records
- **Posted Transactions**: Cannot modify posted transactions
- **Deleted Records**: Soft deletes only, not actual deletions
- **Complex Workflows**: Some NetSuite workflows not triggered

### NetSuite-Specific Constraints
- **OneWorld**: Additional complexity with subsidiaries
- **Advanced Pricing**: Price levels need careful mapping
- **Multi-Currency**: Currency handling needs configuration
- **Localization**: Tax calculations vary by country
- **Custom Records**: Custom record types need special handling

## Troubleshooting Guide

### Connection Issues
**Problem**: "Invalid Login" error
- **Solution**: Regenerate token ID and secret in NetSuite
- **Check**: Verify account ID is correct
- **Check**: Ensure token role has API access

**Problem**: "Insufficient Permission"
- **Solution**: Update token role permissions in NetSuite
- **Required**: API access, record access, custom record access

### Sync Issues
**Problem**: Products not syncing
- **Check**: Product type configuration (which types to sync)
- **Check**: Matrix item settings if using variants
- **Solution**: Verify product type filters in settings

**Problem**: Orders failing to push
- **Check**: Customer exists in NetSuite
- **Check**: Products exist in NetSuite
- **Check**: Required custom fields populated
- **Solution**: Sync dependencies first

### Data Issues
**Problem**: Wrong inventory quantities
- **Check**: Location mapping configuration
- **Check**: Multiple locations affecting total
- **Solution**: Verify location-specific settings

**Problem**: Missing custom fields
- **Check**: Custom field internal IDs match
- **Check**: Custom field permissions
- **Solution**: Update field mapping configuration

### Performance Issues
**Problem**: Sync taking too long
- **Solution**: Reduce batch size
- **Solution**: Use SuiteScript for complex queries
- **Solution**: Schedule during off-peak hours

## Technical Details

### API Endpoints
- **REST API Base**: `https://{accountID}.restlets.api.netsuite.com`
- **SuiteScript Endpoint**: Configured per tenant
- **API Version**: NetSuite 2023.1+ recommended

### Authentication Flow
1. Generate OAuth 1.0 signature
2. Include signature in Authorization header
3. Send request to NetSuite
4. Handle response and errors

### Query Language
Uses NetSuite Search API or SuiteScript queries:
- Saved searches for complex filtering
- Join queries for related records
- Custom search criteria support

### Timezone Handling
```
NetSuite Time -> Parse with configured timezone ->
Convert to tenant timezone -> Store in WizCommerce
```

## Frequently Asked Questions

**Q: How often should I sync?**
A: For active businesses, sync every 1-2 hours. Less active can sync daily.

**Q: Can I sync multiple NetSuite subsidiaries?**
A: Yes, but requires NetSuite OneWorld and proper configuration.

**Q: What if my NetSuite account is being upgraded?**
A: Sync will fail during maintenance. It will resume automatically after.

**Q: Can I sync only specific locations?**
A: Yes, configure location filters in integration settings.

**Q: How are matrix items handled?**
A: Parent item and all variants synced as separate products with relationships.

**Q: What about custom record types?**
A: Supported with custom configuration and field mapping.

**Q: Can I sync deleted records?**
A: NetSuite doesn't fully delete records. Status changes are synced instead.

**Q: How do I handle large product catalogs?**
A: Use incremental sync and consider SuiteScript for initial load.

**Q: What about inter-company transactions?**
A: Requires special setup and subsidiary mapping configuration.

**Q: Can I customize the transformation logic?**
A: Yes, use workflow configuration for custom transformations.
