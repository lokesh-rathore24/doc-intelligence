# Fishbowl Integration

## Overview

The Fishbowl integration connects WizCommerce with Fishbowl Inventory management system. This integration provides comprehensive synchronization of customers, products, inventory, orders, and categories between both platforms.

## How It Works

### Authentication
- **Bearer Token Authentication**: Uses username/password to obtain API token
- **Session-Based**: Token obtained at start of each sync session
- **Automatic Logout**: Properly logs out after each operation
- **Retry Logic**: Automatically refreshes token on authentication failures

### Connection Setup
1. Admin provides Fishbowl base URL
2. Configure app credentials (appName, appId)
3. Set Fishbowl username and password
4. Test connection with sample data fetch
5. Configure entity-specific settings

### Data Sync Flow

#### Pull Operations (Import from Fishbowl to WizCommerce)
1. **Authenticate**: Get bearer token from Fishbowl API
2. **Query Data**: Execute SQL queries against Fishbowl database
3. **Fetch Records**: Retrieve records modified since last sync
4. **Store Raw Data**: Save Fishbowl data in integration tables
5. **Transform**: Convert Fishbowl format to WizCommerce format
6. **Import**: Create or updates WizCommerce records
7. **Logout**: Properly close Fishbowl session

#### Push Operations (Export from WizCommerce to Fishbowl)
1. **Prepare CSV**: Convert WizCommerce data to Fishbowl CSV format
2. **Validate**: Ensure all required Fishbowl fields present
3. **Authenticate**: Get API token
4. **Import**: Use Fishbowl's import API endpoint
5. **Verify**: Check import results
6. **Logout**: Close session

## Supported Entities

### 1. Customers (Buyers)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Customer basic information (company name, account number)
- Active status
- Date last modified
- Multiple contacts per customer
- Multiple addresses per customer (billing, shipping, home, work)
- Customer type and status
- Default payment terms
- Custom fields

#### Customer Related Data
- **Addresses**: All address types with separate records
- **Contacts**: Multiple contacts with roles and contact information
- **Address Types**: Main, Bill To, Ship To, Home, Work, Other

#### What We Export
- New customers from WizCommerce
- Customer updates via CSV import
- Address and contact information

#### Limitations
- Active customers only (inactive filtered out)
- Address and contact count depends on Fishbowl license
- Custom fields need specific mapping
- CSV import has field length limits

### 2. Products
**Pull: Yes** | **Push: Yes**

#### What We Import
- Product information (SKU, description, UPC)
- Product types (different product classifications)
- Part numbers and descriptions
- Pricing information
- Product details and specifications
- Active/inactive status
- Date last modified
- Custom product fields

#### What We Export
- Product master data via CSV import
- Product updates and changes
- SKU and description updates

#### Supported via Batch Processing
- Processes 200 products at a time for performance
- Pagination support for large product catalogs

#### Limitations
- Some product types may need specific handling
- Custom fields require mapping configuration
- Large product sets processed in batches

### 3. Inventory
**Pull: Yes** | **Push: No**

#### What We Import
- On-hand quantities
- Available quantities
- Quantity on order
- Location-specific inventory
- Part ID references
- Inventory status
- Real-time stock levels

#### What We Export
- Not directly supported
- Use Fishbowl's own inventory adjustment tools

#### Limitations
- Read-only from Fishbowl
- Location-specific inventory requires configuration
- Batch processing for large inventory sets
- Some inventory types may be filtered

### 4. Orders (Sales Orders)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Sales order header (SO number, date, status)
- Customer reference
- Order line items
- Product details per line
- Quantities and pricing
- Order status (open, fulfilled, closed)
- Date created and modified
- Custom order fields

#### Order Line Items
- Fetched separately and joined with orders
- Product SKU and description
- Quantities ordered
- Unit prices
- Line totals
- Tax information

#### What We Export
- WizCommerce orders to Fishbowl Sales Orders
- Order line items with products
- Customer purchase order numbers
- Shipping information
- Order notes

#### Push Methods
1. **CSV Import**: Bulk order import
2. **API Create**: Individual order creation

#### Limitations
- Orders processed in batches (1000 per batch)
- Line items fetched separately (performance optimization)
- Some order statuses may not map directly
- Cannot modify closed orders in Fishbowl

### 5. Categories
**Pull: Yes** | **Push: Yes**

#### What We Import
- Category ID and name
- Category descriptions
- Category hierarchy
- Active status

#### What We Export
- WizCommerce categories to Fishbowl
- Category hierarchies
- Category names and descriptions

#### Limitations
- Flat category structure preferred
- Deep hierarchies may need special handling

### 6. Product-Category Mapping
**Pull: Yes** | **Push: Yes**

#### What We Import
- Product to category relationships
- Multiple categories per product
- Category assignments

#### What We Export
- Product categorization from WizCommerce
- Category assignment updates

#### Limitations
- Many-to-many relationships supported
- Batch processing for large mapping sets

## Sync Configuration

### Sync Types
1. **Incremental Sync**: Records modified since last sync
2. **Full Sync**: All active records (for initial setup)
3. **By ID Sync**: Specific records by ID
4. **Real-time Pull**: On-demand data fetch

### SQL Query-Based Sync
Fishbowl integration uses direct SQL queries against Fishbowl database:
- Custom query optimization
- Efficient data filtering
- Date-based incremental queries
- Active record filtering built-in

### Batch Processing
- **Customers**: Processed in batches of 500
- **Products**: Processed in batches of 200
- **Orders**: Processed in batches of 1000
- **Line Items**: Fetched per batch to avoid memory issues

### Session Management
- Token obtained at start of each operation
- Automatic token refresh on expiration
- Proper logout after operations
- Retry logic with exponential backoff

## Field Mapping

### Customer Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| name | Company Name | Customer name |
| accountNum | Account Number | Unique identifier |
| activeFlag | Active Status | Only active synced |
| dateLastModified | Last Modified | For incremental sync |
| defaultPaymentTerms | Payment Terms | Payment terms |

### Customer Address Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| address | Street Address | Full address |
| city | City | City name |
| state | State | State/province |
| zip | Postal Code | ZIP/postal code |
| country | Country | Country code |
| type | Address Type | Main/Bill To/Ship To |

### Customer Contact Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| name | Contact Name | Full name |
| data | Contact Data | Email/phone |
| type | Contact Type | Email/Phone/etc. |
| defaultFlag | Is Primary | Default contact |

### Product Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| num | SKU | Product identifier |
| description | Product Name | Display name |
| upc | UPC | Barcode |
| details | Description | Full description |
| activeFlag | Active Status | Only active synced |

### Order Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| num | Order Number | SO number |
| customerName | Customer | Buyer reference |
| dateIssued | Order Date | Creation date |
| statusName | Order Status | Current status |
| totalPrice | Total Amount | Order total |

### Order Line Item Mapping
| Fishbowl Field | WizCommerce Field | Notes |
|----------------|-------------------|-------|
| productNum | Product SKU | Product reference |
| qtyOrdered | Quantity | Quantity ordered |
| unitPrice | Unit Price | Price per unit |
| totalPrice | Line Total | Line item total |
| description | Description | Product description |

## Integration Workflows

### Multi-Step Data Fetch
1. **Customers**:
   - Fetch customer base info
   - Fetch addresses for batch
   - Fetch contacts for batch
   - Combine into complete customer records

2. **Orders**:
   - Fetch order headers
   - Extract order numbers
   - Fetch line items for order batch
   - Join items with orders

### CSV Import Format
For push operations, data formatted as CSV:
- Proper escaping of special characters
- Correct date formats
- Required fields validation
- Field order matching Fishbowl expectations

### Token Management
- **Auto-Refresh**: Token refreshed if API call fails
- **Retry Logic**: Up to 2 retries with token refresh
- **Sleep Between Retries**: 2-second delay
- **Session Cleanup**: Always logs out after operations

## Error Handling

### Common Errors

1. **Authentication Failed**
   - **Cause**: Invalid credentials or expired token
   - **Resolution**: Verify username/password in settings
   - **System Behavior**: Retries with fresh token up to 2 times

2. **Query Timeout**
   - **Cause**: Large dataset or slow Fishbowl server
   - **Resolution**: Reduce batch size or add filters
   - **System Behavior**: Logs error, may retry

3. **CSV Import Failed**
   - **Cause**: Invalid data format or required fields missing
   - **Resolution**: Check Fishbowl import logs for details
   - **System Behavior**: Returns error message (last 250 chars)

4. **Invalid Customer Reference**
   - **Cause**: Customer doesn't exist in Fishbowl
   - **Resolution**: Sync customers before orders
   - **System Behavior**: Skips order, logs error

5. **Product Not Found**
   - **Cause**: Referenced product doesn't exist
   - **Resolution**: Sync products first
   - **System Behavior**: Order import fails with error

### Error Logs
- All API errors logged with details
- Request and response captured
- Error messages truncated to 250 characters
- Sync history tracks failed records

## Best Practices

### Initial Setup
1. **Test Connection**: Verify Fishbowl credentials work
2. **Sync Order**: Categories → Products → Customers → Orders
3. **Small Test**: Start with 10-20 records
4. **Verify Data**: Check mappings in WizCommerce
5. **Full Sync**: Run complete sync after validation

### Ongoing Operations
1. **Incremental Sync**: Use for regular operations
2. **Schedule During Off-Peak**: Avoid Fishbowl peak usage times
3. **Monitor Batch Sizes**: Adjust based on performance
4. **Check Error Logs**: Review failed records regularly
5. **Clean Up Sessions**: Ensure proper logout

### Performance Tips
1. **Optimal Batch Sizes**:
   - Customers: 500
   - Products: 200
   - Orders: 1000
2. **Use Date Filters**: Always use incremental sync when possible
3. **Process Line Items Separately**: Prevents memory issues
4. **Schedule Wisely**: Run during Fishbowl off-hours

### Data Quality
1. **Required Fields**: Ensure all required Fishbowl fields populated
2. **Data Validation**: Validate before CSV import
3. **Active Records**: Only sync active records
4. **Date Formats**: Use Fishbowl-compatible date formats

## Limitations and Constraints

### Fishbowl API Limits
- **Session Timeout**: Token expires after period of inactivity
- **Query Performance**: Large queries may be slow
- **Concurrent Sessions**: Limited by Fishbowl license
- **CSV Import Limits**: Row and field size limits apply

### Data Constraints
- **Active Records Only**: Only syncs active customers/products
- **Field Lengths**: Fishbowl field length limits apply
- **Custom Fields**: Limited to Fishbowl custom field types
- **Address Count**: Multiple addresses supported but may have limits
- **Contact Count**: Multiple contacts supported per customer

### Synchronization Limitations
- **One-Way Inventory**: Inventory read-only from Fishbowl
- **No Deletes**: Deletes not synced (status changes only)
- **Order Status**: Some statuses may not have direct mapping
- **Closed Orders**: Cannot modify closed/fulfilled orders
- **Batch Dependencies**: Must fetch related data separately (addresses, contacts, line items)

### Query Limitations
- **SQL Access**: Requires direct database query access
- **Active Flag**: Filters applied to most queries
- **Date Modified**: Relies on Fishbowl's date tracking
- **Join Complexity**: Complex joins may impact performance

## Troubleshooting Guide

### Connection Issues
**Problem**: "Authentication failed" error
- **Solution**: Verify appName, appId, username, password
- **Check**: Ensure user has API access permissions
- **Check**: Verify base URL is correct (including http/https)

**Problem**: "Token expired" during sync
- **Solution**: System auto-refreshes, but check Fishbowl user session limits
- **Check**: Verify no other sessions are blocking

### Sync Issues
**Problem**: Customers not syncing
- **Check**: Are customers marked active in Fishbowl?
- **Check**: Date filter may be excluding them
- **Solution**: Try full sync without date filter

**Problem**: Orders failing to import
- **Check**: Do customers exist in Fishbowl?
- **Check**: Do all products in order exist?
- **Solution**: Sync customers and products first

**Problem**: Missing addresses/contacts
- **Check**: Batch processing may have split data
- **Check**: Customer IDs match between tables
- **Solution**: Re-run customer sync

### Data Issues
**Problem**: Inventory quantities wrong
- **Check**: Location filters if using multiple warehouses
- **Check**: Part ID matching correctly
- **Solution**: Verify part ID mapping

**Problem**: Order line items missing
- **Check**: Line items fetched separately - may be sync timing
- **Check**: Order IDs match between order and line item queries
- **Solution**: Re-sync specific orders by ID

### Performance Issues
**Problem**: Sync taking very long
- **Solution**: Reduce batch sizes
- **Solution**: Use more specific date filters
- **Solution**: Schedule during Fishbowl off-peak hours

**Problem**: Query timeout
- **Solution**: Add more specific filters to SQL query
- **Solution**: Reduce batch size
- **Check**: Fishbowl server performance

## Technical Details

### API Endpoints
- **Login**: `/api/login` - Get bearer token
- **Logout**: `/api/logout` - End session
- **Import**: `/api/import/{entity}` - CSV import
- **Query**: Custom SQL queries via API

### Authentication Flow
```
1. POST to /api/login with credentials
2. Receive bearer token
3. Include token in Authorization header
4. Make API calls
5. POST to /api/logout when done
```

### Query Examples

**Customer Query**:
```sql
SELECT * FROM customer
WHERE dateLastModified >= '2024-01-01'
AND activeFlag = 1
```

**Order Query with Line Items**:
```sql
SELECT so.num, so.customerName, soi.productNum, soi.qtyOrdered
FROM salesorder so
JOIN salesorderitem soi ON so.id = soi.soId
WHERE so.dateIssued >= '2024-01-01'
```

### Retry Mechanism
```
Attempt 1: Make request
If fails:
  Sleep 2 seconds
  Refresh token
  Attempt 2: Retry request
  If fails:
    Sleep 2 seconds
    Refresh token
    Final attempt: Retry request
    Return final result (success or failure)
```

### Batch Processing Flow
```
1. Fetch main entity (e.g., customers) in batch
2. Extract IDs from batch
3. Fetch related data (addresses, contacts) for ID batch
4. Group related data by main entity ID
5. Combine into complete records
6. Process next batch
```

## Frequently Asked Questions

**Q: How often should I sync with Fishbowl?**
A: For active inventory businesses, sync every 15-30 minutes for inventory, hourly for orders and customers.

**Q: Can I sync multiple Fishbowl databases?**
A: No, each WizCommerce tenant connects to one Fishbowl database.

**Q: What happens if sync fails midway?**
A: Next sync will continue from last successful timestamp. Failed records logged for review.

**Q: Why are line items missing from some orders?**
A: Line items are fetched separately. If they failed, re-sync those specific orders by ID.

**Q: Can I customize the SQL queries?**
A: Queries are pre-defined but filters can be configured. Contact support for custom queries.

**Q: How do I handle custom fields?**
A: Configure custom field mapping in workflow settings. Field names must match Fishbowl exactly.

**Q: Can I sync historical data?**
A: Yes, use full sync without date filter. This may take time for large datasets.

**Q: What if Fishbowl server is down during sync?**
A: Sync will fail and be retried automatically on next scheduled run.

**Q: How are addresses handled when customer has multiple?**
A: All addresses synced with type indicators (Main, Bill To, Ship To, etc.).

**Q: Can I push inventory adjustments?**
A: No, inventory is read-only. Use Fishbowl's own tools for adjustments.
