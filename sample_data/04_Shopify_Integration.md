# Shopify Integration

## Overview

The Shopify integration connects WizCommerce with Shopify e-commerce platform. This integration enables synchronization of customers, inventory, orders, and products between WizCommerce and Shopify stores.

## How It Works

### Authentication
- **API Access Token**: Uses Shopify private app access tokens or OAuth
- **Store Name**: Requires Shopify store URL (mystore.myshopify.com)
- **API Version**: Uses Shopify Admin API
- **GraphQL Support**: Utilizes Shopify's GraphQL API for complex queries

### Connection Setup
1. Create private app in Shopify or use OAuth
2. Generate Admin API access token with required scopes
3. Configure store name in WizCommerce settings
4. Set access token and permissions
5. Test connection with sample data fetch

### Data Sync Flow

#### Pull Operations (Import from Shopify to WizCommerce)
1. **Query Shopify**: Uses GraphQL or REST API queries
2. **Filter Data**: Apply customer/product filters
3. **Fetch Records**: Retrieve records with pagination
4. **Store Raw Data**: Save Shopify data in integration tables
5. **Transform**: Convert Shopify format to WizCommerce format
6. **Import**: Create or update WizCommerce records

#### Push Operations (Export from WizCommerce to Shopify)
1. **Prepare Data**: Format WizCommerce data for Shopify
2. **Validate**: Ensure Shopify requirements met
3. **Send**: POST/PUT to Shopify Admin API
4. **Track**: Store Shopify IDs for future updates
5. **Handle Webhooks**: Process Shopify webhook events (optional)

## Supported Entities

### 1. Customers (Buyers)
**Pull: Yes** | **Push: Yes**

#### What We Import
- Customer basic information (name, email)
- Phone numbers
- Addresses (default address and address book)
- Order history reference
- Customer tags
- Customer notes
- Account status (enabled/disabled)
- Marketing preferences
- Date created and updated

#### Customer Query Filters
- Custom query parameters supported
- Filter by updated date
- Filter by tags
- Filter by order count
- Custom GraphQL filters

#### What We Export
- New customers from WizCommerce to Shopify
- Customer information updates
- Address changes

#### Limitations
- Shopify has customer data limits per plan
- Email is required and must be unique
- Some fields are read-only in Shopify
- Customer groups handled via tags

### 2. Orders
**Pull: Yes** | **Push: Yes**

#### What We Import
- Order header (order number, name, date)
- Customer information
- Line items with products
- Fulfillment status
- Financial status
- Order tags
- Shipping address
- Billing address
- Discounts and promotions
- Tax information
- Shipping charges
- Order notes

#### What We Export
- Draft orders from WizCommerce
- Order updates
- Fulfillment information
- Tracking numbers

#### Limitations
- Cannot modify orders after certain stages
- Financial status controlled by Shopify payments
- Some order types (subscriptions) need special handling

### 3. Products/Inventory
**Pull: Yes** | **Push: Yes**

#### What We Import
- Product title and description
- Product handle (URL slug)
- Product variants
- SKUs
- Barcodes (UPC/ISBN)
- Inventory quantities
- Inventory policy (continue/deny when out of stock)
- Product images
- Product tags
- Product type
- Vendor
- Collections membership
- Product status (active/draft/archived)

#### What We Export
- Products from WizCommerce to Shopify
- Inventory updates
- Product status changes
- Product information updates

#### Inventory Management
- Location-specific inventory
- Inventory tracking per variant
- Available, committed, incoming quantities
- Inventory adjustment reasons

#### Limitations
- Variant limits (100 per product in Shopify)
- Image count limits per plan
- Inventory tracked at variant level
- Cannot change variant SKU if orders exist

### 4. Invoices
**Pull: Yes** | **Push: No**

#### What We Import
- Shopify order as invoice basis
- Financial status
- Payment details
- Invoice line items from order

#### What We Export
- Not directly supported (Shopify generates invoices from orders)

#### Limitations
- Shopify doesn't have separate invoice entity
- Invoices generated from orders automatically

### 5. Shipments
**Pull: Yes** | **Push: Yes**

#### What We Import
- Fulfillment records
- Tracking company
- Tracking numbers
- Tracking URLs
- Fulfillment line items
- Fulfillment status
- Shipment date

#### What We Export
- Fulfillment creation from WizCommerce shipments
- Tracking information updates
- Shipment notifications trigger

#### Limitations
- Must link to existing Shopify order
- Cannot fulfill more than ordered
- Fulfillment service must be supported

### 6. Payments
**Pull: Yes** | **Push: Limited**

#### What We Import
- Payment status from orders
- Payment gateway used
- Transaction details
- Payment amount
- Currency

#### What We Export
- Limited (Shopify controls payment processing)

#### Limitations
- Payments handled by Shopify Payments or third-party gateways
- Cannot modify payment status directly

## Sync Configuration

### Sync Types
1. **Incremental Sync**: Updated since last sync date
2. **Full Sync**: All records (use carefully)
3. **Filtered Sync**: Custom query filters
4. **Webhook-Triggered**: Real-time updates via webhooks

### Custom Query Parameters
Shopify integration supports custom query filters:

**Customer Filters**:
```json
{
  "customer_query_data": [
    {"key": "updated_at", "operator": ":>", "value": "2024-01-01T00:00:00Z"},
    {"key": "orders_count", "operator": ":>", "value": "0"}
  ]
}
```

**Product Filters**:
- By collection
- By product type
- By vendor
- By tags
- By status

### GraphQL Queries
Uses Shopify's GraphQL API for complex queries:
- Bulk operations
- Nested data fetching
- Custom field selection
- Advanced filtering

### Pagination
- Cursor-based pagination
- Page size configurable
- Automatic page traversal
- Rate limit awareness

## Field Mapping

### Customer Mapping
| Shopify Field | WizCommerce Field | Notes |
|---------------|-------------------|-------|
| email | Email | Required, unique |
| firstName | First Name | Customer first name |
| lastName | Last Name | Customer last name |
| phone | Phone | Primary phone |
| defaultAddress | Default Address | Primary address |
| tags | Customer Tags | Comma-separated |
| note | Customer Notes | Internal notes |
| acceptsMarketing | Marketing Opt-in | Email marketing |

### Order Mapping
| Shopify Field | WizCommerce Field | Notes |
|---------------|-------------------|-------|
| name | Order Number | Shopify order name (#1001) |
| email | Customer Email | Customer email |
| lineItems | Order Items | Product line items |
| financialStatus | Payment Status | Paid/pending/refunded |
| fulfillmentStatus | Fulfillment Status | Fulfilled/unfulfilled |
| totalPrice | Total Amount | Order total |
| shippingAddress | Shipping Address | Delivery address |
| billingAddress | Billing Address | Billing address |

### Product Mapping
| Shopify Field | WizCommerce Field | Notes |
|---------------|-------------------|-------|
| title | Product Name | Product title |
| handle | URL Slug | SEO-friendly URL |
| variants | Product Variants | SKU variants |
| sku | SKU | Stock keeping unit |
| barcode | Barcode | UPC/ISBN |
| inventoryQuantity | Stock Quantity | Available stock |
| images | Product Images | Image URLs |
| tags | Product Tags | Comma-separated |
| productType | Product Type | Category/type |
| vendor | Brand/Vendor | Manufacturer |

## Integration Workflows

### Multi-Variant Products
- Shopify variants map to WizCommerce product variants
- Each variant has unique SKU
- Shared product information (title, description)
- Variant-specific information (price, inventory, image)

### Inventory Synchronization
- Real-time inventory updates (with webhook)
- Scheduled inventory sync
- Location-aware inventory
- Out-of-stock policies

### Order Fulfillment Flow
```
1. Order created in Shopify → Synced to WizCommerce
2. Order processed in WizCommerce
3. Shipment created in WizCommerce
4. Fulfillment pushed to Shopify
5. Customer notified by Shopify
```

### Customer Data Flow
```
1. Customer shops on Shopify → Creates account
2. Customer data synced to WizCommerce
3. Sales rep manages customer in WizCommerce
4. Updates synced back to Shopify
```

## Error Handling

### Common Errors

1. **Invalid API Credentials**
   - **Cause**: Wrong access token or store name
   - **Resolution**: Verify credentials in Shopify admin
   - **System Behavior**: Fails authentication, logs error

2. **Rate Limit Exceeded**
   - **Cause**: Too many API calls in short time
   - **Resolution**: System automatically throttles
   - **System Behavior**: Waits for rate limit reset, retries

3. **Product Not Found**
   - **Cause**: Product deleted in Shopify
   - **Resolution**: Re-sync products or handle deleted status
   - **System Behavior**: Skips record, logs error

4. **Invalid Email Address**
   - **Cause**: Email format invalid or duplicate
   - **Resolution**: Fix email in source system
   - **System Behavior**: Customer creation fails

5. **Variant Limit Exceeded**
   - **Cause**: Product has >100 variants
   - **Resolution**: Split into multiple products
   - **System Behavior**: Creation fails with error

6. **Inventory Not Tracked**
   - **Cause**: Product not set to track inventory
   - **Resolution**: Enable inventory tracking in Shopify
   - **System Behavior**: Skips inventory update

### Shopify API Errors
- 401: Authentication failed
- 403: Insufficient permissions
- 404: Resource not found
- 422: Validation failed
- 429: Rate limit exceeded
- 500: Shopify server error

### Error Logs
- All API errors logged with request/response
- Rate limit status tracked
- Failed records logged for retry
- Email notifications for critical failures

## Best Practices

### Initial Setup
1. **Verify Credentials**: Test API access token
2. **Check Permissions**: Ensure all required scopes granted
3. **Configure Filters**: Set up customer/product query filters
4. **Small Test**: Sync 10-20 records first
5. **Verify Mappings**: Check data in WizCommerce
6. **Full Sync**: Run complete sync after validation

### Ongoing Operations
1. **Use Webhooks**: Enable for real-time updates
2. **Incremental Sync**: Regular scheduled syncs for safety
3. **Monitor Rate Limits**: Track API usage
4. **Check Order Status**: Verify fulfillment syncing correctly
5. **Inventory Accuracy**: Regular inventory reconciliation

### Performance Tips
1. **Query Filters**: Use to reduce data transfer
2. **Batch Processing**: Process in reasonable batches
3. **GraphQL**: Use for complex nested data
4. **Webhooks**: Reduce polling frequency
5. **Off-Peak Timing**: Schedule large syncs during low traffic

### Shopify-Specific
1. **Handle Unique Email**: Ensure customer emails unique
2. **Variant Management**: Plan variant structure carefully
3. **Inventory Policies**: Set appropriate out-of-stock policies
4. **Product Status**: Use draft status for testing
5. **Order Tags**: Use for categorization and filtering

## Limitations and Constraints

### Shopify API Limits
- **Rate Limits**: 2 requests/second for REST API (varies by plan)
- **GraphQL Cost**: Query complexity calculated
- **Bucket Size**: Leak rate varies by Shopify plan
- **Concurrent Requests**: Limited based on plan
- **Data Access**: Depends on app permissions

### Data Constraints
- **Email Required**: Customer email mandatory and unique
- **Variant Limit**: Max 100 variants per product
- **Image Limits**: Varies by plan
- **Product Options**: Max 3 options per product
- **Option Values**: Max 100 values per option
- **Order Edits**: Limited after order confirmed

### Synchronization Limitations
- **Order Locking**: Cannot edit orders in certain states
- **Payment Status**: Controlled by Shopify
- **Fulfillment Services**: Must be configured in Shopify
- **Inventory Locations**: Requires Shopify location setup
- **Multi-Currency**: Depends on Shopify plan
- **Markets**: Geographic markets need configuration

### Shopify Plan Constraints
- **Lite**: Limited API features
- **Basic**: Standard API access
- **Shopify**: Full API access
- **Advanced**: Higher rate limits
- **Plus**: Custom features, higher limits

## Troubleshooting Guide

### Connection Issues
**Problem**: "Invalid access token"
- **Solution**: Regenerate token in Shopify admin
- **Check**: Verify store name format (mystore.myshopify.com)
- **Check**: Ensure app has required permissions

**Problem**: "Insufficient permissions"
- **Solution**: Update app scopes in Shopify
- **Required**: read_products, write_products, read_customers, etc.

### Sync Issues
**Problem**: Customers not syncing
- **Check**: Are query filters too restrictive?
- **Check**: Email format valid?
- **Solution**: Adjust customer_query_data filters

**Problem**: Inventory not updating
- **Check**: Is inventory tracking enabled in Shopify?
- **Check**: Correct location selected?
- **Solution**: Enable tracking on product variants

**Problem**: Orders not appearing
- **Check**: Financial status filter
- **Check**: Order date range
- **Solution**: Verify order status in Shopify

### Data Issues
**Problem**: Duplicate customers
- **Check**: Email uniqueness in Shopify
- **Solution**: Merge or update existing customer

**Problem**: Missing product variants
- **Check**: Variant limit (100 max)
- **Solution**: Split product or reduce variants

**Problem**: Wrong inventory count
- **Check**: Multiple location inventory
- **Check**: Inventory policy settings
- **Solution**: Verify location mapping

### Performance Issues
**Problem**: Rate limit errors frequently
- **Solution**: Reduce sync frequency
- **Solution**: Use webhooks instead of polling
- **Solution**: Optimize query filters

## Technical Details

### API Information
- **REST API**: `https://{store}.myshopify.com/admin/api/{version}`
- **GraphQL**: `https://{store}.myshopify.com/admin/api/{version}/graphql.json`
- **API Version**: 2023-10 or later recommended

### Authentication
```
Header: X-Shopify-Access-Token: {access_token}
```

### Webhook Setup
Available webhooks for real-time sync:
- `orders/create` - New order created
- `orders/updated` - Order updated
- `products/create` - Product created
- `products/update` - Product updated
- `customers/create` - Customer created
- `inventory_levels/update` - Inventory changed

### Rate Limit Headers
```
X-Shopify-Shop-Api-Call-Limit: 32/40
Retry-After: 2.0
```

## Frequently Asked Questions

**Q: How do I handle Shopify rate limits?**
A: System automatically throttles. Use webhooks for real-time needs.

**Q: Can I sync multiple Shopify stores?**
A: No, each WizCommerce tenant connects to one Shopify store. Use separate tenants.

**Q: What happens to orders when syncing?**
A: Orders imported to WizCommerce. Fulfillments can be pushed back to Shopify.

**Q: How are product variants handled?**
A: Each Shopify variant syncs as separate product with parent relationship.

**Q: Can I sync archived products?**
A: Configure in filters. By default, only active products synced.

**Q: What about Shopify POS orders?**
A: POS orders sync like online orders if location configured.

**Q: How do I handle returns/refunds?**
A: Refund status synced from Shopify. Credit memos handled separately.

**Q: Can I customize product descriptions?**
A: Yes, via workflow transformations, but maintains Shopify source.

**Q: What about Shopify gift cards?**
A: Gift card products supported. Balance tracking separate.

**Q: How are customer tags used?**
A: Tags synced to WizCommerce for segmentation and filtering.
