# Additional Integrations

This document covers the remaining WizCommerce integrations that follow similar patterns to the major integrations.

---

## SOS Inventory Integration

### Overview
SOS Inventory is a cloud-based inventory and order management system. WizCommerce integrates with SOS Inventory to sync customers, orders, inventory, invoices, shipments, and payments.

### How It Works
- **API Authentication**: REST API with API key authentication
- **Pull & Push**: Supports both importing from and exporting to SOS Inventory
- **Incremental Sync**: Date-based incremental synchronization
- **Real-time Updates**: Can push changes immediately to SOS Inventory

### Supported Entities

#### 1. Buyers/Customers
- **Pull**: Yes - Customer information, contacts, addresses
- **Push**: Yes - New customers and updates
- **Sync Method**: REST API calls

#### 2. Orders
- **Pull**: Yes - Sales orders with line items
- **Push**: Yes - Create new orders in SOS Inventory
- **Sync Method**: REST API

#### 3. Inventory
- **Pull**: Yes - Stock levels, locations
- **Push**: No - Read-only from SOS Inventory
- **Sync Method**: REST API queries

#### 4. Invoices
- **Pull**: Yes - Invoice records linked to orders
- **Push**: Limited
- **Sync Method**: REST API

#### 5. Shipments
- **Pull**: Yes - Fulfillment records
- **Push**: Yes - Create shipments with tracking
- **Sync Method**: REST API

#### 6. Payments
- **Pull**: Yes - Payment records
- **Push**: Yes - Record payments against invoices
- **Sync Method**: REST API

### Key Features
- **Pull by ID**: Can sync specific entities by their ID
- **Batch Operations**: Processes records in batches for efficiency
- **Error Recovery**: Automatic retry on API failures
- **Field Mapping**: Configurable field mappings

### Limitations
- API rate limits apply per SOS Inventory subscription
- Some advanced features require SOS Inventory plan upgrade
- Inventory updates are pull-only

### Best Practices
- Sync customers before orders
- Use incremental sync for regular operations
- Monitor API usage to stay within limits
- Schedule syncs during off-peak hours

---

## Sage Brook Integration

### Overview
Sage Brook is a specialized ERP integration. WizCommerce connects with Sage Brook to sync customers, orders, inventory, products, and related data.

### How It Works
- **API Authentication**: Custom API authentication
- **Pull & Push**: Bidirectional synchronization
- **Transformers**: Custom data transformers for Sage Brook format
- **Batch Processing**: Efficient batch data handling

### Supported Entities

#### 1. Buyers/Customers
- **Pull**: Yes - Customer master data
- **Push**: Yes - Customer creation and updates
- **Features**: Multiple addresses, contacts, payment terms

#### 2. Orders
- **Pull**: Yes - Sales orders
- **Push**: Yes - Create orders in Sage Brook
- **Features**: Order line items, pricing, tax details

#### 3. Inventory
- **Pull**: Yes - Stock levels
- **Push**: Limited
- **Features**: Location-based inventory

#### 4. Products
- **Pull**: Yes - Product catalog
- **Push**: Yes - Product updates
- **Features**: Product attributes, categories

#### 5. Invoices
- **Pull**: Yes - Invoice records
- **Push**: Yes - Create invoices
- **Features**: Payment status, line items

#### 6. Shipments
- **Pull**: Yes - Shipment records
- **Push**: Yes - Fulfillment creation
- **Features**: Tracking information

#### 7. Payments
- **Pull**: Yes - Payment records
- **Push**: Yes - Payment application
- **Features**: Link to invoices

#### 8. Users
- **Pull**: Yes - User accounts
- **Push**: Limited
- **Features**: User roles and permissions

#### 9. Categories
- **Pull**: Yes - Product categories
- **Push**: Yes - Category management
- **Features**: Hierarchical categories

#### 10. Collections
- **Pull**: Yes - Product collections
- **Push**: Yes - Collection management
- **Features**: Product groupings

#### 11. Promo Codes
- **Pull**: Yes - Promotional codes
- **Push**: Limited
- **Features**: Discount rules

### Key Features
- Comprehensive entity support
- Custom field mapping via transformers
- Pull by ID capability
- Batch processing for performance

### Limitations
- Some entities are read-only
- Custom API endpoints may have specific requirements
- Depends on Sage Brook version and configuration

---

## Business Central Integration

### Overview
Microsoft Dynamics 365 Business Central integration enables synchronization of financial and operational data between Business Central ERP and WizCommerce.

### How It Works
- **OAuth 2.0**: Azure AD authentication
- **OData API**: Uses Business Central OData web services
- **API Version**: Multiple API versions supported (v1.0, v2.0)
- **Tenant-Specific**: Each tenant has unique Business Central instance

### Supported Entities

#### 1. Customers
- **Pull**: Yes - Customer master data from Business Central
- **Push**: Yes - Create/update customers
- **Features**: Contact information, payment terms, credit limits

#### 2. Items/Products
- **Pull**: Yes - Item master data
- **Push**: Limited - Product information updates
- **Features**: Inventory items, service items, non-inventory items

#### 3. Sales Orders
- **Pull**: Yes - Sales order documents
- **Push**: Yes - Create orders in Business Central
- **Features**: Order lines, pricing, discounts

#### 4. Inventory
- **Pull**: Yes - Stock levels by location
- **Push**: No - Inventory adjustments done in Business Central
- **Features**: Multi-location inventory

#### 5. Invoices
- **Pull**: Yes - Posted sales invoices
- **Push**: Limited - Invoice creation
- **Features**: Payment status, due dates

#### 6. Payments
- **Pull**: Yes - Payment records
- **Push**: Yes - Record customer payments
- **Features**: Payment application to invoices

### Versions
**v1 (Standard API)**:
- Basic entity support
- Standard Business Central API endpoints

**v2 (Enhanced API)**:
- Additional entities
- Better performance
- More field options

### Key Features
- Azure AD security
- Multi-location support
- Real-time API access
- Dimension support (financial dimensions)

### Limitations
- Requires Business Central Premium or higher for full API access
- API permissions must be granted in Azure AD
- Rate limits based on Business Central license
- Some operations require specific permissions

### Best Practices
- Use v2 API where possible for better features
- Configure Azure AD app with minimal required permissions
- Use incremental sync to reduce API load
- Test in sandbox environment first

---

## SAP Integration

### Overview
SAP integration connects WizCommerce with SAP ERP systems, supporting various SAP modules including SAP Business One and SAP S/4HANA.

### How It Works
- **Service Layer API**: Uses SAP Service Layer REST API
- **Session Authentication**: Session-based authentication
- **Batch Operations**: OData batch requests for efficiency
- **Real-time**: Near real-time data synchronization

### Supported Entities

#### 1. Business Partners (Customers)
- **Pull**: Yes - Customer master data
- **Push**: Yes - Create business partners
- **Features**: Addresses, contacts, payment terms, groups

#### 2. Items
- **Pull**: Yes - Item master data
- **Push**: Limited - Item updates
- **Features**: Inventory items, sales items, pricing

#### 3. Orders
- **Pull**: Yes - Sales orders
- **Push**: Yes - Create sales orders
- **Features**: Order lines, pricing, delivery info

#### 4. Inventory
- **Pull**: Yes - Warehouse inventory
- **Push**: No - Inventory managed in SAP
- **Features**: Warehouse-wise stock levels

#### 5. Invoices (A/R Invoices)
- **Pull**: Yes - Accounts receivable invoices
- **Push**: Yes - Create invoices
- **Features**: Payment terms, due dates

#### 6. Deliveries
- **Pull**: Yes - Delivery documents
- **Push**: Yes - Create deliveries
- **Features**: Shipping information

#### 7. Payments (Incoming Payments)
- **Pull**: Yes - Payment receipts
- **Push**: Yes - Record payments
- **Features**: Payment allocation

### Key Features
- Service Layer API for standardized access
- Session management with auto-renewal
- Batch operations for performance
- Supports SAP Business One and S/4HANA

### Limitations
- Requires SAP Service Layer installation
- Session timeouts require re-authentication
- API complexity varies by SAP version
- Custom fields require specific configuration
- Some operations need specific SAP licenses

### Best Practices
- Keep Service Layer version updated
- Use batch operations for bulk data
- Monitor session timeouts
- Configure proper SAP user permissions
- Test with non-production SAP system first

---

## BigCommerce Integration

### Overview
BigCommerce is an e-commerce platform. WizCommerce integrates to sync products, customers, and orders between platforms.

### How It Works
- **API Authentication**: OAuth or API credentials
- **REST API**: BigCommerce V3 API
- **Webhooks**: Real-time updates via webhooks
- **Rate Limits**: 20,000 requests per hour per store

### Supported Entities

#### 1. Customers
- **Pull**: Yes - Customer accounts
- **Push**: Yes - Create customers
- **Features**: Addresses, customer groups

#### 2. Products
- **Pull**: Yes - Product catalog
- **Push**: Yes - Product management
- **Features**: Variants, images, categories

#### 3. Orders
- **Pull**: Yes - Store orders
- **Push**: Limited
- **Features**: Order status, line items

#### 4. Inventory
- **Pull**: Yes - Stock levels
- **Push**: Yes - Inventory updates
- **Features**: Variant-level inventory

### Key Features
- Webhook support for real-time updates
- Variant management
- Image synchronization
- Category mapping

### Limitations
- Rate limits strictly enforced
- Variant structure must match BigCommerce model
- Some fields are read-only

---

## Sage 100 Integration

### Overview
Sage 100 (formerly Sage MAS 90/200) integration provides connectivity between WizCommerce and Sage 100 ERP.

### How It Works
- **API Layer**: Custom API layer or direct database access
- **Data Export**: May use file-based exchange
- **Scheduled Sync**: Regular synchronization schedules

### Supported Entities

#### 1. Customers
- **Pull**: Yes - Customer master file
- **Push**: Yes - Customer creation
- **Features**: Payment terms, credit limits

#### 2. Items/Products
- **Pull**: Yes - Inventory items
- **Push**: Limited
- **Features**: Item details, pricing

#### 3. Orders
- **Pull**: Yes - Sales orders
- **Push**: Yes - Order entry
- **Features**: Order processing

#### 4. Inventory
- **Pull**: Yes - Inventory quantities
- **Push**: No
- **Features**: Location-based inventory

#### 5. Invoices
- **Pull**: Yes - A/R invoices
- **Push**: Limited
- **Features**: Invoice details

### Key Features
- Sage 100 specific data structures
- Company code support (multi-company)
- Custom field mapping

### Limitations
- May require Sage 100 API license
- Version-specific implementation
- Some operations require Sage 100 modules

---

## Order Desk Integration

### Overview
Order Desk is an order management platform. WizCommerce integrates to import orders for processing.

### How It Works
- **API Key**: Simple API key authentication
- **REST API**: Order Desk REST API
- **Pull-Based**: Primarily pulls orders from Order Desk

### Supported Entities

#### 1. Orders
- **Pull**: Yes - Order import from Order Desk
- **Push**: No - Read-only
- **Features**: Order details, customer info, line items

### Key Features
- Order consolidation from multiple channels
- Simple integration setup
- Automatic order import

### Limitations
- Pull-only integration
- Limited to order entity
- Depends on Order Desk subscription features

---

## Alliance Integration

### Overview
Alliance is a specialized integration using file-based data exchange.

### How It Works
- **File-Based**: CSV/Excel file imports
- **Pull & Export**: Can import from files and export to files
- **Scheduled Processing**: Processes files on schedule

### Supported Entities

#### 1. Buyers
- **Import**: Yes - Customer data from files
- **Export**: Yes - Customer export

#### 2. Products
- **Import**: Yes - Product catalog
- **Export**: No

#### 3. Inventory
- **Import**: Yes - Stock levels
- **Export**: No

#### 4. Orders
- **Export**: Yes - Order export for Alliance
- **Import**: Limited

### Key Features
- File-based import/export
- Custom file format support
- Batch processing

### Limitations
- Not real-time (file-based)
- Requires file format adherence
- Manual file management may be needed

---

## Tremont Integration

### Overview
Tremont integration is file-based, focusing on customer and address data imports.

### How It Works
- **File Import**: CSV/Excel file processing
- **S3-Based**: Files stored in S3
- **Scheduled**: Regular file processing

### Supported Entities

#### 1. Buyers
- **Import**: Yes - Customer master data

#### 2. Addresses
- **Import**: Yes - Customer addresses

#### 3. Contacts
- **Import**: Yes - Contact information

### Key Features
- Simple file-based import
- Customer data focused
- Template-based file format

### Limitations
- Import-only
- Limited to customer-related entities
- File format must match template

---

## JLN Public Integration

### Overview
JLN Public integration supports inventory, products, buyers, and orders synchronization.

### How It Works
- **Custom API**: JLN-specific API endpoints
- **Pull-Based**: Primarily imports from JLN
- **Entity-Specific**: Different endpoints per entity

### Supported Entities

#### 1. Inventory
- **Pull**: Yes - Stock levels

#### 2. Product Catalog Mapping
- **Pull**: Yes - Price lists and catalogs

#### 3. Products
- **Pull**: Yes - Product data

#### 4. Buyers
- **Pull**: Yes - Customer data

#### 5. Orders
- **Pull**: Yes - Order information

#### 6. Shipments
- **Pull**: Yes - Shipment records

#### 7. Invoices
- **Pull**: Yes - Invoice documents

### Key Features
- Comprehensive entity support
- Custom transformers for JLN data format
- Pull by ID capability

### Limitations
- Pull-only integration
- Specific to JLN system structure

---

## XORO Integration

### Overview
XORO integration is focused on order synchronization.

### How It Works
- **API Integration**: XORO API connectivity
- **Pull & Push**: Bidirectional order sync

### Supported Entities

#### 1. Orders
- **Pull**: Yes - Import orders from XORO
- **Push**: Yes - Push orders to XORO

### Key Features
- Order-focused integration
- Simple setup
- Bidirectional sync

### Limitations
- Limited to order entity
- Specific XORO implementation

---

## Art Studios Integration

### Overview
Art Studios integration connects with art supply and framing businesses using specialized systems.

### How It Works
- **API-Based**: Custom API integration
- **Pull & Export**: Import and export capabilities

### Supported Entities

#### 1. Buyers
- **Pull**: Yes - Customer import

#### 2. Documents (Orders)
- **Pull**: Yes - Order import
- **Export**: Yes - Order export

#### 3. Products
- **Pull**: Yes - Product catalog

#### 4. Inventory
- **Pull**: Yes - Stock levels

### Key Features
- Industry-specific data handling
- Custom transformers for art industry
- Order import/export

### Limitations
- Specific to art industry systems
- Custom data structures

---

## Market Time Integration

### Overview
Market Time is a sales and order management system for wholesale markets and trade shows.

### How It Works
- **API Integration**: Market Time API
- **Pull-Based**: Import market and order data

### Supported Entities
- Market data
- Order information
- Customer data from trade shows

### Key Features
- Trade show order management
- Market-specific data structures

### Limitations
- Specific to Market Time system
- Limited entity support

---

## General Best Practices (All Integrations)

### Setup
1. Verify credentials before full sync
2. Test with small dataset first
3. Understand entity dependencies
4. Configure field mappings carefully
5. Set up error notifications

### Operations
1. Use incremental sync for regular operations
2. Schedule full syncs periodically for reconciliation
3. Monitor sync history and errors
4. Keep credentials secure and updated
5. Document custom configurations

### Performance
1. Batch process where possible
2. Use appropriate batch sizes
3. Schedule heavy syncs during off-peak hours
4. Monitor API rate limits
5. Optimize query filters

### Troubleshooting
1. Check credentials first
2. Verify entity dependencies
3. Review error logs
4. Test with single records
5. Contact support with sync IDs

### Security
1. Use minimum required permissions
2. Rotate credentials regularly
3. Monitor API usage
4. Secure webhook endpoints
5. Audit integration access logs

---

## Getting Help

For integration-specific issues:
1. Check integration documentation
2. Review sync history for error details
3. Verify credentials and permissions
4. Test connectivity with small dataset
5. Contact WizCommerce support with:
   - Integration type
   - Tenant ID
   - Sync ID
   - Error messages
   - Steps to reproduce

## Additional Resources
- API documentation for each platform
- Field mapping guides
- Troubleshooting checklists
- Video tutorials
- Support knowledge base
