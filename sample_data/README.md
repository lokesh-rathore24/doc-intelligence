# WizCommerce Integration Documentation

Welcome to the WizCommerce Integration Documentation! This comprehensive guide covers all integrations available in the WizCommerce platform.

## Purpose

These documents are designed for:
- **Business Users**: Understanding how integrations work
- **Support Teams**: Troubleshooting integration issues
- **Implementation Teams**: Setting up and configuring integrations
- **Sales Teams**: Understanding integration capabilities and limitations
- **AI/RAG Systems**: Providing context for answering integration-related questions

## Documentation Structure

### [00. Integration Overview](./00_Integration_Overview.md)
**Start here!** Comprehensive overview of how WizCommerce integrations work, including:
- Core concepts (Pull/Push operations, sync types)
- Integration architecture (API clients, controllers, transformers, exporters)
- Data flow patterns
- Supported entities across integrations
- Sync tracking and error handling
- Best practices and limitations

### Major ERP & Accounting Integrations

#### [01. QuickBooks Online Integration](./01_QuickBooks_Online_Integration.md)
Cloud-based accounting platform by Intuit
- **Entities**: Customers, Orders (Invoices), Inventory Items, Payments
- **Authentication**: OAuth 2.0
- **Sync Direction**: Pull & Push
- **Key Features**: Incremental sync, batch processing, automatic token refresh
- **Best For**: Small to medium businesses using QuickBooks for accounting

#### [02. NetSuite Integration](./02_NetSuite_Integration.md)
Oracle's comprehensive ERP platform
- **Entities**: Customers, Products (multiple types), Orders, Inventory, Invoices, Shipments, Credit Memos
- **Authentication**: Token-Based Auth (OAuth 1.0)
- **Sync Direction**: Pull & Push
- **Key Features**: Multi-variant products, multi-location inventory, SuiteScript support
- **Best For**: Mid to large enterprises with complex ERP needs

#### [03. Sage 100 Integration](./06_Additional_Integrations.md#sage-100-integration)
Traditional ERP system (formerly MAS 90/200)
- **Entities**: Customers, Items, Orders, Inventory, Invoices
- **Authentication**: API Layer or Database Access
- **Sync Direction**: Pull & Push (limited)
- **Key Features**: Multi-company support, custom fields
- **Best For**: Established businesses using Sage 100 ERP

#### [04. Business Central Integration](./06_Additional_Integrations.md#business-central-integration)
Microsoft Dynamics 365 Business Central
- **Entities**: Customers, Items, Sales Orders, Inventory, Invoices, Payments
- **Authentication**: Azure AD OAuth 2.0
- **Sync Direction**: Pull & Push
- **Key Features**: Multi-location, dimensions, v1 & v2 APIs
- **Best For**: Organizations in Microsoft ecosystem

#### [05. SAP Integration](./06_Additional_Integrations.md#sap-integration)
SAP Business One and S/4HANA
- **Entities**: Business Partners, Items, Orders, Inventory, Invoices, Deliveries, Payments
- **Authentication**: Service Layer Session
- **Sync Direction**: Pull & Push
- **Key Features**: Batch operations, warehouse management
- **Best For**: Large enterprises using SAP ERP

### Inventory Management Systems

#### [06. Fishbowl Integration](./03_Fishbowl_Integration.md)
Inventory management and manufacturing
- **Entities**: Customers, Products, Inventory, Orders, Categories, Product-Category Mapping
- **Authentication**: Bearer Token
- **Sync Direction**: Pull & Push
- **Key Features**: SQL-based queries, batch processing, CSV import
- **Best For**: Manufacturing and warehouse operations

#### [07. SOS Inventory Integration](./06_Additional_Integrations.md#sos-inventory-integration)
Cloud inventory and order management
- **Entities**: Buyers, Orders, Inventory, Invoices, Shipments, Payments
- **Authentication**: API Key
- **Sync Direction**: Pull & Push
- **Key Features**: Real-time updates, pull by ID
- **Best For**: Small to medium businesses needing inventory management

### E-Commerce Platforms

#### [08. Shopify Integration](./04_Shopify_Integration.md)
Leading e-commerce platform
- **Entities**: Customers, Products, Orders, Inventory, Shipments, Payments
- **Authentication**: OAuth or Access Token
- **Sync Direction**: Pull & Push
- **Key Features**: GraphQL API, webhooks, variant management
- **Best For**: Online retailers using Shopify storefronts

#### [09. BigCommerce Integration](./06_Additional_Integrations.md#bigcommerce-integration)
E-commerce platform for growing businesses
- **Entities**: Customers, Products, Orders, Inventory
- **Authentication**: OAuth or API credentials
- **Sync Direction**: Pull & Push
- **Key Features**: Webhooks, variant support, image sync
- **Best For**: Growing online businesses

### File-Based Integrations

#### [10. S3/FTP File Integration](./05_S3_FTP_File_Integration.md)
Flexible file-based data import
- **Supported Files**: CSV, Excel (XLSX), TXT (tab-separated)
- **Entities**: All entities (Products, Buyers, Inventory, Orders, Categories, Collections, etc.)
- **Sync Direction**: Import Only
- **Key Features**: Multiple file formats, batch processing, automatic file detection
- **Best For**: Legacy systems, custom data sources, bulk imports

#### [11. Alliance Integration](./06_Additional_Integrations.md#alliance-integration)
Specialized file-based integration
- **Entities**: Buyers, Products, Inventory, Orders
- **Sync Direction**: Import & Export
- **Key Features**: Custom file formats
- **Best For**: Alliance system users

#### [12. Tremont Integration](./06_Additional_Integrations.md#tremont-integration)
Customer data file import
- **Entities**: Buyers, Addresses, Contacts
- **Sync Direction**: Import Only
- **Key Features**: Simple file-based import
- **Best For**: Customer data migration

### Specialized Integrations

#### [13. Sage Brook Integration](./06_Additional_Integrations.md#sage-brook-integration)
Specialized ERP integration
- **Entities**: Buyers, Orders, Inventory, Products, Invoices, Shipments, Payments, Users, Categories, Collections, Promo Codes
- **Authentication**: Custom API
- **Sync Direction**: Pull & Push
- **Key Features**: Comprehensive entity support, custom transformers
- **Best For**: Sage Brook system users

#### [14. JLN Public Integration](./06_Additional_Integrations.md#jln-public-integration)
JLN system connectivity
- **Entities**: Inventory, Product Catalog Mapping, Products, Buyers, Orders, Shipments, Invoices
- **Authentication**: Custom API
- **Sync Direction**: Pull
- **Key Features**: Pull by ID, custom transformers
- **Best For**: JLN system users

#### [15. XORO Integration](./06_Additional_Integrations.md#xoro-integration)
Order management focus
- **Entities**: Orders
- **Authentication**: API
- **Sync Direction**: Pull & Push
- **Key Features**: Bidirectional order sync
- **Best For**: XORO order management users

#### [16. Order Desk Integration](./06_Additional_Integrations.md#order-desk-integration)
Order consolidation platform
- **Entities**: Orders
- **Authentication**: API Key
- **Sync Direction**: Pull
- **Key Features**: Order import, multi-channel consolidation
- **Best For**: Businesses managing orders from multiple channels

#### [17. Art Studios Integration](./06_Additional_Integrations.md#art-studios-integration)
Art supply and framing industry
- **Entities**: Buyers, Documents (Orders), Products, Inventory
- **Authentication**: Custom API
- **Sync Direction**: Pull & Export
- **Key Features**: Industry-specific data handling
- **Best For**: Art supply and framing businesses

#### [18. Market Time Integration](./06_Additional_Integrations.md#market-time-integration)
Trade show and wholesale market management
- **Entities**: Market data, Orders, Customers
- **Authentication**: API
- **Sync Direction**: Pull
- **Key Features**: Trade show order management
- **Best For**: Wholesale businesses, trade show operations

## Quick Reference

### Integration Capabilities Matrix

| Integration | Customers | Products | Orders | Inventory | Invoices | Payments | Shipments | Push |
|------------|-----------|----------|--------|-----------|----------|----------|-----------|------|
| QuickBooks Online | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ |
| NetSuite | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| Fishbowl | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| Shopify | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| S3/FTP | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ |
| SOS Inventory | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Business Central | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| SAP | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| BigCommerce | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |

✓ = Supported | ✗ = Not Supported | Limited = Partial Support

### Authentication Methods

| Authentication Type | Integrations |
|-------------------|--------------|
| OAuth 2.0 | QuickBooks Online, Business Central, Shopify (option) |
| OAuth 1.0 | NetSuite |
| Bearer Token | Fishbowl |
| API Key | SOS Inventory, Order Desk, BigCommerce (option) |
| Access Token | Shopify |
| Session-Based | SAP |
| File-Based | S3/FTP, Alliance, Tremont |
| Custom API | Sage Brook, JLN Public, XORO, Art Studios |

### Common Integration Patterns

#### ERP Integration Pattern
1. Pull customers first (dependency)
2. Pull products/items
3. Pull inventory levels
4. Pull orders
5. Push orders back to ERP
6. Pull invoices
7. Push payments

#### E-Commerce Integration Pattern
1. Pull products and inventory
2. Push inventory updates (real-time)
3. Pull orders (real-time or scheduled)
4. Push fulfillment/shipments
5. Pull customer data

#### File-Based Integration Pattern
1. Files placed in S3/FTP
2. System detects new files
3. Parse file content
4. Transform data
5. Import to WizCommerce
6. Send notification

## Common Terminology

- **Pull/Import**: Bringing data from external system into WizCommerce
- **Push/Export**: Sending data from WizCommerce to external system
- **Sync**: Synchronization operation (can be pull or push)
- **Incremental Sync**: Only syncing changed records since last sync
- **Full Sync**: Syncing all records
- **Entity**: Type of data (e.g., customer, product, order)
- **Transformer**: Component that converts external format to WizCommerce format
- **Exporter**: Component that converts WizCommerce format to external format
- **Reference ID**: External system's unique identifier for a record
- **Batch**: Group of records processed together
- **Sync History**: Log of sync operations with status and metadata

## Getting Started

### For New Users
1. Read the [Integration Overview](./00_Integration_Overview.md)
2. Find your integration in the list above
3. Read the specific integration documentation
4. Follow setup instructions
5. Test with small dataset
6. Proceed with full sync

### For Troubleshooting
1. Check sync history for errors
2. Review specific integration's "Troubleshooting" section
3. Verify credentials and permissions
4. Check entity dependencies (e.g., customers before orders)
5. Contact support with sync ID and error details

### For Implementation
1. Review integration capabilities matrix
2. Read specific integration documentation
3. Plan entity sync order
4. Configure field mappings
5. Set up sync schedules
6. Test thoroughly before production

## Support Resources

- **Sync History**: Check integration sync logs in WizCommerce
- **Error Logs**: Detailed error messages and stack traces
- **Email Notifications**: Automatic alerts for sync failures
- **Support Portal**: Submit tickets with sync IDs
- **API Documentation**: Each platform's API docs (linked in individual guides)

## Document Maintenance

These documents are maintained by the WizCommerce team and updated as integrations evolve. For the most current information:
- Check document last updated date
- Verify integration version in WizCommerce
- Consult support for latest changes

---

**Last Updated**: November 2024
**Documentation Version**: 1.0
**Maintained By**: WizCommerce Integration Team

## Feedback

Have suggestions for improving this documentation? Contact the WizCommerce support team or submit feedback through the support portal.
