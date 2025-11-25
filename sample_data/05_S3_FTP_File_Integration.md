# S3/FTP File-Based Integration

## Overview

The S3/FTP integration enables WizCommerce to import data from CSV, Excel (XLSX), and TXT files stored in Amazon S3 buckets or FTP servers. This flexible file-based integration supports comprehensive data imports including products, buyers, inventory, orders, categories, and more.

## How It Works

### Authentication & Access
- **S3 Integration**: Uses AWS credentials for bucket access
- **FTP Integration**: Uses same mechanism with FTP-specific credentials
- **Bucket Configuration**: Requires S3 bucket name and optional folder path
- **File Access**: Reads files directly from configured storage location
- **Signed URLs**: Generates temporary signed URLs for file access (7-day expiry)

### Connection Setup
1. Admin configures S3 bucket name
2. Set folder path for organized file structure
3. Configure AWS credentials (handled by platform)
4. Define file prefixes for each entity type
5. Set file formats (CSV, XLSX, TXT) per entity
6. Configure sheet names for Excel files

### Data Sync Flow

#### File-Based Import Process
1. **List Files**: Scan S3 bucket/folder for new files based on prefix
2. **Filter by Date**: Only process files modified since last sync
3. **Download File**: Fetch file content from S3
4. **Parse File**: Read CSV/Excel/TXT based on configuration
5. **Transform Data**: Map file columns to WizCommerce fields using transformer
6. **Import Data**: Create or update WizCommerce records
7. **Track Sync**: Log file URL, status, and any errors
8. **Send Notification**: Email confirmation on success/failure

## Supported Entities

### 1. Products
**Import: Yes** | **Export: No**

#### What We Import
- Product master data (SKU, name, description)
- Product variants and attributes
- Pricing information
- Product specifications
- Categories and collections membership
- Product status
- Custom product fields
- Images (URLs in file)

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: For Excel files (default: "Data Sheet")
- **File Prefix**: Used to identify product files (e.g., "product_", "items_")

#### File Format
Columns in file map to WizCommerce product fields:
- SKU (required)
- Product Name
- Description
- Price
- Category
- Collection
- Status
- Custom fields (configurable)

#### Limitations
- File must contain header row
- SKU must be unique
- Large files processed in chunks
- File size limits may apply
- Image URLs processed separately

### 2. Buyers/Customers
**Import: Yes** | **Export: No**

#### What We Import
- Company information
- Customer contacts
- Multiple addresses per buyer
- Payment terms
- Customer groups
- Tax settings
- Custom fields
- Account status

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable (default: "Data Sheet")
- **File Prefix**: Identifies buyer files (e.g., "customer_", "buyer_")

#### Related Entities
Can import buyer-related data in separate files:
- **Addresses**: Separate file with buyer reference
- **Contacts**: Separate file with buyer reference

#### File Format
Buyer file columns:
- Buyer Reference ID (required)
- Company Name
- Email
- Phone
- Payment Terms
- Customer Group
- Custom fields

#### Limitations
- Buyer reference must be unique
- Addresses link via reference ID
- Contacts link via reference ID
- Email validation applied

### 3. Addresses
**Import: Yes** | **Export: No**

#### What We Import
- Street address
- City, state, postal code
- Country
- Address type (billing, shipping, etc.)
- Address name/alias
- Contact at address

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "address_"

#### File Format
- Buyer Reference ID (links to buyer)
- Address Line 1
- Address Line 2
- City
- State
- Postal Code
- Country
- Address Type

#### Limitations
- Must reference existing buyer
- Address validation applied
- Country codes must be valid

### 4. Contacts
**Import: Yes** | **Export: No**

#### What We Import
- Contact name
- Email
- Phone
- Designation/role
- Contact type
- Primary contact flag

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "contact_"

#### File Format
- Buyer Reference ID (links to buyer)
- Contact Name
- Email
- Phone
- Designation
- Is Primary

#### Limitations
- Must reference existing buyer
- Email validation applied
- Phone format validation

### 5. Inventory
**Import: Yes** | **Export: No**

#### What We Import
- SKU/Product reference
- Available quantity
- Reserved quantity
- On-order quantity
- Backorder settings
- Inventory tracking flag
- Location-specific inventory
- Notes

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "inventory_", "stock_"

#### File Format
- SKU (product reference)
- Available Quantity
- Reserved Quantity
- On Order Quantity
- Backorder Allowed (Yes/No)
- Inventory Tracking (Yes/No)

#### Limitations
- Product must exist before inventory import
- Quantities must be numeric
- Negative quantities handled per configuration

### 6. Categories
**Import: Yes** | **Export: No**

#### What We Import
- Category name
- Category description
- Parent category (for hierarchy)
- Category status
- Display order

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "category_"

#### File Format
- Category ID/Name
- Description
- Parent Category
- Status
- Sort Order

#### Limitations
- Category hierarchies supported
- Circular references not allowed

### 7. Collections
**Import: Yes** | **Export: No**

#### What We Import
- Collection name
- Description
- Collection type
- Status
- Products in collection

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "collection_"

#### File Format
- Collection Name
- Description
- Status
- Product SKUs (comma-separated or separate rows)

#### Limitations
- Products must exist first
- Collection name must be unique

### 8. Orders
**Import: Yes** | **Export: No**

#### What We Import
- Order header information
- Customer reference
- Order date
- Status
- Total amount
- Payment status
- Shipping address
- Billing address
- Order notes

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "order_"

#### Related Files
- **Order Items**: Separate file with line items
- Links via Order Reference ID

#### File Format (Order Header)
- Order Number
- Customer Reference
- Order Date
- Status
- Total Amount
- Shipping Address Reference
- Billing Address Reference

#### File Format (Order Items)
- Order Reference
- SKU
- Quantity
- Unit Price
- Discount
- Line Total

#### Limitations
- Customer must exist
- Products must exist
- Two-file approach (header + items)

### 9. Shipments
**Import: Yes** | **Export: No**

#### What We Import
- Shipment number
- Order reference
- Tracking number
- Carrier
- Ship date
- Shipped items and quantities
- Shipment status

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "shipment_"

#### Limitations
- Order must exist
- Products in shipment must be in order

### 10. Invoices
**Import: Yes** | **Export: No**

#### What We Import
- Invoice number
- Order/customer reference
- Invoice date
- Due date
- Line items
- Tax details
- Payment status

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **Sheet Name**: Configurable
- **File Prefix**: E.g., "invoice_"

#### Limitations
- Order/customer must exist
- Line items in same or separate file

### 11. Modifier Setup
**Import: Yes** | **Export: No**

#### What We Import
- Modifier names
- Modifier options
- Pricing adjustments
- Modifier rules

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **File Prefix**: E.g., "modifier_"

#### Limitations
- Specific to modifier-enabled products
- Complex modifier rules need careful formatting

### 12. Variant-Modifier Mapping
**Import: Yes** | **Export: No**

#### What We Import
- Product variant references
- Modifier assignments
- Mapping relationships

#### File Configuration
- **File Type**: xlsx, csv, or txt
- **File Prefix**: E.g., "variant_modifier_"

#### Limitations
- Variants and modifiers must exist first

## Sync Configuration

### File Organization
Files organized in S3 bucket/folder structure:
```
s3://my-bucket/wiz-commerce/
  ├── products/
  │   └── product_2024-01-15.xlsx
  ├── customers/
  │   └── customer_2024-01-15.csv
  ├── inventory/
  │   └── inventory_2024-01-15.txt
  └── orders/
      ├── order_2024-01-15.csv
      └── order_items_2024-01-15.csv
```

### File Naming Convention
- **Prefix-based**: Files identified by configured prefix
- **Date-based**: Optional date in filename for organization
- **Extension-based**: .xlsx, .csv, or .txt

### Entity Processing Order
Files processed in dependency order:
1. Categories
2. Collections
3. Buyers
4. Addresses
5. Contacts
6. Products
7. Inventory
8. Orders
9. Order Items
10. Modifier Setup
11. Variant-Modifier Mapping
12. Shipments
13. Invoices

### Sync Types
1. **Automated Sync**: Scheduled file check and import
2. **Manual Sync**: User triggers file import
3. **Single File Import**: Import specific file by URL
4. **Batch Import**: Process all new files in folder

### File Detection
- **Last Modified Date**: Only processes files newer than last sync
- **File Prefix Matching**: Uses configured prefix to identify file type
- **Multiple Files**: Processes all matching files

## File Format Requirements

### CSV Format
- **Delimiter**: Comma (,) by default
- **Header Row**: First row must contain column names
- **Encoding**: UTF-8 (auto-detects latin1 if needed)
- **Quote Character**: Double quotes (") for fields with commas
- **Line Endings**: CRLF or LF supported

### Excel (XLSX) Format
- **Sheet Name**: Configurable per entity (default: "Data Sheet")
- **Header Row**: First row in sheet
- **Data Types**: All read as strings for consistency
- **Multiple Sheets**: Only configured sheet processed
- **Formula Cells**: Values extracted, not formulas

### TXT Format
- **Delimiter**: Tab-separated by default
- **Header Row**: First row required
- **Encoding**: Auto-detected (UTF-8, latin1)
- **Quote Handling**: Similar to CSV

### Column Mapping
Column names in file map to WizCommerce fields via transformer:
- Exact match: Column name = field name
- Case-insensitive matching supported
- Custom mapping via configuration
- Default values for missing columns

## Data Transformation

### Transformer Configuration
Each entity has configurable transformer:
- **Field Mapping**: Map file columns to WizCommerce fields
- **Data Type Conversion**: Convert strings to appropriate types
- **Default Values**: Apply defaults for missing fields
- **Validation Rules**: Validate data before import
- **Custom Logic**: Apply business rules during transformation

### Pre-Processing
- **Data Cleaning**: Trim whitespace, handle nulls
- **Format Standardization**: Dates, phone numbers, etc.
- **Validation**: Check required fields, data types
- **Deduplication**: Handle duplicate records per configuration

### Post-Processing
- **Relationship Building**: Link related records
- **Status Updates**: Set appropriate statuses
- **Audit Trail**: Log import results
- **Notifications**: Send email confirmations

## Error Handling

### Common Errors

1. **File Not Found**
   - **Cause**: No files match prefix or all files already processed
   - **Resolution**: Check file prefix configuration and file names
   - **System Behavior**: Skips sync, status: SKIPPED

2. **Invalid File Format**
   - **Cause**: File corrupted or wrong format
   - **Resolution**: Re-export file in correct format
   - **System Behavior**: Logs error, continues with other files

3. **Missing Required Fields**
   - **Cause**: File missing required columns
   - **Resolution**: Add missing columns to file
   - **System Behavior**: Row skipped, logs error

4. **Invalid References**
   - **Cause**: Referenced entity doesn't exist (e.g., buyer, product)
   - **Resolution**: Import dependencies first
   - **System Behavior**: Row skipped, logged

5. **Data Type Mismatch**
   - **Cause**: Non-numeric value in quantity field
   - **Resolution**: Fix data in file
   - **System Behavior**: Row skipped or default value applied

6. **Encoding Issues**
   - **Cause**: File encoding not UTF-8
   - **Resolution**: System tries latin1 encoding automatically
   - **System Behavior**: Auto-retry with different encoding

### Error Logging
- **File-Level Errors**: Logged in sync history meta
- **Row-Level Errors**: Detailed error for each failed row
- **Error Summary**: Count of successful vs failed records
- **File URL**: Stored for reference

### Notifications
- **Success Email**: Sent after successful import with summary
- **Failure Email**: Sent with error details and file link
- **Email Template**: Customizable per tenant
- **Recipient Configuration**: Configurable recipient list

## Best Practices

### File Preparation
1. **Header Row**: Always include header row with column names
2. **Consistent Naming**: Use consistent column names across files
3. **Data Quality**: Validate data before export
4. **File Size**: Keep files under 50MB for best performance
5. **Encoding**: Use UTF-8 encoding

### File Organization
1. **Prefix Convention**: Use clear, consistent file prefixes
2. **Date Stamps**: Include dates in filenames for tracking
3. **Separate Folders**: Organize by entity type
4. **Archival**: Archive processed files
5. **Naming Standard**: Establish and follow naming standards

### Data Management
1. **Import Order**: Follow dependency order (buyers before orders)
2. **Incremental Updates**: Use dated files for incremental imports
3. **Full Loads**: Occasional full loads for data reconciliation
4. **Backup**: Keep backup of original files
5. **Version Control**: Track file versions

### Sync Configuration
1. **Scheduled Imports**: Set up automated daily/hourly syncs
2. **Off-Peak Processing**: Schedule large imports during low usage
3. **Monitor Logs**: Regularly check sync history
4. **Test Files**: Test with small files first
5. **Prefix Configuration**: Ensure prefixes don't overlap

### Error Management
1. **Review Errors**: Check error logs after each sync
2. **Fix and Retry**: Correct errors and re-upload files
3. **Validation**: Validate files before upload
4. **Dependencies**: Ensure all referenced records exist
5. **Data Types**: Verify data types match expected

## Limitations and Constraints

### File Constraints
- **File Size**: Recommended max 50-100MB per file
- **Row Count**: Large files may take time to process
- **Column Count**: Practical limit around 100 columns
- **File Type**: Only CSV, XLSX, TXT supported
- **Encoding**: UTF-8 or latin1

### Data Constraints
- **Required Fields**: Each entity has required fields
- **Data Types**: Must match expected types
- **String Length**: Field length limits apply
- **Decimal Precision**: Limited by database precision
- **Date Formats**: Must be parseable

### S3 Constraints
- **Bucket Access**: Requires proper AWS permissions
- **File Listing**: Large buckets may have listing limits
- **Download Speed**: Dependent on file size and network
- **Signed URL Expiry**: 7-day default expiry

### Processing Constraints
- **Sequential Processing**: Files processed one at a time per entity
- **Memory Limits**: Very large files may hit memory limits
- **Timeout**: Long-running imports may timeout
- **Concurrency**: One sync per entity type at a time

### Integration Workflow Constraints
- **Manual Trigger**: Some imports require manual triggering
- **No Real-Time**: File-based, not real-time integration
- **Push Not Supported**: Import only, no export to files
- **No Webhook**: Cannot trigger on file upload (uses polling)

## Troubleshooting Guide

### File Access Issues
**Problem**: "S3 bucket not found"
- **Solution**: Verify bucket name in integration settings
- **Check**: AWS credentials and permissions

**Problem**: "No files to sync"
- **Solution**: Check file prefix configuration
- **Solution**: Verify files exist in bucket/folder
- **Solution**: Check if files already processed (last sync date)

### File Format Issues
**Problem**: "Invalid file format"
- **Solution**: Verify file is CSV/XLSX/TXT
- **Solution**: Check for file corruption
- **Solution**: Re-export file

**Problem**: "Sheet not found" (Excel)
- **Solution**: Verify sheet name matches configuration
- **Solution**: Check for typos in sheet name

### Data Issues
**Problem**: "Required field missing"
- **Solution**: Add required column to file
- **Solution**: Check column name spelling

**Problem**: "Invalid reference"
- **Solution**: Import referenced entities first
- **Solution**: Verify reference IDs exist

**Problem**: "Data type error"
- **Solution**: Check numeric fields contain only numbers
- **Solution**: Verify date format

### Processing Issues
**Problem**: "Import timeout"
- **Solution**: Split large files into smaller files
- **Solution**: Reduce row count per file

**Problem**: "Encoding error"
- **Solution**: Save file as UTF-8
- **Solution**: System auto-tries latin1

## Technical Details

### Supported File Types
- **CSV**: Comma-separated values, UTF-8/latin1
- **XLSX**: Excel 2007+, single sheet processed
- **TXT**: Tab-separated, UTF-8/latin1

### Pandas Processing
Uses pandas DataFrames for data processing:
- Efficient handling of large datasets
- Type inference and conversion
- Missing value handling
- Row-by-row processing capability

### S3 Integration
```python
# File access
file_content = await S3_SERVICE().get_file(bucket=bucket, key=file_path)

# Signed URL generation
url = await S3_SERVICE().generate_signed_url(
    bucket=bucket,
    key=file_path,
    expiry_time=7*24*3600  # 7 days
)
```

### File Listing
```python
# List new files
new_files = await S3_SERVICE().get_files_list(
    bucket=bucket,
    folder_path=folder,
    last_sync_date=last_sync_date,
    file_prefix=prefix
)
```

## Frequently Asked Questions

**Q: What file formats are supported?**
A: CSV, Excel (XLSX), and TXT (tab-separated) files are supported.

**Q: How are large files handled?**
A: Files processed using pandas for efficient memory management. Consider splitting files over 50MB.

**Q: Can I import the same file multiple times?**
A: Yes, but records will be created/updated based on reference IDs. Duplicates handled per configuration.

**Q: What if a column is missing?**
A: If required: Error. If optional: Default value applied or left null.

**Q: How do I link addresses to buyers?**
A: Include buyer reference ID in address file. Buyer must exist first.

**Q: Can I import partial updates?**
A: Yes, include only the records to create/update. Reference ID determines create vs update.

**Q: What happens to bad rows?**
A: Bad rows skipped, logged in error details. Good rows processed.

**Q: How long are signed URLs valid?**
A: 7 days by default. Used for email notifications and error logs.

**Q: Can I schedule automatic imports?**
A: Yes, configure automated sync schedule per entity type.

**Q: How do I test my file format?**
A: Upload a small test file (5-10 rows) first, verify import success, then upload full file.
