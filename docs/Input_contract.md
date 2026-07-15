# Input Contract

## Status

The extraction contract is frozen upstream but its complete schema and a sanitized example have
not yet been supplied to this repository. This document is therefore a reference placeholder.

## Known bundle

For each processed source document, the extraction dependency produces:

```text
Processed/
├── images/
│   ├── image_001.png
│   └── image_002.png
├── text.txt
└── payload.json
```

Known extracted content includes page separators, headings, image placeholders, VLM image
descriptions, tables, and source metadata.

## Contract rules

- SST starts after extraction.
- SST treats the bundle as read-only.
- SST does not rename, restructure, or reinterpret upstream fields without an explicit contract
  update from the extraction owner.
- Missing required files or broken references will eventually be reported as input errors rather
  than repaired silently.
- Sanitized fixtures must preserve the structure of real production bundles.

## Information to populate

When the first representative bundle is available, record:

- Exact `payload.json` fields, types, required fields, and schema/version identifier
- Text encoding and precise page-separator syntax
- Image-placeholder and image-file mapping rules
- Table representation
- Source metadata fields
- Stable document identifiers and revision information
- Empty, missing, and partial extraction behavior
- Maximum expected file and document sizes

The initial `ExtractionBundleReference` Pydantic model points to bundle files; it does not model or
replace the unknown payload schema.

