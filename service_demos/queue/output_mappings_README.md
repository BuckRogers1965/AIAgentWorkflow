# Output Mappings Configuration

This file controls where workflow outputs are written to disk on success.

## Format

```json
{
  "workflow_name": {
    "output_key": "/path/to/file.txt",
    "*": "/path/to/default/{date}.log"
  },
  "*": {
    "*": "/path/to/fallback/{date}.out"
  }
}
```

## Keys

- **workflow_name**: Exact match for the workflow name from config.json
- **output_key**: Match for a specific output variable name
- **\***: Wildcard (matches any output, or any workflow if at top level)

## Path Templates

- `{date}` expands to `YYYY-MM-DD` (UTC)

## Examples

### Write specific outputs to files
```json
{
  "/api/ai/get_ollama_response/v1.0": {
    "response": "/data/outputs/ollama_{date}.txt"
  },
  "encode_decode": {
    "*": "/data/outputs/decode_{date}.bin"
  }
}
```

### Write all outputs from all workflows to a fallback location
```json
{
  "*": {
    "*": "/data/outputs/fallback/{date}.out"
  }
}
```

### Mix of specific and wildcard
```json
{
  "important_workflow": {
    "result": "/data/important/{date}.json"
  },
  "*": {
    "*": "/data/outputs/other/{date}.txt"
  }
}
```

## Notes

- Mappings are checked at job completion time
- Directories are created automatically if they don't exist
- Files are overwritten on each run (use `{date}` in path for history)
- Empty `{}` means no outputs are written to files (default)
