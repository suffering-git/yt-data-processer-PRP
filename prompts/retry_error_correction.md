# Retry and Error Correction Prompts

**Location in code:** `src/services/ai_processor.py` → `_create_retry_prompt()` method (line ~650)

**Purpose:** Guide AI to fix validation errors and malformed responses

## **Current Retry Prompt Template:**

```
PREVIOUS ATTEMPT FAILED WITH ERROR: {error_message}

CORRECTION GUIDANCE:
- Ensure response is valid JSON
- Match the exact schema structure  
- Include all required fields
- Use correct data types (strings, numbers, arrays)
- Follow enum constraints exactly
- Ensure confidence scores are integers 1-100

SCHEMA REQUIREMENTS:
{schema_info}

ORIGINAL TASK:
{original_prompt}

Please correct the issue and provide a valid response matching the required schema exactly.
```

## **Common Error Patterns:**

### **JSON Format Errors:**
- Missing commas, brackets, or quotes
- Invalid escape characters
- Trailing commas
- Mixed quote types

### **Schema Validation Errors:**
- Missing required fields
- Wrong data types (string vs number)
- Invalid enum values
- Array vs single value mismatches

### **Business Logic Errors:**  
- Confidence scores outside 1-100 range
- insight_type not matching allowed values
- total_insights_generated not matching actual count
- Empty required text fields

## **Variables Available:**
- `{error_message}` - Specific validation error from Pydantic
- `{schema_info}` - JSON schema from response model
- `{original_prompt}` - The initial prompt that failed

## **Retry Strategy:**
1. **Attempt 1**: Original prompt
2. **Attempt 2**: Original + error correction guidance  
3. **Attempt 3**: Enhanced correction with schema details
4. **Final**: Log failure and continue processing

## **Customization Notes:**
- Add domain-specific validation guidance
- Customize error message interpretation
- Modify retry logic based on error types
- Add examples of correct responses for common failures