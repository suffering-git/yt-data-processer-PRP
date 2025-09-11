# Gemini Prompts Documentation

This directory contains all the AI prompts used in the YouTube Data Processor pipeline.

## **Prompt Locations in Code:**

### **Stage 1: Topic Extraction** 
- **File**: `src/services/ai_processor.py`
- **Method**: `_create_stage1_prompt()` (around line 500)
- **Model**: Gemini Flash
- **Documentation**: [stage1_topic_extraction.md](stage1_topic_extraction.md)

### **Stage 2: Insight Atomization**
- **File**: `src/services/ai_processor.py` 
- **Method**: `_create_stage2_prompt()` (around line 550)
- **Model**: Gemini Pro
- **Documentation**: [stage2_insight_atomization.md](stage2_insight_atomization.md)

### **Retry/Error Correction**
- **File**: `src/services/ai_processor.py`
- **Method**: `_create_retry_prompt()` (around line 650) 
- **Purpose**: Fix validation errors
- **Documentation**: [retry_error_correction.md](retry_error_correction.md)

## **How to Customize Prompts:**

### **Option 1: Direct Code Modification**
Edit the prompt strings directly in `src/services/ai_processor.py`:

```python
def _create_stage1_prompt(self, raw_content: Dict[str, Any]) -> str:
    """Create structured prompt for Stage 1 processing."""
    prompt = f"""Your custom prompt here...
    
    Video ID: {raw_content['video_id']}
    Transcript: {raw_content.get('transcript_text', 'No transcript available')}
    Comments: {raw_content.get('comments_text', 'No comments available')}
    
    Your custom instructions...
    """
    return prompt
```

### **Option 2: External Prompt Files (Future Enhancement)**
The configuration system is ready to support external prompt templates:

```yaml
# config.yaml
advanced:
  custom_prompt_directory: "prompts/"
```

This would allow loading prompts from external files for easier management.

## **Prompt Engineering Best Practices:**

### **For Stage 1 (Topic Extraction):**
- **Clear Role**: Define the AI's role and expertise area
- **Specific Instructions**: Number steps, specify limits (3-8 topics)
- **Format Requirements**: Exact JSON schema with examples
- **Context Window**: Consider Gemini Flash token limits (~30K)

### **For Stage 2 (Insight Atomization):**
- **Granular Output**: Focus on atomic, standalone insights
- **Classification**: Clear quantitative vs qualitative criteria
- **Validation**: Confidence scoring and evidence requirements
- **Rich Context**: Use all available topic information

### **JSON Response Format:**
- Always end with "Return ONLY the JSON object, no other text"
- Provide exact schema structure
- Include required vs optional fields
- Specify data types and constraints

## **Testing Your Custom Prompts:**

1. **Modify** the prompt in `src/services/ai_processor.py`
2. **Test** with a single video using the processor
3. **Check** the validation logs for errors
4. **Iterate** based on response quality and validation success

## **Monitoring Prompt Performance:**

- **Retry Rates**: High retries indicate prompt issues
- **Validation Errors**: Track common schema violations  
- **Confidence Scores**: Monitor average confidence levels
- **Processing Time**: Prompt complexity affects speed

## **Common Customization Scenarios:**

### **Domain-Specific Analysis:**
- Change "market research" to your field (medical, legal, education)
- Modify topic categories and insight types
- Adjust confidence scoring criteria

### **Language and Tone:**
- Formal vs casual instruction style
- Technical depth and terminology
- Output verbosity preferences

### **Data Extraction Focus:**
- Emphasize specific types of insights
- Custom numerical value extraction
- Industry-specific metrics and KPIs

### **Quality Control:**
- Stricter validation requirements
- Enhanced error correction guidance
- Custom retry logic based on error types