# Stage 2: Content Atomization and Insight Generation

**Location in code:** `src/services/ai_processor.py` → `_create_stage2_prompt()` method (line ~550)

**Model Used:** Gemini Pro (powerful analysis)

**Purpose:** Break down topic summaries into atomic, actionable business insights

## **Current Prompt Template:**

```
You are refining topic summaries into atomic business insights. Break down the content into specific, actionable insights.

INPUT TOPICS:
{topics_text}

INSTRUCTIONS:
1. Break each topic into specific, standalone insights
2. Classify insights as quantitative (with numbers/data) or qualitative (descriptive/strategic)
3. Include confidence scores (1-100) based on evidence strength
4. Extract numerical values, units, and context where applicable
5. Add categorical tags for organization and search

RESPONSE FORMAT (JSON):
{
  "video_id": "string", 
  "model_used": "gemini-1.5-pro",
  "source_summary_count": 4,
  "total_insights_generated": 12,
  "quantitative_insights": [
    {
      "insight_text": "Specific measurable insight with context",
      "insight_type": "quantitative",
      "confidence_score": 88,
      "source_attribution": "Topic title reference",
      "numerical_values": [20.5, 15.0],
      "units": "percent|dollars|users|etc",
      "category_tags": ["growth", "conversion", "performance"]
    }
  ],
  "qualitative_insights": [
    {
      "insight_text": "Strategic or descriptive insight",
      "insight_type": "qualitative", 
      "confidence_score": 75,
      "source_attribution": "Topic title reference",
      "category_tags": ["strategy", "user-experience", "trends"]
    }
  ],
  "processing_timestamp": "ISO datetime"
}

Important: Return ONLY the JSON object, no other text or formatting.
```

## **Customization Notes:**

- **Insight Types**: Modify quantitative vs qualitative classification criteria
- **Confidence Scoring**: Adjust confidence calculation methodology  
- **Numerical Extraction**: Customize which numbers/metrics to extract
- **Category Tags**: Define your own tagging taxonomy
- **Source Attribution**: Modify how insights reference original topics

## **Variables Available:**
- `{topics_text}` - Formatted topic summaries from Stage 1:
  ```
  Topic 1: Title
  Summary text...
  
  Topic 2: Title  
  Summary text...
  ```

## **Quality Controls:**
- Ensures total_insights_generated matches actual insight count
- Validates insight_type enum values
- Enforces confidence score ranges (1-100)
- Requires non-empty insight_text and source_attribution