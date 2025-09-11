# Stage 1: Topic Extraction and Summarization Prompt

**Location in code:** `src/services/ai_processor.py` → `_create_stage1_prompt()` method (line ~500)

**Model Used:** Gemini Flash (fast, cost-effective)

**Purpose:** Extract and organize YouTube video content into topic-based summaries

## **Current Prompt Template:**

```
You are processing YouTube video content for market research analysis. Extract and organize valuable information into topic-based summaries.

INPUT DATA:
Video ID: {video_id}
Transcript: {transcript_text}
Comments: {comments_text}

INSTRUCTIONS:
1. Analyze the transcript and comments to identify key topics and themes
2. Create focused topic summaries (3-8 topics maximum)  
3. Include confidence scores (1-100) for each topic based on evidence quality
4. Extract key phrases that represent each topic
5. Assign source types (transcript/comment) for attribution

RESPONSE FORMAT (JSON):
{
  "video_id": "string",
  "processing_timestamp": "ISO datetime",
  "model_used": "gemini-1.5-flash",
  "topic_summaries": [
    {
      "topic_title": "Clear, descriptive topic name (2-8 words)",
      "summary_text": "Comprehensive 2-3 sentence summary",
      "confidence_score": 85,
      "key_phrases": ["phrase1", "phrase2", "phrase3"],
      "source_type": "transcript|comment|both"
    }
  ],
  "total_topics_found": 4,
  "processing_notes": "Brief processing observations"
}

Important: Return ONLY the JSON object, no other text or formatting.
```

## **Customization Notes:**

- **Focus Area**: Change "market research analysis" to your domain
- **Topic Count**: Adjust "3-8 topics maximum" based on your needs
- **Confidence Scoring**: Modify confidence criteria
- **Key Phrases**: Adjust phrase extraction requirements
- **Source Attribution**: Modify source tracking requirements

## **Variables Available:**
- `{video_id}` - YouTube video identifier
- `{transcript_text}` - Full video transcript 
- `{comments_text}` - Aggregated video comments