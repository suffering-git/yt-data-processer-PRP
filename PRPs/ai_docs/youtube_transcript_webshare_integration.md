# YouTube Transcript Collection with Webshare Proxy Integration

## Critical Implementation Patterns

### Async Transcript Fetcher with Proxy Rotation
```python
import asyncio
import aiohttp
import random
from concurrent.futures import ThreadPoolExecutor
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import WebshareProxyConfig

class AsyncTranscriptFetcher:
    def __init__(self, proxy_credentials, max_concurrent=5):
        self.proxy_credentials = proxy_credentials
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
    
    async def fetch_transcript_async(self, video_id, languages=['en']):
        async with self.semaphore:
            loop = asyncio.get_event_loop()
            try:
                ytt_api = YouTubeTranscriptApi(
                    proxy_config=WebshareProxyConfig(
                        proxy_username=self.proxy_credentials['username'],
                        proxy_password=self.proxy_credentials['password']
                    )
                )
                transcript = await loop.run_in_executor(
                    self.executor, 
                    lambda: ytt_api.get_transcript(video_id, languages=languages)
                )
                return {'video_id': video_id, 'transcript': transcript, 'status': 'success'}
            except Exception as e:
                return {'video_id': video_id, 'error': str(e), 'status': 'failed'}
```

### Critical Gotchas

1. **Thread Safety**: YouTubeTranscriptApi is NOT thread-safe. Create separate instances per thread.
2. **IP Blocking**: YouTube blocks cloud provider IPs (AWS, GCP, Azure). Use Webshare residential proxies.
3. **Language Priority**: Manual transcripts are higher quality than auto-generated.

### Error Handling Patterns
```python
from youtube_transcript_api import (
    TranscriptsDisabled, 
    NoTranscriptFound, 
    VideoUnavailable,
    RequestBlocked,
    IpBlocked
)

def robust_transcript_fetch(video_id, proxy_config=None, languages=['en'], max_retries=3):
    for attempt in range(max_retries):
        try:
            ytt_api = YouTubeTranscriptApi(proxy_config=proxy_config)
            transcript_list = ytt_api.list_transcripts(video_id)
            transcript = transcript_list.find_transcript(languages)
            return {
                'status': 'success',
                'transcript': transcript.fetch(),
                'language': transcript.language,
                'is_generated': transcript.is_generated
            }
        except TranscriptsDisabled:
            return {'status': 'error', 'error': 'transcripts_disabled', 'retryable': False}
        except (RequestBlocked, IpBlocked) as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            return {'status': 'error', 'error': 'ip_blocked', 'retryable': True}
```

## Documentation References
- Main API: https://github.com/jdepoix/youtube-transcript-api#usage
- Proxy Config: https://github.com/jdepoix/youtube-transcript-api#proxies
- Error Types: https://github.com/jdepoix/youtube-transcript-api/blob/master/youtube_transcript_api/_errors.py