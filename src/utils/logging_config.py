"""Logging configuration with emoji indicators

Provides structured logging with clear visual feedback:
- ✅ Success indicators for completed operations
- ❌ Error indicators for failures 
- 🟡 Warning indicators for retry attempts
- 🔄 Progress indicators for ongoing operations
- 📊 Statistics and summary indicators
- ℹ️ General information indicators
- 🎯 Important milestone indicators
"""

import logging
import sys
import os
from typing import Optional
from datetime import datetime
import colorama
from colorama import Fore, Style


# Initialize colorama for cross-platform colored output
colorama.init(autoreset=True)


class EmojiFormatter(logging.Formatter):
    """Custom formatter that adds emoji indicators to log messages"""
    
    # Emoji indicators for different log levels and contexts
    LEVEL_EMOJIS = {
        logging.DEBUG: "🔍",
        logging.INFO: "ℹ️",
        logging.WARNING: "🟡", 
        logging.ERROR: "❌",
        logging.CRITICAL: "🚨"
    }
    
    # Contextual emojis that can be detected in messages
    CONTEXT_EMOJIS = {
        "success": "✅",
        "error": "❌", 
        "warning": "🟡",
        "progress": "🔄",
        "stats": "📊",
        "milestone": "🎯",
        "database": "🗄️",
        "api": "🌐",
        "processing": "⚙️",
        "search": "🔍",
        "download": "⬇️",
        "upload": "⬆️"
    }
    
    # Color mapping for different log levels
    LEVEL_COLORS = {
        logging.DEBUG: Fore.CYAN,
        logging.INFO: Fore.GREEN, 
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.RED + Style.BRIGHT
    }
    
    def __init__(self, include_emoji: bool = True, include_color: bool = True):
        """Initialize the emoji formatter
        
        Args:
            include_emoji: Whether to include emoji indicators
            include_color: Whether to include color formatting
        """
        self.include_emoji = include_emoji
        self.include_color = include_color
        
        # Base format without emoji/color
        base_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        super().__init__(fmt=base_format, datefmt="%Y-%m-%d %H:%M:%S")
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with emoji and color indicators"""
        
        # Start with base formatting
        formatted = super().format(record)
        
        # Add emoji indicator if enabled
        if self.include_emoji:
            emoji = self.LEVEL_EMOJIS.get(record.levelno, "")
            
            # Check for contextual emojis in the message
            message_lower = record.getMessage().lower()
            for context, context_emoji in self.CONTEXT_EMOJIS.items():
                if context in message_lower:
                    emoji = context_emoji
                    break
            
            if emoji:
                # Insert emoji after timestamp
                parts = formatted.split(" - ", 1)
                if len(parts) == 2:
                    formatted = f"{parts[0]} {emoji} - {parts[1]}"
        
        # Add color formatting if enabled and outputting to terminal
        if self.include_color and hasattr(sys.stderr, 'isatty') and sys.stderr.isatty():
            color = self.LEVEL_COLORS.get(record.levelno, "")
            if color:
                formatted = f"{color}{formatted}{Style.RESET_ALL}"
        
        return formatted


class YouTubeProcessorLogger:
    """Specialized logger for YouTube data processor with context tracking"""
    
    def __init__(self, name: str):
        """Initialize processor logger
        
        Args:
            name: Logger name (usually module name)
        """
        self.logger = logging.getLogger(name)
        self.context = {}
    
    def set_context(self, **kwargs) -> None:
        """Set context information for subsequent log messages
        
        Args:
            **kwargs: Context key-value pairs (e.g., video_id="abc123")
        """
        self.context.update(kwargs)
    
    def clear_context(self) -> None:
        """Clear all context information"""
        self.context.clear()
    
    def _format_message(self, message: str) -> str:
        """Format message with context information"""
        if self.context:
            context_str = " | ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{message} [{context_str}]"
        return message
    
    def success(self, message: str, **kwargs) -> None:
        """Log success message with ✅ indicator"""
        self.logger.info(f"✅ {self._format_message(message)}", **kwargs)
    
    def error(self, message: str, **kwargs) -> None:
        """Log error message with ❌ indicator"""
        self.logger.error(f"❌ {self._format_message(message)}", **kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message with 🟡 indicator"""
        self.logger.warning(f"🟡 {self._format_message(message)}", **kwargs)
    
    def progress(self, message: str, **kwargs) -> None:
        """Log progress message with 🔄 indicator"""
        self.logger.info(f"🔄 {self._format_message(message)}", **kwargs)
    
    def stats(self, message: str, **kwargs) -> None:
        """Log statistics message with 📊 indicator"""
        self.logger.info(f"📊 {self._format_message(message)}", **kwargs)
    
    def milestone(self, message: str, **kwargs) -> None:
        """Log milestone message with 🎯 indicator"""
        self.logger.info(f"🎯 {self._format_message(message)}", **kwargs)
    
    def database(self, message: str, **kwargs) -> None:
        """Log database message with 🗄️ indicator"""
        self.logger.info(f"🗄️ {self._format_message(message)}", **kwargs)
    
    def api(self, message: str, **kwargs) -> None:
        """Log API message with 🌐 indicator"""
        self.logger.info(f"🌐 {self._format_message(message)}", **kwargs)
    
    def processing(self, message: str, **kwargs) -> None:
        """Log processing message with ⚙️ indicator"""
        self.logger.info(f"⚙️ {self._format_message(message)}", **kwargs)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    include_emoji: bool = True,
    include_color: bool = True,
    format_style: str = "detailed"
) -> None:
    """Setup logging configuration for the YouTube data processor
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path for file logging
        include_emoji: Whether to include emoji indicators
        include_color: Whether to include color formatting
        format_style: Logging format style ('detailed', 'simple', 'json')
    """
    
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Clear existing handlers
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    
    # Set formatter based on style
    if format_style == "simple":
        console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    elif format_style == "json":
        console_formatter = JsonFormatter()
    else:  # detailed
        console_formatter = EmojiFormatter(
            include_emoji=include_emoji,
            include_color=include_color
        )
    
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # Add file handler if specified
    if log_file:
        try:
            # Ensure log directory exists
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(numeric_level)
            
            # File logs use simpler format without color/emoji
            file_formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)
            
        except Exception as e:
            root_logger.error(f"Failed to setup file logging to {log_file}: {e}")
    
    # Set root logger level
    root_logger.setLevel(numeric_level)
    
    # Log setup completion
    logger = logging.getLogger(__name__)
    logger.info(f"✅ Logging configured: level={level}, file={log_file}")


def get_logger(name: str, use_processor_logger: bool = True) -> logging.Logger:
    """Get a logger instance for a module
    
    Args:
        name: Logger name (usually __name__)
        use_processor_logger: Whether to return specialized processor logger
        
    Returns:
        Logger instance
    """
    if use_processor_logger:
        return YouTubeProcessorLogger(name)
    else:
        return logging.getLogger(name)


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        import json
        
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry)


def configure_third_party_loggers(level: str = "WARNING") -> None:
    """Configure third-party library loggers to reduce noise
    
    Args:
        level: Logging level for third-party loggers
    """
    third_party_loggers = [
        "google.auth",
        "google.auth.transport", 
        "googleapiclient.discovery",
        "googleapiclient.discovery_cache",
        "urllib3.connectionpool",
        "requests.packages.urllib3",
        "aiohttp.access"
    ]
    
    numeric_level = getattr(logging, level.upper(), logging.WARNING)
    
    for logger_name in third_party_loggers:
        logging.getLogger(logger_name).setLevel(numeric_level)


def log_environment_info() -> None:
    """Log environment and system information for debugging"""
    import platform
    import sys
    
    logger = get_logger(__name__)
    
    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "architecture": platform.architecture(),
        "processor": platform.processor(),
    }
    
    logger.info("🔧 Environment Information:")
    for key, value in env_info.items():
        logger.info(f"  {key}: {value}")


# Setup default logging configuration when module is imported
if not logging.getLogger().handlers:
    # Get log level from environment variable
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    
    # Get log file from environment variable  
    log_file = os.getenv("LOG_FILE")
    
    setup_logging(
        level=log_level,
        log_file=log_file,
        include_emoji=True,
        include_color=True
    )
    
    # Configure third-party loggers
    configure_third_party_loggers()