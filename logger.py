"""
Robust logging system with structured formatting and Firebase integration.
"""
import logging
import sys
from typing import Optional
from datetime import datetime
import json
import traceback

# Firebase imports (conditional)
try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False
    logging.warning("Firebase not available, using local logging only")

class FirebaseLogHandler(logging.Handler):
    """Custom handler for sending logs to Firebase Firestore."""
    
    def __init__(self, collection_name: str = "trading_logs"):
        super().__init__()
        self.collection_name = collection_name
        self._firestore_client = None
        self._initialize_firebase()
    
    def _initialize_firebase(self) -> None:
        """Initialize Firebase connection if available."""
        if not FIREBASE_AVAILABLE:
            return
        
        try:
            # Check if Firebase app already initialized
            if not firebase_admin._apps:
                cred_path = "serviceAccountKey.json"
                if os.path.exists(cred_path):
                    cred = credentials.Certificate(cred_path)
                    firebase_admin.initialize_app(cred)
                else:
                    logging.warning(f"Firebase credentials not found at {cred_path}")
                    return
            
            self._firestore_client = firestore.client()
            logging.info("Firebase log handler initialized successfully")
        except Exception as e:
            logging.error(f"Failed to initialize Firebase: {e}")
    
    def emit(self, record: logging.LogRecord) -> None:
        """Send log record to Firebase."""
        if not self._firestore_client:
            return
        
        try:
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "level": record.levelname,
                "message": record.getMessage(),
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno,
                "exc_info": self.format_exception(record.exc_info) if record.exc_info else None
            }
            
            # Add to Firestore with auto-generated ID
            self._firestore_client.collection(self.collection_name).add(log_entry)
        except Exception as e:
            # Fallback to stderr if Firebase fails
            sys.stderr.write(f"Firebase log failed: {e}\n")
    
    def format_exception(self, exc_info) -> Optional[str]:
        """Format exception information for logging."""
        if exc_info:
            return ''.join(traceback.format_exception(*exc_info))
        return None

def setup_logger(name: str = "trading_system", level: str = "INFO") -> logging.Logger:
    """
    Configure and return a logger with console and file handlers.
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers to avoid duplication
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    try:
        os.makedirs("logs", exist_ok=True)
        file_handler = logging.FileHandler(
            f"logs/trading_system_{datetime.now().strftime('%Y%m%d')}.log"
        )
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(module)s:%(funcName)s:%(lineno)d | %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    except