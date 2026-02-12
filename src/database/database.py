"""
Database Manager for Load Forecasting Application

Handles SQLite database connection, session management, and initialization.
"""

import os
from contextlib import contextmanager
from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from .models import Base


class DatabaseManager:
    """
    Singleton database manager for SQLite.
    Handles connection pooling and session lifecycle.
    """

    _instance = None
    _engine = None
    _session_factory = None

    def __new__(cls, db_path: str = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, db_path: str = None):
        if self._initialized:
            return

        if db_path is None:
            # Default path: project_root/data/load_forecast.db
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_dir = os.path.join(project_root, "data")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, "load_forecast.db")

        self.db_path = db_path
        self._create_engine()
        self._initialized = True

    def _create_engine(self):
        """Create SQLAlchemy engine with SQLite optimizations."""
        # SQLite connection string
        connection_string = f"sqlite:///{self.db_path}"

        # Create engine with SQLite-specific settings
        self._engine = create_engine(
            connection_string,
            connect_args={"check_same_thread": False},  # Required for SQLite + threading
            poolclass=StaticPool,  # Use static pool for SQLite
            echo=False  # Set to True for SQL debugging
        )

        # Create session factory
        self._session_factory = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False
        )

    def init_database(self):
        """Initialize database by creating all tables."""
        Base.metadata.create_all(self._engine)

    def drop_all_tables(self):
        """Drop all tables (use with caution!)."""
        Base.metadata.drop_all(self._engine)

    @property
    def engine(self):
        return self._engine

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """
        Context manager for database sessions.
        Provides automatic commit/rollback and session cleanup.

        Usage:
            with db_manager.session_scope() as session:
                session.query(LoadData).all()
        """
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_session(self) -> Session:
        """
        Get a new session (caller responsible for closing).
        Prefer session_scope() context manager when possible.
        """
        return self._session_factory()

    @classmethod
    def reset_instance(cls):
        """Reset singleton instance (useful for testing)."""
        cls._instance = None
        cls._engine = None
        cls._session_factory = None


# Global instance getter
_db_manager: DatabaseManager = None


def init_database(db_path: str = None) -> DatabaseManager:
    """
    Initialize the global database manager.

    Args:
        db_path: Optional path to SQLite database file.
                 If None, uses default location.

    Returns:
        DatabaseManager instance
    """
    global _db_manager
    _db_manager = DatabaseManager(db_path)
    _db_manager.init_database()
    return _db_manager


def get_db_manager() -> DatabaseManager:
    """Get the global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
        _db_manager.init_database()
    return _db_manager


def get_session() -> Session:
    """Get a new database session from the global manager."""
    return get_db_manager().get_session()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Get a session scope from the global manager."""
    with get_db_manager().session_scope() as session:
        yield session
