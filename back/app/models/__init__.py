"""Import every model so ``Base.metadata`` is complete (used by Alembic and tests)."""

from app.models.ai import AIInsightSet
from app.models.business import Business
from app.models.data_source import (
    ConnectionStatus,
    DataImport,
    DataSource,
    DataSourceProvider,
    ImportStatus,
    ProcessingStatus,
    RawDataRow,
)
from app.models.dataset import DataQualityReport, DatasetProfile
from app.models.sales import Customer, Product, QuarantinedRow, SalesTransaction
from app.models.ml import MLAnalysis, MLResult, MLStatus
from app.models.sync import SyncRun, SyncStatus, SyncTrigger
from app.models.user import User, UserRole

__all__ = [
    "AIInsightSet",
    "Business",
    "ConnectionStatus",
    "Customer",
    "DataImport",
    "DataQualityReport",
    "DataSource",
    "DataSourceProvider",
    "DatasetProfile",
    "ImportStatus",
    "MLAnalysis",
    "MLResult",
    "MLStatus",
    "ProcessingStatus",
    "Product",
    "QuarantinedRow",
    "RawDataRow",
    "SalesTransaction",
    "SyncRun",
    "SyncStatus",
    "SyncTrigger",
    "User",
    "UserRole",
]
