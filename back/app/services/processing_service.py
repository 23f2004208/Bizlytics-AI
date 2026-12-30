"""Phase 2 pipeline orchestration.

    raw snapshot (Phase 1) -> profile -> schema mapping -> cleaning/validation
        -> canonical sales + products + customers + quarantine + quality report

It reads only the stored raw rows, so it can be re-run at any time (e.g. after the
user corrects a column mapping) without calling Google. Everything for one run is
written in a single transaction: a failure leaves the previous results intact.

The whole snapshot is cleaned each time, deliberately: how a date column is read,
which spelling of a product name wins and which rows are duplicates are decisions
about the column or the dataset, not about one row, so cleaning only the new rows
could disagree with a fresh import. What *is* incremental is everything downstream:
stored ML results and AI insights are kept whenever the records they were computed
from did not change (see ``dataset_fingerprints``).
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import and_, delete, insert, or_, select, update
from sqlalchemy.orm import Session

from app.core.database import utcnow
from app.core.errors import AppError, NotFoundError
from app.models import (
    AIInsightSet,
    Customer,
    DataImport,
    DataQualityReport,
    DatasetProfile,
    DataSource,
    ImportStatus,
    MLAnalysis,
    MLResult,
    MLStatus,
    ProcessingStatus,
    Product,
    QuarantinedRow,
    RawDataRow,
    SalesTransaction,
)
from app.services import dataset_fingerprints
from app.services.cleaning_service import CleaningResult, clean_dataset
from app.services.profiling_service import DatasetProfileResult, RawDataset, profile_dataset
from app.services.quality_service import QualitySummary, summarize_quality
from app.services.schema_mapping import FieldMapping, resolve_mapping

logger = logging.getLogger("bizlytics.processing")

OVERALL_SCOPE = "overall"
# Stored result -> the fingerprint that says whether it still describes the data. A product-level
# forecast (scope "product:<id>") reads the same records as product analytics.
_RESULT_FINGERPRINTS: tuple[tuple[str, MLAnalysis, bool | None, str], ...] = (
    # (name shown to the user, analysis, overall scope only?, fingerprint)
    ("forecast", MLAnalysis.FORECAST, True, "forecast"),
    ("product_forecasts", MLAnalysis.FORECAST, False, "products"),
    ("anomalies", MLAnalysis.ANOMALIES, None, "anomalies"),
    ("products", MLAnalysis.PRODUCTS, None, "products"),
    ("market_basket", MLAnalysis.MARKET_BASKET, None, "market_basket"),
    ("customer_segmentation", MLAnalysis.CUSTOMER_SEGMENTATION, None, "customer_segmentation"),
)
_FINISHED = (MLStatus.COMPLETED, MLStatus.UNAVAILABLE)


@dataclass
class ProcessingOutcome:
    status: ProcessingStatus
    profile: DatasetProfileResult
    mappings: dict[str, FieldMapping]
    cleaning: CleaningResult
    quality: QualitySummary
    dropped_overrides: list[str]
    # Stored analytics that still describe the data and were kept, and those that were dropped
    # because the records they read changed (they are recalculated on demand or by the sync).
    analytics_kept: list[str] = field(default_factory=list)
    analytics_dropped: list[str] = field(default_factory=list)


def latest_raw_import(db: Session, data_source: DataSource) -> DataImport | None:
    """The newest successful import — the only one whose raw rows are kept."""
    return db.scalar(
        select(DataImport)
        .where(DataImport.data_source_id == data_source.id, DataImport.status == ImportStatus.SUCCEEDED)
        .order_by(DataImport.id.desc())
        .limit(1)
    )


def load_raw_dataset(db: Session, data_import: DataImport) -> RawDataset:
    columns = sorted(data_import.columns or [], key=lambda column: column["index"])
    headers = [column["name"] for column in columns]
    rows = db.execute(
        select(RawDataRow.row_number, RawDataRow.values)
        .where(RawDataRow.data_import_id == data_import.id)
        .order_by(RawDataRow.row_number)
    ).all()
    width = len(headers)
    return RawDataset(
        headers=headers,
        rows=[(row_number, (list(values) + [None] * width)[:width]) for row_number, values in rows],
    )


def _usable_overrides(data_source: DataSource, headers: list[str]) -> tuple[dict[str, str | None], list[str]]:
    """Drop saved overrides that point at columns the sheet no longer has."""
    usable: dict[str, str | None] = {}
    dropped: list[str] = []
    for field_name, column in (data_source.mapping_overrides or {}).items():
        if column is not None and column not in headers:
            dropped.append(field_name)
        else:
            usable[field_name] = column
    return usable, dropped


def previous_fingerprints(db: Session, data_source: DataSource) -> dict[str, str] | None:
    """Fingerprints of the version of this dataset that the stored analytics describe."""
    return db.scalar(
        select(DatasetProfile.fingerprints)
        .where(DatasetProfile.data_source_id == data_source.id)
        .order_by(DatasetProfile.data_import_id.desc())
        .limit(1)
    )


def _carry_over_analytics(
    db: Session, data_source: DataSource, data_import: DataImport, unchanged: set[str]
) -> tuple[list[str], list[str]]:
    """Keep the stored results whose inputs are unchanged; drop the others. Returns (kept, dropped)."""
    source = MLResult.data_source_id == data_source.id
    kept: list[str] = []
    dropped: list[str] = []
    keep = []
    for name, analysis, overall_only, fingerprint in _RESULT_FINGERPRINTS:
        which = MLResult.analysis == analysis
        if overall_only is not None:
            which = and_(which, (MLResult.scope == OVERALL_SCOPE) if overall_only else (MLResult.scope != OVERALL_SCOPE))
        if db.scalar(select(MLResult.id).where(source, which, MLResult.status.in_(_FINISHED)).limit(1)) is None:
            continue
        if fingerprint in unchanged:
            kept.append(name)
            keep.append(which)
        else:
            dropped.append(name)
    # A queued, running or failed run was working from records that are being replaced: it always goes.
    if keep:
        db.execute(delete(MLResult).where(source, ~and_(MLResult.status.in_(_FINISHED), or_(*keep))))
        db.execute(update(MLResult).where(source).values(data_import_id=data_import.id))
    else:
        db.execute(delete(MLResult).where(source))

    insight_sets = db.execute(
        select(AIInsightSet.id, AIInsightSet.status)
        .where(AIInsightSet.data_source_id == data_source.id)
        .order_by(AIInsightSet.id.desc())
    ).all()
    if insight_sets:
        latest_id, latest_status = insight_sets[0]
        keep_insights = dataset_fingerprints.INSIGHTS in unchanged and latest_status == MLStatus.COMPLETED
        if latest_status == MLStatus.COMPLETED:
            (kept if keep_insights else dropped).append(dataset_fingerprints.INSIGHTS)
        stale = [row_id for row_id, _ in insight_sets if not (keep_insights and row_id == latest_id)]
        if stale:
            db.execute(delete(AIInsightSet).where(AIInsightSet.id.in_(stale)))
        if keep_insights:
            db.execute(update(AIInsightSet).where(AIInsightSet.id == latest_id).values(data_import_id=data_import.id))
    return kept, dropped


def _clear_previous(db: Session, data_source: DataSource, data_import: DataImport) -> None:
    for model in (SalesTransaction, QuarantinedRow):
        db.execute(delete(model).where(model.data_source_id == data_source.id))
    for model in (DatasetProfile, DataQualityReport):
        db.execute(delete(model).where(model.data_import_id == data_import.id))


_CHUNK = 500


def _delete_ids(db: Session, model: type[Product] | type[Customer], ids: list[int]) -> None:
    for start in range(0, len(ids), _CHUNK):
        db.execute(delete(model).where(model.id.in_(ids[start : start + _CHUNK])))


def _sync_products(db: Session, data_source: DataSource, wanted: dict[str, str | None]) -> dict[str, int]:
    """Make the stored products match ``wanted`` (name -> category) and return name -> id.

    A product that is still sold keeps its id, so stored results that refer to it (a
    product forecast, a link from product analytics) stay valid across a re-sync.
    """
    owner = {"business_id": data_source.business_id, "data_source_id": data_source.id}
    existing = {
        normalized: (product_id, name, category)
        for product_id, name, normalized, category in db.execute(
            select(Product.id, Product.name, Product.normalized_name, Product.category).where(
                Product.data_source_id == data_source.id
            )
        )
    }
    by_key: dict[str, str] = {}
    for name in wanted:
        by_key.setdefault(name.casefold(), name)

    _delete_ids(db, Product, [product_id for key, (product_id, _, _) in existing.items() if key not in by_key])
    changed = [
        {"id": existing[key][0], "name": name, "category": wanted[name]}
        for key, name in by_key.items()
        if key in existing and existing[key][1:] != (name, wanted[name])
    ]
    if changed:
        db.execute(update(Product), changed)
    added = [
        {**owner, "name": name, "normalized_name": key, "category": wanted[name]}
        for key, name in by_key.items()
        if key not in existing
    ]
    if added:
        db.execute(insert(Product), added)
    ids = dict(
        db.execute(select(Product.normalized_name, Product.id).where(Product.data_source_id == data_source.id)).all()
    )
    return {name: ids[name.casefold()] for name in wanted}


def _sync_customers(db: Session, data_source: DataSource, wanted: set[str]) -> dict[str, int]:
    """Make the stored customers match ``wanted`` (identifiers as in the sheet) and return identifier -> id."""
    owner = {"business_id": data_source.business_id, "data_source_id": data_source.id}
    existing = dict(
        db.execute(select(Customer.external_id, Customer.id).where(Customer.data_source_id == data_source.id)).all()
    )
    _delete_ids(db, Customer, [customer_id for external_id, customer_id in existing.items() if external_id not in wanted])
    added = sorted(wanted - existing.keys())
    if added:
        db.execute(insert(Customer), [{**owner, "external_id": external_id} for external_id in added])
    return dict(
        db.execute(select(Customer.external_id, Customer.id).where(Customer.data_source_id == data_source.id)).all()
    )


def _store_canonical(db: Session, data_source: DataSource, data_import: DataImport, cleaning: CleaningResult) -> None:
    owner = {"business_id": data_source.business_id, "data_source_id": data_source.id}

    # Products / customers exist only when the dataset has those attributes.
    product_categories: dict[str, Counter[str]] = defaultdict(Counter)
    customers: set[str] = set()
    for row in cleaning.accepted:
        if row.product is not None:
            categories = product_categories[row.product]
            if row.category is not None:
                categories[row.category] += 1
        if row.customer is not None:
            customers.add(row.customer)

    product_ids = _sync_products(
        db,
        data_source,
        {name: counter.most_common(1)[0][0] if counter else None for name, counter in product_categories.items()},
    )
    customer_ids = _sync_customers(db, data_source, customers)

    if cleaning.accepted:
        db.execute(
            insert(SalesTransaction),
            [
                {
                    **owner,
                    "data_import_id": data_import.id,
                    "source_row_number": row.row_number,
                    "transaction_ref": row.transaction_ref,
                    "sale_date": row.sale_date,
                    "product_id": product_ids.get(row.product) if row.product else None,
                    "category": row.category,
                    "quantity": row.quantity,
                    "unit_price": row.unit_price,
                    "sales_amount": row.sales_amount,
                    "customer_id": customer_ids.get(row.customer) if row.customer else None,
                    "discount": row.discount,
                    "location": row.location,
                    "sales_amount_derived": row.sales_amount_derived,
                }
                for row in cleaning.accepted
            ],
        )
    if cleaning.rejected:
        db.execute(
            insert(QuarantinedRow),
            [
                {
                    **owner,
                    "data_import_id": data_import.id,
                    "row_number": row.row_number,
                    "values": row.values,
                    "reasons": row.reasons,
                    "duplicate_of_row": row.duplicate_of_row,
                }
                for row in cleaning.rejected
            ],
        )


def process_import(
    db: Session, data_source: DataSource, data_import: DataImport, *, today: date | None = None
) -> ProcessingOutcome:
    """Run the pipeline for one import and store the results atomically."""
    if data_import.status != ImportStatus.SUCCEEDED:
        raise NotFoundError("This import has no data to process.", code="NO_IMPORT_YET")
    try:
        dataset = load_raw_dataset(db, data_import)
        locale = data_source.spreadsheet_locale
        profile = profile_dataset(dataset, locale)
        overrides, dropped_overrides = _usable_overrides(data_source, dataset.headers)
        mappings = resolve_mapping([column.evidence() for column in profile.columns], overrides)
        cleaning = clean_dataset(dataset, mappings, locale, today=today)
        quality = summarize_quality(cleaning, skipped_empty_rows=data_import.skipped_empty_rows or 0)
        status = ProcessingStatus.COMPLETED if cleaning.processed else ProcessingStatus.NEEDS_MAPPING

        fingerprints = dataset_fingerprints.compute(cleaning, mappings, quality)
        unchanged = dataset_fingerprints.unchanged(previous_fingerprints(db, data_source), fingerprints)
        kept, dropped = _carry_over_analytics(db, data_source, data_import, unchanged)
        _clear_previous(db, data_source, data_import)
        _store_canonical(db, data_source, data_import, cleaning)
        owner = {
            "business_id": data_source.business_id,
            "data_source_id": data_source.id,
            "data_import_id": data_import.id,
        }
        db.add(
            DatasetProfile(
                **owner,
                row_count=profile.row_count,
                column_count=profile.column_count,
                duplicate_row_count=profile.duplicate_row_count,
                missing_cell_count=profile.missing_cell_count,
                columns=[column.to_dict() for column in profile.columns],
                mapping={name: mapping.to_dict() for name, mapping in mappings.items()},
                date_parsing=(
                    {
                        "column": mappings["date"].column,
                        "order": cleaning.date_decision.order,
                        "source": cleaning.date_decision.source,
                        "ambiguous_values": cleaning.date_decision.ambiguous_values,
                        "conflicting_values": cleaning.date_decision.conflicting_values,
                        "discount_kind": cleaning.discount_kind,
                    }
                    if cleaning.date_decision
                    else None
                ),
                currency=cleaning.currency,
                locale=locale,
                fingerprints=fingerprints,
            )
        )
        db.add(
            DataQualityReport(
                **owner,
                rows_received=quality.rows_received,
                rows_processed=quality.rows_processed,
                rows_accepted=quality.rows_accepted,
                rows_rejected=quality.rows_rejected,
                duplicate_rows=quality.duplicate_rows,
                invalid_records=quality.invalid_records,
                missing_values=quality.missing_values,
                missing_value_pct=quality.missing_value_pct,
                health_score=quality.health_score,
                components=quality.components,
                issues=quality.issues,
                field_stats=quality.field_stats,
            )
        )
        data_import.processing_status = status
        data_import.processing_error = None
        data_import.processed_at = utcnow()
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Processing failed for import %s", data_import.id)
        data_import.processing_status = ProcessingStatus.FAILED
        data_import.processing_error = "The data could not be analysed. Please try again."
        data_import.processed_at = utcnow()
        db.commit()
        if isinstance(exc, AppError):
            raise
        raise AppError(
            "The data was imported but could not be analysed. Please try again.",
            code="PROCESSING_FAILED",
            status_code=500,
        ) from exc

    logger.info(
        "Processed import %s: %s accepted, %s rejected, status=%s, analytics kept=%s dropped=%s",
        data_import.id,
        cleaning.rows_accepted,
        cleaning.rows_rejected,
        status,
        kept,
        dropped,
    )
    return ProcessingOutcome(status, profile, mappings, cleaning, quality, dropped_overrides, kept, dropped)

