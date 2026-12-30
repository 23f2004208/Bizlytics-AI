"""One way for every caller (import, sync, reconnect) to read a data source, whatever its provider."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.models import DataSource, DataSourceProvider
from app.services.simple_sources import LinkedSheetGateway, UploadedValuesGateway, UploadRequiredError, link_http_client


@contextmanager
def source_gateway(
    data_source: DataSource,
    *,
    uploaded: list[list[Any]] | None = None,
) -> Iterator[LinkedSheetGateway | UploadedValuesGateway]:
    """Yield a reader for ``data_source``.

    * Sheet link: the public CSV export, read over plain HTTPS.
    * File upload: only the values just uploaded (there is nothing to fetch otherwise).
    """
    if data_source.provider == DataSourceProvider.SHEET_LINK:
        with link_http_client() as http:
            yield LinkedSheetGateway(data_source, http)
    elif data_source.provider == DataSourceProvider.FILE_UPLOAD:
        if uploaded is None:
            raise UploadRequiredError()
        yield UploadedValuesGateway(data_source, uploaded)
    else:  # pragma: no cover - every provider is handled above
        raise ValueError(f"Unknown data source provider: {data_source.provider}")
