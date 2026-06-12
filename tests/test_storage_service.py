import pytest

@pytest.mark.asyncio
async def test_storage_service_singleton():
    from app.services.storage_service import storage_service, StorageService
    assert isinstance(storage_service, StorageService)
