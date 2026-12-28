"""Every adapter must be registered and must pass the shared contract test (tests/source_contract.py)."""
import importlib
import inspect
import pkgutil
from pathlib import Path

from scripts import sources
from scripts.sources import SearchSource, registry
from tests.source_contract import SearchSourceContract


def adapter_names():
    """Names of the adapters written in scripts/sources, whether they are registered or not."""
    names = set()
    for info in pkgutil.iter_modules(sources.__path__):
        module = importlib.import_module(f"scripts.sources.{info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and cls is not SearchSource and callable(getattr(cls, "search", None)):
                names.add(getattr(cls, "name", info.name))
    return names - {"fake"}  # used only in tests


def test_every_adapter_is_registered():
    assert adapter_names() == set(registry.available()), (
        "Register the adapter, and import its module in scripts/sources/__init__.py")


def test_every_registered_source_has_a_contract_test():
    for path in Path(__file__).parent.glob("test_*_source.py"):
        importlib.import_module(f"tests.{path.stem}")
    tested = {cls.source_name for cls in SearchSourceContract.__subclasses__() if cls.__name__.startswith("Test")}
    missing = set(registry.available()) - tested
    assert not missing, (
        f"No contract test for {sorted(missing)}. Subclass SearchSourceContract in tests/test_<name>_source.py")
