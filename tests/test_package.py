"""Check that the installed distribution exposes both perception layers."""

from importlib.metadata import distribution

from nuuops_perception import model, service


def test_installed_package() -> None:
    package = distribution("nuuops-perception")
    assert package.metadata["Name"] == "nuuops-perception"
    assert model.__package__ == "nuuops_perception.model"
    assert service.__package__ == "nuuops_perception.service"
