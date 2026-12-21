import exam_work


def test_package_import() -> None:
    """Проверяет доступность пакета проекта."""
    assert exam_work.__name__ == "exam_work"
