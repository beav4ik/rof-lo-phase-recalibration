"""Добавляет src/ в sys.path (скрипты запускаются из любого каталога)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
