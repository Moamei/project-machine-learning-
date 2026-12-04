from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST = ROOT / "data_sources.json"


def download_uci_datasets() -> list[Path]:
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    downloaded: list[Path] = []
    for source in sources:
        uci_id = source.get("uci_id")
        if uci_id is None:
            continue

        destination = RAW_DIR / source["file"]
        if destination.exists():
            downloaded.append(destination)
            continue

        url = f"https://archive.ics.uci.edu/static/public/{uci_id}/data.csv"
        try:
            with urlopen(url, timeout=30) as response:
                payload = response.read()
        except (TimeoutError, URLError) as exc:
            raise RuntimeError(f"Impossible de télécharger {source['id']} depuis {url}: {exc}") from exc

        if not payload:
            raise RuntimeError(f"Le téléchargement de {source['id']} a renvoyé un fichier vide.")

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        try:
            pd.read_csv(destination, na_values=["?", "NA", ""])
        except Exception as exc:
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"Le CSV reçu pour {source['id']} est illisible: {exc}") from exc
        downloaded.append(destination)
        print(f"Téléchargé {source['id']}: {destination.relative_to(ROOT)}")

    return downloaded


if __name__ == "__main__":
    files = download_uci_datasets()
    print(f"{len(files)} fichiers UCI prêts dans {RAW_DIR.relative_to(ROOT)}.")
