"""Salvataggio dei portafogli.

Due backend:
- GitHub: file CSV in una repo privata (Secrets GITHUB_TOKEN e DATA_REPO). Serve su Streamlit Cloud,
  dove il disco del server non è permanente.
- Locale: cartella `portafogli/` accanto all'app, quando i Secrets GitHub non ci sono.
"""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import pandas as pd
import requests

FOLDER = "portafogli"
API = "https://api.github.com"


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _.-]", "", name).strip().replace(" ", "_")
    return s[:60] or "portafoglio"


class LocalStore:
    label = "cartella locale"

    def check(self) -> None:
        pass

    def __init__(self, root: Path):
        self.dir = root / FOLDER
        self.dir.mkdir(exist_ok=True)

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.csv"))

    def load(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.dir / f"{name}.csv")

    def save(self, name: str, df: pd.DataFrame) -> str:
        name = _slug(name)
        df.to_csv(self.dir / f"{name}.csv", index=False)
        return name

    def delete(self, name: str) -> None:
        (self.dir / f"{name}.csv").unlink(missing_ok=True)


class StoreError(Exception):
    pass


def _explain(r: requests.Response, repo: str) -> str:
    if r.status_code == 401:
        return ("GitHub rifiuta il token (401): il valore di GITHUB_TOKEN nei Secrets non è valido. "
                "Controlla che sia incollato per intero, tra virgolette, senza spazi, e che non sia "
                "scaduto o revocato.")
    if r.status_code in (403, 404):
        return (f"GitHub non concede l'accesso a {repo} ({r.status_code}). Nel token fine-grained: "
                "Repository access > Only select repositories > aggiungi la repo, e Permissions > "
                "Contents: Read and write. Controlla anche che DATA_REPO sia scritto esattamente "
                "come utente/repo.")
    return f"Errore GitHub {r.status_code}: {r.text[:200]}"


class GitHubStore:
    label = "repo GitHub privata"

    def __init__(self, token: str, repo: str, branch: str | None = None):
        token = str(token).strip().strip('"').strip("'")
        self.repo = repo.strip().strip("/")
        self.branch = branch
        self.h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                  "X-GitHub-Api-Version": "2022-11-28"}

    def _url(self, path: str = "") -> str:
        return f"{API}/repos/{self.repo}/contents/{FOLDER}{'/' + path if path else ''}"

    def _params(self):
        return {"ref": self.branch} if self.branch else None

    def _sha(self, name: str) -> str | None:
        r = requests.get(self._url(f"{name}.csv"), headers=self.h, params=self._params(), timeout=20)
        return r.json().get("sha") if r.status_code == 200 else None

    def check(self) -> None:
        r = requests.get(f"{API}/repos/{self.repo}", headers=self.h, timeout=20)
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))

    def list(self) -> list[str]:
        r = requests.get(self._url(), headers=self.h, params=self._params(), timeout=20)
        if r.status_code == 404:
            self.check()  # 404 può voler dire cartella vuota oppure repo non accessibile
            return []
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))
        return sorted(x["name"][:-4] for x in r.json() if x["name"].endswith(".csv"))

    def load(self, name: str) -> pd.DataFrame:
        r = requests.get(self._url(f"{name}.csv"), headers=self.h, params=self._params(), timeout=20)
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))
        txt = base64.b64decode(r.json()["content"]).decode("utf-8")
        return pd.read_csv(io.StringIO(txt))

    def save(self, name: str, df: pd.DataFrame) -> str:
        name = _slug(name)
        body = {"message": f"Salva portafoglio {name}",
                "content": base64.b64encode(df.to_csv(index=False).encode()).decode()}
        if self.branch:
            body["branch"] = self.branch
        sha = self._sha(name)
        if sha:
            body["sha"] = sha
        r = requests.put(self._url(f"{name}.csv"), headers=self.h, json=body, timeout=20)
        if r.status_code not in (200, 201):
            raise StoreError(_explain(r, self.repo))
        return name

    def delete(self, name: str) -> None:
        sha = self._sha(name)
        if not sha:
            return
        body = {"message": f"Elimina portafoglio {name}", "sha": sha}
        if self.branch:
            body["branch"] = self.branch
        r = requests.delete(self._url(f"{name}.csv"), headers=self.h, json=body, timeout=20)
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))


def get_store(secrets, root: Path):
    try:
        token, repo = secrets["GITHUB_TOKEN"], secrets["DATA_REPO"]
    except Exception:
        return LocalStore(root)
    branch = None
    try:
        branch = secrets["DATA_BRANCH"]
    except Exception:
        pass
    return GitHubStore(token, repo, branch)
