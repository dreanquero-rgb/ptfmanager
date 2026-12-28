"""Saved portfolios.

Two backends:
- GitHub: CSV files in a repo/branch (Secrets GITHUB_TOKEN, DATA_REPO, optional DATA_BRANCH).
  Needed on Streamlit Cloud, where the server disk is not persistent.
- Local: a `portafogli/` folder next to the app, when the GitHub Secrets are missing.
The folder keeps its original name so portfolios saved by earlier versions stay visible.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import pandas as pd
import requests

FOLDER = "portafogli"
API = "https://api.github.com"


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _.-]", "", name).strip().replace(" ", "_")
    return s[:60] or "portfolio"


class LocalStore:
    label = "local folder"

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

    def read_json(self, name: str) -> dict:
        p = self.dir / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def write_json(self, name: str, obj: dict) -> None:
        (self.dir / f"{name}.json").write_text(json.dumps(obj, indent=1, sort_keys=True))


class StoreError(Exception):
    pass


def _explain(r: requests.Response, repo: str) -> str:
    if r.status_code == 401:
        return ("GitHub rejects the token (401): the GITHUB_TOKEN value in Secrets is not valid. "
                "Check that it is pasted in full, inside quotes, with no spaces, and that it has not "
                "expired or been revoked.")
    if r.status_code in (403, 404):
        return (f"GitHub denies access to {repo} ({r.status_code}). In the fine-grained token: "
                "Repository access > Only select repositories > add the repo, and Permissions > "
                "Contents: Read and write. Also check that DATA_REPO is written exactly as "
                "user/repo, and that DATA_BRANCH (if set) exists.")
    return f"GitHub error {r.status_code}: {r.text[:200]}"


class GitHubStore:
    label = "GitHub repo"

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
            self.check()  # 404 can mean an empty folder or an inaccessible repo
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
        body = {"message": f"Save portfolio {name}",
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
        body = {"message": f"Delete portfolio {name}", "sha": sha}
        if self.branch:
            body["branch"] = self.branch
        r = requests.delete(self._url(f"{name}.csv"), headers=self.h, json=body, timeout=20)
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))


    def read_json(self, name: str) -> dict:
        r = requests.get(self._url(f"{name}.json"), headers=self.h, params=self._params(), timeout=20)
        if r.status_code == 404:
            self.check()  # tells a missing file from a repository the token cannot see
            return {}
        if r.status_code != 200:
            raise StoreError(_explain(r, self.repo))
        return json.loads(base64.b64decode(r.json()["content"]).decode("utf-8"))

    def write_json(self, name: str, obj: dict) -> None:
        r = requests.get(self._url(f"{name}.json"), headers=self.h, params=self._params(), timeout=20)
        body = {"message": f"Update {name}",
                "content": base64.b64encode(json.dumps(obj, indent=1, sort_keys=True).encode()).decode()}
        if self.branch:
            body["branch"] = self.branch
        if r.status_code == 200:
            body["sha"] = r.json()["sha"]
        r = requests.put(self._url(f"{name}.json"), headers=self.h, json=body, timeout=20)
        if r.status_code not in (200, 201):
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
